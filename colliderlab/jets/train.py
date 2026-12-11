"""訓練神經網路，並把每個模型的結果存成 cache（重跑時直接讀，不用再訓練）。

訓練的做法：每個 epoch 算 validation loss 和 AUC，留下 validation loss 最低的權重（keep="best"）。
keep="last"（M0、M0L）用最後一個 epoch 的權重；這時 best_epoch 只是記錄 validation loss 最低的 epoch，不是用的那個。
validation loss 停住就把學習率減半（ReduceLROnPlateau），連續 `patience` 個 epoch 沒進步就停（early stopping）。
影像模型（M2–M4）每個 batch 有一半機率翻轉 Δη、一半機率翻轉 Δφ（物理上是對稱的）。
loss 是 cross-entropy：L = -(1/N) * sum log p(正確的類別)。

cache：每個模型三個檔案放在 results/task3_cache/（或 COLLIDERLAB_RESULTS 指定的資料夾下）：
M*.pt（權重）、M*_scores.npy（test 的分數）、M*.json（設定、訓練曲線、結果；最後才寫，代表這個模型做完了）。
訓練設定或參數數量改了會自動重訓；其他改動（dropout、seed、影像範圍、channel、粒子特徵）偵測不到，要自己刪掉那個模型的檔案。

老師的 notebook 裡的 CNN 偶爾第一個 epoch 就卡住：每個噴流的輸出都一樣（AUC 0.5），大概是所有 ReLU 都輸出 0。
偵測到的話就換一個 seed 重來（最多 3 次），重來的次數記在 `restarts`。

函數 → 步驟：

    flip                 資料增強：隨機翻轉 Δη、Δφ
    predict              模型對一批噴流輸出 p(H→bb) = softmax(logits)[1]
    train_once           訓練一次（含 early stopping）；卡住就回傳 (None, None)
    fit                  讀 cache 或訓練（卡住會換 seed 重來），並更新 cache
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from colliderlab.jets import evaluate as ev
from colliderlab.jets.data import SEED, Split
from colliderlab.jets.inputs import ModelInputs, make_inputs
from colliderlab.jets.registry import ModelSpec


@dataclass
class TrainContext:
    """訓練需要的共同資料：輸入、標籤、切分、cache 資料夾、記錄函數。"""

    inputs: ModelInputs
    labels: np.ndarray
    split: Split
    cache_dir: Path
    log: Callable[[str], None]


@dataclass
class FitResult:
    """一個模型訓練（或讀 cache）的結果。"""

    model: nn.Module
    result: dict        # auc、acc、val_auc、params、epochs_run、best_epoch、train_seconds、restarts
    hist: dict          # 每個 epoch 的 train loss、validation loss、validation AUC，和 best_epoch
    scores: np.ndarray  # test 集每個噴流的 p(H→bb)


def flip(batch: tuple) -> tuple:
    """資料增強：各有一半機率翻轉 Δη（影像的第 2 軸）、Δφ（第 3 軸）。"""
    x = batch[0]
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[2])
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[3])
    return (x,) + tuple(batch[1:])


def predict(model: nn.Module, kind: str, ids: np.ndarray, inputs: ModelInputs, batch_size: int = 1024) -> np.ndarray:
    """模型對噴流 ids 輸出的 p(H→bb)：softmax(logits) 的第 2 個數。"""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            logits = model(*make_inputs(kind, ids[i:i + batch_size], inputs))
            out.append(torch.softmax(logits, 1)[:, 1].numpy())
    return np.concatenate(out)


def validation_loss(labels: np.ndarray, p: np.ndarray) -> float:
    """cross-entropy：-mean(log p(正確的類別))；加 1e-9 避免 log(0)。

    訓練時的 loss 是 nn.CrossEntropyLoss 從 logits 算的；這裡從機率算，p 極接近 0 或 1 時兩者會差一點（解答 notebook 也是從機率算）。
    """
    p_correct = np.where(labels == 1, p, 1 - p)  # H→bb 用 p，輕夸克用 1 - p
    return float(-np.mean(np.log(p_correct + 1e-9)))


def train_once(spec: ModelSpec, model: nn.Module, ctx: TrainContext, train_ids: np.ndarray):
    """訓練一次。網路在第 1 個 epoch 就卡住的話回傳 (None, None)，否則回傳 (model, hist)。

    用到 torch 的全域亂數（augmentation 的翻轉、dropout），呼叫前要先 `torch.manual_seed`；`train_and_save` 會做。
    """
    opt = torch.optim.Adam(model.parameters(), lr=spec.lr)
    if spec.patience:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    else:
        sched = None  # M0：固定學習率
    loss_fn = nn.CrossEntropyLoss()
    yt = torch.from_numpy(ctx.labels)
    hist = dict(train=[], val=[], val_auc=[])
    best = np.inf        # 目前最低的 validation loss
    best_state = None    # 那個 epoch 的權重
    best_epoch = 0
    bad = 0              # 連續幾個 epoch 沒進步
    t0 = time.time()
    val_ids = ctx.split.val
    for ep in range(spec.epochs):
        model.train()
        rng = np.random.default_rng(SEED + ep)  # 每個 epoch 用固定的 seed 洗牌一次
        perm = train_ids[rng.permutation(len(train_ids))]
        total = 0.0
        for i in range(0, len(perm), spec.batch):
            b = perm[i:i + spec.batch]
            batch = make_inputs(spec.kind, b, ctx.inputs)
            if spec.augment:
                batch = flip(batch)
            loss = loss_fn(model(*batch), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        pv = predict(model, spec.kind, val_ids, ctx.inputs)
        if ep == 0 and np.std(pv) < 1e-7:  # 每個噴流的輸出都一樣：卡住了
            return None, None
        vloss = validation_loss(ctx.labels[val_ids], pv)
        hist["train"].append(total / len(perm))
        hist["val"].append(vloss)
        hist["val_auc"].append(float(roc_auc_score(ctx.labels[val_ids], pv)))
        ctx.log(f"  [{spec.name}] epoch {ep + 1:2d}: train {hist['train'][-1]:.4f}  val {vloss:.4f}  "
                f"val AUC {hist['val_auc'][-1]:.4f}  ({time.time() - t0:.0f} s)")
        if sched:
            sched.step(vloss)
        if vloss < best:
            best = vloss
            best_state = copy.deepcopy(model.state_dict())  # 要複製一份，不然之後的訓練會改到它
            best_epoch = ep + 1
            bad = 0
        else:
            bad += 1
            if spec.patience and bad >= spec.patience:
                break
    if spec.keep == "best":
        model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    return model, hist


def kept_val_auc(hist: dict, keep: str) -> float:
    """留下來的那個 epoch 的 validation AUC（keep = "best" 是 validation loss 最低的，"last" 是最後一個）。"""
    return hist["val_auc"][hist["best_epoch"] - 1] if keep == "best" else hist["val_auc"][-1]


def count_parameters(model: nn.Module) -> int:
    """網路的參數個數。"""
    return sum(p.numel() for p in model.parameters())


def make_config(spec: ModelSpec, n_train: int, n_params: int) -> dict:
    """存進 cache 的訓練設定；之後用它判斷 cache 還能不能用。"""
    return dict(kind=spec.kind, epochs=spec.epochs, batch=spec.batch, lr=spec.lr, patience=spec.patience,
                keep=spec.keep, augment=spec.augment, n_train=n_train, params=n_params)


def cache_key(ctx: TrainContext, spec: ModelSpec) -> Path:
    """這個模型的 cache 檔名（不含副檔名），例如 results/task3_cache/M3。"""
    return ctx.cache_dir / spec.key


def fit(spec: ModelSpec, ctx: TrainContext, retrain: bool = False) -> FitResult:
    """讀 cache 或訓練一個模型。retrain = True 時不讀 cache、直接重訓並覆蓋。"""
    ctx.cache_dir.mkdir(parents=True, exist_ok=True)
    train_ids = ctx.split.train_small if spec.subset == "small" else ctx.split.train
    model = spec.make_model()
    config = make_config(spec, len(train_ids), count_parameters(model))
    key = cache_key(ctx, spec)
    cache_files = [key.with_suffix(".json"), key.with_suffix(".pt"), Path(str(key) + "_scores.npy")]
    if all(f.exists() for f in cache_files) and not retrain:  # 三個檔都在才讀；少一個就當沒有 cache，重訓
        with open(key.with_suffix(".json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        if saved["config"] == config:  # 設定一樣：直接讀，不重訓；test 的 AUC 從存下來的分數重算
            return load_from_cache(spec, ctx, model, saved)
        ctx.log(f"  [{spec.name}] saved result was trained with different settings - retraining")
    return train_and_save(spec, ctx, train_ids)


def load_from_cache(spec: ModelSpec, ctx: TrainContext, model: nn.Module, saved: dict) -> FitResult:
    """讀存好的權重、分數和結果。"""
    key = cache_key(ctx, spec)
    model.load_state_dict(torch.load(key.with_suffix(".pt"), weights_only=True))
    scores = np.load(str(key) + "_scores.npy")
    extra = {k: saved["result"][k] for k in ("params", "epochs_run", "best_epoch", "train_seconds", "restarts")}
    val_auc = kept_val_auc(saved["hist"], spec.keep)
    result = ev.evaluate(ctx.labels[ctx.split.test], scores, val_auc, extra)
    # 只印相對於結果資料夾的位置；印完整路徑會把執行者電腦的資料夾名稱寫進 log
    ctx.log(f"{spec.name:40s} validation AUC {val_auc:.4f}  (loaded from {key.parent.name}/{key.name}.*)")
    return FitResult(model, result, saved["hist"], scores)


def train_and_save(spec: ModelSpec, ctx: TrainContext, train_ids: np.ndarray, max_restarts: int = 3) -> FitResult:
    """從頭訓練（卡住就換 seed 重來），在 test 上評估，然後寫 cache。"""
    t0 = time.time()
    for restart in range(max_restarts + 1):
        torch.manual_seed(SEED + 1000 * restart)
        model, hist = train_once(spec, spec.make_model(), ctx, train_ids)
        if model is not None:
            break
        ctx.log(f"  [{spec.name}] output is identical for every jet after epoch 1 (dead network) - "
                f"restarting with seed {SEED + 1000 * (restart + 1)}")
    if model is None:
        raise RuntimeError(f"{spec.name}：試了 {max_restarts + 1} 次，網路每次都在第 1 個 epoch 卡住")
    extra = dict(params=count_parameters(model), epochs_run=len(hist["val"]), best_epoch=hist["best_epoch"],
                 train_seconds=time.time() - t0, restarts=restart)
    scores = predict(model, spec.kind, ctx.split.test, ctx.inputs)
    val_auc = kept_val_auc(hist, spec.keep)
    result = ev.evaluate(ctx.labels[ctx.split.test], scores, val_auc, extra)
    ctx.log(f"{spec.name:40s} validation AUC {val_auc:.4f}")
    save_cache(spec, ctx, model, train_ids, scores, result, hist)
    return FitResult(model, result, hist, scores)


def save_cache(spec: ModelSpec, ctx: TrainContext, model: nn.Module, train_ids: np.ndarray, scores: np.ndarray,
               result: dict, hist: dict) -> None:
    """寫 M*.pt、M*_scores.npy，最後才寫 M*.json。"""
    key = cache_key(ctx, spec)
    config = make_config(spec, len(train_ids), count_parameters(model))
    torch.save(model.state_dict(), key.with_suffix(".pt"))
    np.save(str(key) + "_scores.npy", scores)
    with open(key.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(dict(config=config, hist=hist, result=result), fh, ensure_ascii=False, indent=1)
