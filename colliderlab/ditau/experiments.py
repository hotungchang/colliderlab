"""實驗 E0–E6 的設定、兩個對照組，和跑實驗的函數。

每個實驗都接在前一個後面改一點（E1 改了兩件事；E4 一次換掉整套網路和訓練設定，對應作業的提示一）：

    E0  老師的 notebook 裡的模型（6 個輸入、6→64→2、目標 gen_p/rec_p，跑滿 50 個 epoch）
    E1  輸入和目標都標準化，改用 validation loss 最低的 epoch
    E2  加上 τ 的可見質量 rec_m
    E3  改用轉動不變的特徵（pT、η、Δφ、M_vis 等）
    E4  較大的網路 3×128、SiLU、dropout、AdamW、cosine 學習率、early stopping（提示一）
    E5  目標改成 log(gen_p/rec_p)
    E6  三個方向的修正（提示二）

函數 -> 步驟：

    baseline_results  對照組：不修正（REC 直接算 M）、固定縮放（p × mean(|p_gen|)/mean(|p_rec|)，用 train 算）
    train_experiment  做資料 → 用 train 的平均和標準差標準化 → 訓練 → 包成 TrainedModel
    evaluate          在 test 上算 M(ττ) 和各項指標；也算 validation 上的 rms（val_rms），比較模型時可以不看 test
    run_experiments   依序跑一組實驗（每個實驗開頭 torch.manual_seed(SEED)，彼此獨立）
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from colliderlab.ditau.data import SEED, DitauData, Momenta, split_momenta
from colliderlab.ditau.features import dataset
from colliderlab.ditau.metrics import summarize, tau_pair_mass, tau_resolution
from colliderlab.ditau.model import MLP
from colliderlab.ditau.train import train
from colliderlab.ditau.trained import ExperimentConfig, TrainedModel, short_name

# 小網路（E0–E3）：一個 64 個神經元的隱藏層，ReLU，跑 50 個 epoch
SMALL = dict(hidden=(64,), act="relu", epochs=50, batch=128, lr=1e-3)
# 大網路（E4–E6）：3 層 × 128、SiLU、dropout 0.2、AdamW（weight decay 1e-4）、cosine 學習率、early stopping
# 一開始試 4 層 × 256、幾乎沒有 regularization，validation loss 很快就往上（overfitting：微中子帶走多少
# 本來就有隨機性，大網路會去記雜訊）。比了幾組（4×256、3×128，dropout 0.1、0.2），選 E6 的 validation loss 最低的這組。
DEEP = dict(hidden=(128, 128, 128), act="silu", dropout=0.2, epochs=150, batch=512, lr=1e-3, wd=1e-4,
            cosine=True, patience=20)

EXPERIMENTS: dict[str, ExperimentConfig] = {
    "E0 Baseline (notebook)": ExperimentConfig(feat="raw6", targ="ratio", std=False, keep="last", **SMALL),
    "E1 + standardised inputs": ExperimentConfig(feat="raw6", targ="ratio", std=True, **SMALL),
    "E2 + visible tau mass": ExperimentConfig(feat="raw8", targ="ratio", std=True, **SMALL),
    "E3 physics features": ExperimentConfig(feat="phys", targ="ratio", std=True, **SMALL),
    "E4 deep network": ExperimentConfig(feat="phys", targ="ratio", std=True, **DEEP),
    "E5 log-ratio target": ExperimentConfig(feat="phys", targ="log", std=True, **DEEP),
    "E6 3-direction correction": ExperimentConfig(feat="phys", targ="local3d", std=True, **DEEP),
}
NO_CORRECTION = "REC (no correction)"
FIXED_SCALING = "Fixed scaling"


@dataclass
class Outcome:
    """一次跑實驗的全部產出：各方法的指標、test 的 M(ττ)、訓練曲線、訓練好的網路、固定縮放的係數。"""

    results: dict[str, dict] = field(default_factory=dict)
    masses: dict[str, np.ndarray] = field(default_factory=dict)
    hists: dict[str, dict] = field(default_factory=dict)
    trained: dict[str, TrainedModel] = field(default_factory=dict)
    fixed_scale: tuple[float, float] = (1.0, 1.0)


def resolve_names(wanted: list[str] | None) -> list[str]:
    """把 ["E0", "E3"] 這種代號換成完整的實驗名稱；None 代表全部。

    回傳的順序固定是 E0 → E6，和輸入的順序無關。
    """
    if not wanted:
        return list(EXPERIMENTS)
    by_short = {short_name(name): name for name in EXPERIMENTS}
    unknown = [w for w in wanted if w not in by_short]
    if unknown:
        raise ValueError(f"不認得的實驗 {unknown}，可用的有 {list(by_short)}")
    names = []
    for short, full in by_short.items():  # 照 EXPERIMENTS 的順序走，所以結果一定是 E0 → E6
        if short in wanted:
            names.append(full)
    return names


def baseline_results(train: Momenta, test: Momenta, val: Momenta, outcome: Outcome) -> None:
    """兩個對照組，結果寫進 outcome。

    不修正：直接用 REC 動量和 REC 質量算 M。
    固定縮放：每顆 τ 的動量乘 s_i = mean(|p_gen|) / mean(|p_rec|)（用 train 算），τ 質量設成 PDG 值。
    """
    # 不修正
    mass = tau_pair_mass(test.r1, test.r2, test.rm1, test.rm2)
    result = summarize(mass)
    result.update(tau_resolution(test.r1, test.r2, test.g1, test.g2))
    result["val_rms"] = summarize(tau_pair_mass(val.r1, val.r2, val.rm1, val.rm2))["rms"]
    outcome.results[NO_CORRECTION] = result
    outcome.masses[NO_CORRECTION] = mass

    # 固定縮放：兩顆 τ 各一個係數
    s1 = float(np.linalg.norm(train.g1, axis=1).mean() / np.linalg.norm(train.r1, axis=1).mean())
    s2 = float(np.linalg.norm(train.g2, axis=1).mean() / np.linalg.norm(train.r2, axis=1).mean())
    outcome.fixed_scale = (s1, s2)
    mass = tau_pair_mass(test.r1 * s1, test.r2 * s2)
    result = summarize(mass)
    result.update(tau_resolution(test.r1 * s1, test.r2 * s2, test.g1, test.g2))
    result["val_rms"] = summarize(tau_pair_mass(val.r1 * s1, val.r2 * s2))["rms"]
    outcome.results[FIXED_SCALING] = result
    outcome.masses[FIXED_SCALING] = mass


def train_experiment(cfg: ExperimentConfig, train_mom: Momenta, val_mom: Momenta,
                     seed: int = SEED) -> tuple[TrainedModel, dict]:
    """做資料 → 標準化（只用 train 的平均和標準差）→ 訓練。回傳 (TrainedModel, hist)。

    標準化：x' = (x - mean_train(x)) / std_train(x)，目標同理；網路預測標準化後的目標。
    seed 只有換 seed 再訓練（analysis.seed_test）時才改。
    """
    torch.manual_seed(seed)
    xtr, ytr = dataset(train_mom, cfg.feat, cfg.targ)
    xva, yva = dataset(val_mom, cfg.feat, cfg.targ)
    if cfg.std:
        xm = xtr.mean(0)
        xs = xtr.std(0)
        ym = ytr.mean(0)
        ys = ytr.std(0)
    else:  # E0：不標準化，等於減 0、除 1
        xm, xs = 0.0, 1.0
        ym, ys = 0.0, 1.0
    model = MLP(xtr.shape[1], list(cfg.hidden), ytr.shape[1], cfg.act, cfg.dropout)
    model, hist = train(model, (xtr - xm) / xs, (ytr - ym) / ys, (xva - xm) / xs, (yva - ym) / ys,
                        epochs=cfg.epochs, batch=cfg.batch, lr=cfg.lr, wd=cfg.wd, cosine=cfg.cosine,
                        patience=cfg.patience, keep=cfg.keep)
    return TrainedModel(cfg, model, xm, xs, ym, ys), hist


def evaluate(trained: TrainedModel, hist: dict, secs: float, test: Momenta, val: Momenta) -> tuple[dict, np.ndarray]:
    """在 test 上算 M(ττ) 和指標；回傳 (指標 dict, test 的 M(ττ))。val_rms 是 validation 上的 M(ττ) rms。"""
    pc1, pc2 = trained.correct(test.r1, test.rm1, test.r2, test.rm2)
    mass = tau_pair_mass(pc1, pc2)
    result = summarize(mass)
    result.update(tau_resolution(pc1, pc2, test.g1, test.g2))
    result["params"] = sum(p.numel() for p in trained.model.parameters())
    result["epochs_run"] = len(hist["val"])
    result["best_epoch"] = hist["best_epoch"]
    result["train_seconds"] = secs
    result["val_rms"] = summarize(trained.mass(val.r1, val.rm1, val.r2, val.rm2))["rms"]
    result["target"] = trained.config.targ
    return result, mass


def log_line(name: str, r: dict) -> str:
    """訓練記錄的一行：名稱、各項指標、epoch 數和訓練秒數。"""
    return (f"{name:30s} mean {r['mean']:6.2f}  rms {r['rms']:5.2f}  rms/mean {r['rel']:.3f}  σ68 {r['s68']:5.2f}  "
            f"tau-p σ68 {100 * r['p_s68']:4.1f}%  [{r['epochs_run']} ep, best {r['best_epoch']}, "
            f"{r['train_seconds']:.0f} s]")


def run_experiments(data: DitauData, names: list[str] | None = None,
                    on_done: Callable[[str, dict, TrainedModel], None] | None = None) -> Outcome:
    """跑兩個對照組和 names 指定的實驗（預設 E0–E6 全部）。

    每個實驗跑完會呼叫 on_done(完整名稱, 指標, 訓練好的網路)，讓呼叫的人印記錄或存檔。
    """
    train_mom = split_momenta(data, "train")
    val_mom = split_momenta(data, "val")
    test_mom = split_momenta(data, "test")
    outcome = Outcome()
    baseline_results(train_mom, test_mom, val_mom, outcome)
    for name in resolve_names(names):
        t0 = time.time()
        trained, hist = train_experiment(EXPERIMENTS[name], train_mom, val_mom)
        secs = time.time() - t0
        result, mass = evaluate(trained, hist, secs, test_mom, val_mom)
        outcome.results[name] = result
        outcome.masses[name] = mass
        outcome.hists[name] = hist
        outcome.trained[name] = trained
        if on_done:
            on_done(name, result, trained)
    return outcome
