"""訓練迴圈：mini-batch、MSE loss、Adam / AdamW、cosine 學習率、early stopping。

每個 epoch 先用 torch.randperm 打亂 train 的順序再切成 batch；dropout 也用 torch 的亂數。
這兩個地方用亂數的順序會影響結果，改了就和解答 notebook 的數字（tests/reference/）對不起來。

每個 epoch 算一次 validation loss，留下最低的那組權重（keep="best"）；
keep="last" 則用最後一個 epoch 的權重（E0 照老師的 notebook 這樣做）。
keep="last" 時 hist["best_epoch"] 只是記錄 validation loss 最低的 epoch，實際用的權重是最後一個 epoch 的。
patience 個 epoch 沒有進步就提早結束。
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def train(model: nn.Module, xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, yva: np.ndarray, *,
          epochs: int, batch: int, lr: float, wd: float = 0.0, cosine: bool = False,
          patience: int | None = None, keep: str = "best") -> tuple[nn.Module, dict]:
    """訓練 model，回傳 (model, hist)。

    loss = mean((model(x) - y)^2)（MSE）；wd > 0 用 AdamW（weight decay），否則用 Adam。
    hist["train"]、hist["val"] 是每個 epoch 的 loss，hist["best_epoch"] 是 validation loss 最低的 epoch（從 1 算起）。
    keep="last" 時 best_epoch 也是這樣算，但回傳的 model 是最後一個 epoch 的權重。
    """
    xtr_t = torch.as_tensor(xtr, dtype=torch.float32)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32)
    xva_t = torch.as_tensor(xva, dtype=torch.float32)
    yva_t = torch.as_tensor(yva, dtype=torch.float32)
    if wd:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    if cosine:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    else:
        sched = None
    loss_fn = nn.MSELoss()
    hist = dict(train=[], val=[])
    best = np.inf        # 目前最低的 validation loss
    best_state = None    # 那個 epoch 的權重
    best_epoch = 0
    bad = 0              # 連續幾個 epoch 沒進步
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(xtr_t))
        total = 0.0
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            loss = loss_fn(model(xtr_t[b]), ytr_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)  # MSELoss 是這個 batch 的平均，乘回事件數再加總
        if sched:
            sched.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(xva_t), yva_t).item()
        hist["train"].append(total / len(xtr_t))
        hist["val"].append(val)
        # val 是 NaN 時 val < best 是 False，不會被當成最好的 epoch
        if val < best:
            best = val
            best_state = copy.deepcopy(model.state_dict())  # 要複製一份，不然之後的訓練會改到它
            best_epoch = epoch + 1
            bad = 0
        else:
            bad += 1
            if patience and bad >= patience:
                break
    if best_state is None:
        raise RuntimeError("每個 epoch 的 validation loss 都是 NaN，沒有可以留下的權重")
    if keep == "best":
        model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    return model, hist
