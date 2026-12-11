"""評估分類器：AUC、準確率、AUC 的 bootstrap 誤差、ROC 曲線上的點。

分數 s 越大越像 H→bb（signal，標籤 1）；輕夸克是 background（標籤 0）。

函數 → 公式或步驟：

    auc_score          AUC = P(signal 的分數 > background 的分數)，也就是 ROC 曲線下的面積（用 sklearn 算）
    accuracy           機率 > 0.5 就判成 H→bb；分數不是 [0, 1] 的機率時（例如噴流質量）沒有意義，回傳 NaN
    evaluate           一個模型在 test 上的 AUC、準確率，和 validation AUC
    bootstrap_indices  從 test 的 N 個噴流重抽 1,000 次（可以重複抽），每次抽 N 個；每個模型用同一組重抽
    auc_error95        每次重抽重算 AUC，取中間 95% 的範圍（第 2.5 到 97.5 百分位），誤差 = 範圍的一半
    roc_points         ROC 曲線：(背景效率 ε_q, 訊號效率 ε_s)；背景排斥 1/ε_q
    notebook_auc_formula  老師的 notebook 裡的「AUC」公式：對 threshold 積分，其實不是 AUC（會大於 1）
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

N_BOOT = 1000
BOOT_SEED = 0


def auc_score(labels: np.ndarray, score: np.ndarray) -> float:
    """AUC：隨機挑一個 signal 和一個 background，signal 的分數比較高的機率。完美分類器是 1，亂猜是 0.5。"""
    return float(roc_auc_score(labels, score))


def accuracy(labels: np.ndarray, score: np.ndarray) -> float:
    """準確率：score > 0.5 判成 H→bb。score 不在 [0, 1] 之間時沒有意義，回傳 NaN。"""
    if score.min() < 0 or score.max() > 1:
        return float("nan")
    return float(np.mean((score > 0.5) == labels))


def evaluate(labels: np.ndarray, score: np.ndarray, val_auc: float, extra: dict | None = None) -> dict:
    """一個模型的結果：test 的 AUC 和準確率、validation AUC，再加上 extra（參數數量、epoch 數等）。"""
    result = dict(auc=auc_score(labels, score), acc=accuracy(labels, score), val_auc=float(val_auc))
    if extra:
        result.update(extra)
    return result


def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """重抽的編號，形狀 (n_boot, n)：每一列是從 0..n-1 隨機抽 n 個（可重複）。"""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def auc_error95(labels: np.ndarray, score: np.ndarray, boot_idx: np.ndarray) -> float:
    """AUC 的 95% 統計誤差：重抽後 AUC 分佈的 [2.5%, 97.5%] 範圍的一半。只反映 test 樣本有限造成的誤差。"""
    s = np.asarray(score, np.float64)
    aucs = [roc_auc_score(labels[i], s[i]) for i in boot_idx]
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float((hi - lo) / 2)


def roc_points(labels: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC 曲線的點 (fpr, tpr)：fpr = 輕夸克被判成 H→bb 的比例 ε_q，tpr = H→bb 被判對的比例 ε_s。"""
    fpr, tpr, _ = roc_curve(labels, score)
    return fpr, tpr


def notebook_auc_formula(labels: np.ndarray, probability: np.ndarray) -> float:
    """老師的 notebook 裡的「AUC」：對 threshold t 從 -1 到 1 積分 H→bb 的效率（梯形法，間隔 0.02）。

    score = p(H→bb) - p(q) = 2p - 1。這個積分不是 AUC（同一個 CNN 會得到 1.52，AUC 不可能大於 1）；
    這裡算它只是為了在結果裡說明這個公式的問題，分析用的是 auc_score。
    """
    s = 2 * probability - 1
    eff = [np.mean(s[labels == 1] > t) for t in np.linspace(-1, 1, 101)]
    return float((np.sum(eff) - 0.5 * eff[0] - 0.5 * eff[-1]) * 0.02)
