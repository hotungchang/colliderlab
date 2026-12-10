"""衡量 M(ττ) 分佈寬度和 τ 動量準確度的指標。

作業要看的是 rms（越窄越好）。rms 很受少數極端事件影響，所以另外看 σ68（中間 68% 事件範圍的一半）。

函數 -> 公式：
    tau_pair_mass   M(ττ) = sqrt((E1 + E2)^2 - |p1 + p2|^2)，τ 質量預設用 PDG 值
    summarize       mean、rms = std(M)、rel = rms/mean、median、σ68 = (q84 - q16)/2
    tau_resolution  每顆 τ 的相對誤差 r = |p_修正| / |p_gen| - 1 的 rms 和 σ68
"""
from __future__ import annotations

import numpy as np

from colliderlab import kinematics as kin
from colliderlab.ditau.data import M_TAU


def tau_pair_mass(p1: np.ndarray, p2: np.ndarray, m1=M_TAU, m2=M_TAU) -> np.ndarray:
    """兩顆 τ 的 invariant mass M(ττ) [GeV]。p1、p2：形狀 (N, 3) 的動量 [GeV]；m1、m2：τ 質量 [GeV]。"""
    return kin.invariant_mass(p1, p2, m1, m2)


def sigma68(values: np.ndarray) -> float:
    """σ68 = (q84 - q16) / 2：中間 68% 事件的範圍的一半。q16、q84 是 16% 和 84% 分位數。"""
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return float((q84 - q16) / 2)


def summarize(m: np.ndarray) -> dict[str, float]:
    """一個 M(ττ) 分佈的摘要：平均、rms（標準差）、rms/mean、中位數、σ68，單位 GeV（rel 沒有單位）。"""
    q50 = np.quantile(m, 0.5)
    return dict(mean=float(m.mean()), rms=float(m.std()), rel=float(m.std() / m.mean()),
                median=float(q50), s68=sigma68(m))


def tau_resolution(pc1: np.ndarray, pc2: np.ndarray, pg1: np.ndarray, pg2: np.ndarray) -> dict[str, float]:
    """每顆 τ 動量大小的相對誤差 r = |p_修正| / |p_gen| - 1（兩顆 τ 合在一起算）的 rms 和 σ68。"""
    ratio1 = np.linalg.norm(pc1, axis=1) / np.linalg.norm(pg1, axis=1)
    ratio2 = np.linalg.norm(pc2, axis=1) / np.linalg.norm(pg2, axis=1)
    r = np.concatenate([ratio1, ratio2]) - 1
    return dict(p_rms=float(r.std()), p_s68=sigma68(r))
