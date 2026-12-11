"""網路的輸入（features）、回歸目標（targets），以及把網路輸出還原成修正後 τ 動量的 decode。

輸入 feat：
    raw6   兩顆 τ 的 (px, py, pz)，老師的 notebook 用的輸入
    raw8   raw6 再加 rec_m1、rec_m2（衰變模式不同，微中子帶走的比例不一樣）
    phys   轉動不變的量：每顆 τ 的 log pT、η、log p、rec_m，加上 |Δφ|、Δη、log M_vis、
           log(1 + 可見系統的 pT)、pT1/(pT1 + pT2)。整個事件繞束流軸轉一個角度，物理不變，
           但 px、py 會變；直接給不會變的量，網路就不用自己學。

目標 targ（每顆 τ 各一組）：
    ratio     gen_p / rec_p（老師的 notebook 用的目標）。尾巴很長
    log       log(gen_p / rec_p)，尾巴短很多
    local3d   三個方向。在 REC τ 的局部座標（u 沿著 τ，e1、e2 和它垂直）預測
              log(p_gen·u / |p_rec|)、(p_gen·e1)/(p_gen·u)、(p_gen·e2)/(p_gen·u)

函數 -> 步驟：
    features     依 feat 組出輸入矩陣 (N, n_features)
    local_frame  u = p/|p|、e1 = (-uy, ux, 0)/|...|、e2 = u × e1（三個互相垂直的單位向量）
    targets      依 targ 組出目標矩陣 (N, n_targets)
    decode       targets 的反運算：網路輸出 → 修正後的兩顆 τ 動量
    dataset      一份事件 → (輸入, 目標)
"""
from __future__ import annotations

import numpy as np

from colliderlab import kinematics as kin
from colliderlab.ditau.data import Momenta
from colliderlab.ditau.metrics import tau_pair_mass


def phys_features(p1: np.ndarray, m1: np.ndarray, p2: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """轉動不變的輸入（13 欄，順序固定；第 11 欄是 log M_vis，M_vis 是兩顆 REC τ 的 invariant mass）。"""
    pt1 = kin.transverse_momentum(p1[:, 0], p1[:, 1])
    pt2 = kin.transverse_momentum(p2[:, 0], p2[:, 1])
    pp1 = np.linalg.norm(p1, axis=1)
    pp2 = np.linalg.norm(p2, axis=1)
    eta1 = kin.pseudorapidity(p1[:, 2], pp1)
    eta2 = kin.pseudorapidity(p2[:, 2], pp2)
    phi1 = kin.azimuth(p1[:, 0], p1[:, 1])
    phi2 = kin.azimuth(p2[:, 0], p2[:, 1])
    dphi = np.abs(kin.wrap_angle(phi1 - phi2))
    pt_pair = kin.transverse_momentum(p1[:, 0] + p2[:, 0], p1[:, 1] + p2[:, 1])  # 可見系統的 pT
    m_vis = tau_pair_mass(p1, p2, m1, m2)
    columns = [np.log(pt1), np.log(pt2), eta1, eta2, np.log(pp1), np.log(pp2), m1, m2, dphi, eta1 - eta2,
               np.log(m_vis), np.log1p(pt_pair), pt1 / (pt1 + pt2)]
    return np.stack(columns, axis=1)


def features(p1: np.ndarray, m1: np.ndarray, p2: np.ndarray, m2: np.ndarray, kind: str) -> np.ndarray:
    """依 kind（"raw6" / "raw8" / "phys"）組出網路的輸入矩陣。p：(N, 3) 動量 [GeV]；m：質量 [GeV]。"""
    if kind == "raw6":
        return np.hstack([p1, p2])
    if kind == "raw8":
        return np.hstack([p1, p2, m1[:, None], m2[:, None]])
    if kind == "phys":
        return phys_features(p1, m1, p2, m2)
    raise ValueError(f"不認得的輸入種類 {kind!r}，可用的有 raw6、raw8、phys")


def local_frame(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """以動量 p 的方向為 z 軸的局部座標 (u, e1, e2)：u = p/|p|，e1 垂直 u 而且在 x-y 平面，e2 = u × e1。

    p 剛好沿著 z 軸（px = py = 0）時 e1 的長度是 0，除下去會得到 NaN；資料裡沒有這種事件。
    """
    u = p / np.linalg.norm(p, axis=1, keepdims=True)
    e1 = np.stack([-u[:, 1], u[:, 0], np.zeros(len(u))], axis=1)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    return u, e1, e2


def targets(r1: np.ndarray, r2: np.ndarray, g1: np.ndarray, g2: np.ndarray, kind: str) -> np.ndarray:
    """回歸目標。r：REC 動量；g：GEN 動量（都是 (N, 3)）；kind 是 "ratio" / "log" / "local3d"。"""
    if kind in ("ratio", "log"):
        ratio1 = np.linalg.norm(g1, axis=1) / np.linalg.norm(r1, axis=1)
        ratio2 = np.linalg.norm(g2, axis=1) / np.linalg.norm(r2, axis=1)
        t = np.stack([ratio1, ratio2], axis=1)
        if kind == "ratio":
            return t
        return np.log(t)
    if kind != "local3d":
        raise ValueError(f"不認得的目標種類 {kind!r}，可用的有 ratio、log、local3d")
    out = []
    for r, g in ((r1, g1), (r2, g2)):
        u, e1, e2 = local_frame(r)
        # 約 2.5% 的事件有一顆 REC τ 的方向和 GEN 差很多（重建錯了），目標限制住，免得它們主導 MSE。
        # validation loss 用的也是限制過的目標；評估時 test 的 M(ττ) 是用網路輸出 decode 算的，和這個限制無關。
        g_along = (g * u).sum(1)  # GEN 在 REC 方向上的分量
        gl = np.maximum(g_along, 0.1 * np.linalg.norm(g, axis=1))  # 至少是 |p_gen| 的 10%
        out.append(np.log(gl / np.linalg.norm(r, axis=1)))
        out.append(np.clip((g * e1).sum(1) / gl, -0.1, 0.1))
        out.append(np.clip((g * e2).sum(1) / gl, -0.1, 0.1))
    return np.stack(out, axis=1)


def decode(pred: np.ndarray, r1: np.ndarray, r2: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """網路輸出 → 修正後的兩顆 τ 動量。

    ratio：p = r * t；log：p = r * exp(t)；
    local3d：p = |r| * exp(t0) * (u + t1 e1 + t2 e2)（每顆 τ 用自己的三個輸出）。
    """
    if kind == "ratio":
        return r1 * pred[:, :1], r2 * pred[:, 1:2]
    if kind == "log":
        return r1 * np.exp(pred[:, :1]), r2 * np.exp(pred[:, 1:2])
    if kind != "local3d":
        raise ValueError(f"不認得的目標種類 {kind!r}，可用的有 ratio、log、local3d")
    res = []
    for j, r in enumerate((r1, r2)):
        u, e1, e2 = local_frame(r)
        t0 = pred[:, 3 * j]      # 第 j 顆 τ 的三個輸出在第 3j、3j+1、3j+2 欄
        t1 = pred[:, 3 * j + 1]
        t2 = pred[:, 3 * j + 2]
        size = np.linalg.norm(r, axis=1) * np.exp(t0)
        direction = u + t1[:, None] * e1 + t2[:, None] * e2
        res.append(size[:, None] * direction)
    return res[0], res[1]


def dataset(mom: Momenta, feat: str, targ: str) -> tuple[np.ndarray, np.ndarray]:
    """一份事件 → (輸入矩陣, 目標矩陣)。"""
    x = features(mom.r1, mom.rm1, mom.r2, mom.rm2, feat)
    y = targets(mom.r1, mom.r2, mom.g1, mom.g2, targ)
    return x, y
