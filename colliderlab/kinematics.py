"""Four-momentum（四維動量）的基本公式。

偵測器量到的是每個粒子的動量 p = (px, py, pz)。知道粒子的質量 m 之後，
能量就是 E = sqrt(|p|^2 + m^2)，(E, p) 合起來就是 four-momentum。
這裡用自然單位（c = 1），能量、動量、質量的單位都是 GeV。

函數和公式：

    energy               E = sqrt(|p|^2 + m^2)
    invariant_mass       M = sqrt((E1 + E2)^2 - |p1 + p2|^2)
    momentum_magnitude   |p| = sqrt(px^2 + py^2 + pz^2)
    transverse_momentum  pT = sqrt(px^2 + py^2)
    azimuth              φ = atan2(py, px)
    pseudorapidity       η = artanh(pz / |p|)
    wrap_angle           把角度摺回 [-π, π)
    delta_r              ΔR = sqrt(Δη^2 + Δφ^2)

座標：z 軸沿著 beam 的方向，x-y 平面和 beam 垂直（transverse plane）。
"""
from __future__ import annotations

import numpy as np


def stack_momentum(px, py, pz) -> np.ndarray:
    """把三個分量（各 N 個）疊成形狀 (N, 3) 的動量 array。"""
    return np.stack([px, py, pz], axis=1)


def energy(p: np.ndarray, m) -> np.ndarray:
    """粒子的能量 E = sqrt(|p|^2 + m^2)。p 的形狀是 (N, 3)，m 可以是一個數或 N 個數，單位 GeV。"""
    return np.sqrt((p**2).sum(1) + m**2)


def invariant_mass(p1: np.ndarray, p2: np.ndarray, m1, m2) -> np.ndarray:
    """兩個粒子合起來的 invariant mass：M = sqrt((E1 + E2)^2 - |p1 + p2|^2)。

    如果這兩個粒子是同一個母粒子衰變來的，M 就是母粒子的質量，
    而且不管母粒子跑多快、往哪個方向飛，算出來都一樣（Lorentz invariant）。

    p1、p2 的形狀是 (N, 3)，m1、m2 是兩個粒子的質量，單位 GeV。
    浮點數的捨入誤差可能讓根號裡面變成一點點負的，這時當成 0。
    """
    e = energy(p1, m1) + energy(p2, m2)
    return np.sqrt(np.maximum(e**2 - ((p1 + p2)**2).sum(1), 0))


def momentum_magnitude(px, py, pz):
    """動量的大小 |p| = sqrt(px^2 + py^2 + pz^2)。"""
    return np.sqrt(px**2 + py**2 + pz**2)


def transverse_momentum(px, py):
    """pT = sqrt(px^2 + py^2)：動量在垂直 beam 的平面上的大小。"""
    return np.hypot(px, py)


def azimuth(px, py):
    """φ = atan2(py, px)：繞著 beam 軸的角度（弧度），範圍 (-π, π]。"""
    return np.arctan2(py, px)


def pseudorapidity(pz, p):
    """η = artanh(pz / |p|)，等於 -ln(tan(θ/2))，θ 是和 beam 軸的夾角。

    η = 0 是垂直 beam 的方向，|η| 越大越靠近 beam。p 是動量的大小 |p|。
    """
    return np.arctanh(pz / p)


def wrap_angle(angle):
    """把角度（或兩個角度的差）摺回 [-π, π)，輸入輸出都是弧度。

    例如 350° 和 10° 其實只差 20°，不是 340°。
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


def delta_r(deta, dphi):
    """η-φ 平面上的距離 ΔR = sqrt(Δη^2 + Δφ^2)。dphi 要先用 wrap_angle 摺過。"""
    return np.hypot(deta, dphi)
