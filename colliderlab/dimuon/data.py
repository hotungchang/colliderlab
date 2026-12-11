"""讀 dimuon 資料，算每一對 μ子的 invariant mass。

資料檔每一列是一個事件裡的兩個 μ子：動量 (px, py, pz) 和電荷 q。
μ⁺μ⁻ 是同一個母粒子衰變來的話，兩個 μ子合起來的 invariant mass 就是母粒子的質量
（公式在 kinematics.invariant_mass：M = sqrt((E1 + E2)^2 - |p1 + p2|^2)）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from colliderlab import kinematics
from colliderlab.paths import read_tree

M_MU = 0.105658  # μ子的質量 [GeV]


@dataclass
class DimuonData:
    """讀進來的 μ子對：`mass` 是每對的 invariant mass [GeV]（float64）。"""

    mass: np.ndarray
    n_pairs: int
    all_opposite_sign: bool  # 每一對的電荷是否都相反（μ⁺μ⁻）


def pair_mass(columns: dict[str, np.ndarray]) -> np.ndarray:
    """從欄位 px1…pz2 算每一對的 invariant mass [GeV]。

    資料是 float32，先用 float32 算（老師的 notebook 和解答 notebook 都是這樣），最後才轉成 float64 去做 fit。
    """
    p1 = kinematics.stack_momentum(columns["px1"], columns["py1"], columns["pz1"])
    p2 = kinematics.stack_momentum(columns["px2"], columns["py2"], columns["pz2"])
    return kinematics.invariant_mass(p1, p2, M_MU, M_MU).astype(np.float64)


def load_dimuon() -> DimuonData:
    """讀 task1 的資料檔，回傳 invariant mass 和簡單的檢查結果。"""
    columns = read_tree("dimuon")
    opposite = bool(np.all(columns["q1"] * columns["q2"] < 0))
    mass = pair_mass(columns)
    return DimuonData(mass=mass, n_pairs=len(mass), all_opposite_sign=opposite)
