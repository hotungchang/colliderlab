"""噴流整體的物理量（global features），以及只用物理量的簡單分類器。

H→bb 噴流的質量集中在 Higgs 質量附近；b、c 強子常常半輕子衰變，放出電子或 μ 子，
所以 H→bb 噴流比較常有輕子。這些量先拿來當簡單的 baseline，之後也餵給 M4、M6。

函數 → 公式或步驟：

    global_features    每個噴流 11 個數（見 GLOBAL_NAMES）
                       girth = sum_i z_i * dR_i，z_i = pT_i / pT(jet)，dR_i = 粒子 i 到噴流軸的距離
                       leading-particle pT fraction = 最大的 z_i
                       max lepton pT fraction = 輕子裡最大的 z_i，沒有輕子就是 0
    lepton_score       輕子個數；個數一樣就比最硬輕子的 pT 比例（乘 1e-3 當 tie-breaker）
    standardize        (x - 平均) / 標準差，平均和標準差只用 train 的噴流
    lepton_fraction    train 噴流裡至少有一個電子或 μ 子的比例
"""
from __future__ import annotations

import numpy as np

from colliderlab.jets.data import LEPTON_CODES, JetData

GLOBAL_NAMES = ["log jet pT", "jet mass", "n particles", "n charged", "n photons", "n neutral hadrons",
                "n electrons", "n muons", "leading-particle pT fraction", "girth Σz·ΔR", "max lepton pT fraction"]

N_GLOBAL = len(GLOBAL_NAMES)

# GLOBAL_NAMES 裡幾個欄位的位置（global_features 的第幾欄）
COL_JET_MASS = 1
COL_N_PARTICLES = 2
COL_N_ELECTRONS = 6
COL_N_MUONS = 7
COL_LEPTON_FRACTION = 10


def is_lepton(code: np.ndarray) -> np.ndarray:
    """哪些粒子是輕子（電子或 μ 子）。"""
    return np.isin(code, LEPTON_CODES)


def per_jet_sum(data: JetData, mask: np.ndarray, weight=None) -> np.ndarray:
    """對每個噴流，把 mask 為真的粒子（乘上 weight）加起來。例如 mask = (code == 0) 就是光子個數。"""
    if weight is None:
        weight = 1.0  # 沒給權重就是數個數
    return np.bincount(data.jet, weight * mask, data.n_jets)


def global_features(data: JetData) -> np.ndarray:
    """每個噴流的 11 個整體特徵，形狀 (n_jets, 11)，欄位順序見 GLOBAL_NAMES。"""
    code = data.code
    n_part = np.bincount(data.jet, minlength=data.n_jets).astype(float)
    n_charged = per_jet_sum(data, data.charge != 0)
    n_photons = per_jet_sum(data, code == 0)
    n_neutral = per_jet_sum(data, code == 7)
    n_electrons = per_jet_sum(data, np.isin(code, [1, 2]))
    n_muons = per_jet_sum(data, np.isin(code, [3, 4]))
    # np.maximum.reduceat：從每個噴流的第一個粒子 (data.start) 開始，取到下一個噴流之前的最大值。
    # 例：z = [0.5, 0.3, 0.2, 0.9, 0.1]、start = [0, 3]（第一個噴流是前 3 個粒子）→ [0.5, 0.9]
    lead_frac = np.maximum.reduceat(data.z, data.start)
    girth = per_jet_sum(data, 1.0, data.z * data.dr)  # mask 傳 1.0：每個粒子都算，權重是 z·ΔR
    lep_frac = np.maximum.reduceat(np.where(is_lepton(code), data.z, 0.0), data.start)
    columns = [np.log(data.jpt), data.jmass, n_part, n_charged, n_photons, n_neutral,
               n_electrons, n_muons, lead_frac, girth, lep_frac]  # 順序同 GLOBAL_NAMES
    return np.stack(columns, axis=1)


def lepton_score(features: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """只用輕子的分數：輕子個數，一樣多就比最硬輕子的 pT 比例。"""
    return features[ids, COL_N_ELECTRONS] + features[ids, COL_N_MUONS] + 1e-3 * features[ids, COL_LEPTON_FRACTION]


def standardize(x: np.ndarray, train_ids: np.ndarray) -> np.ndarray:
    """把每一欄減掉 train 噴流的平均、除以標準差，轉成 float32（神經網路的輸入）。"""
    mean = x[train_ids].mean(0)
    std = x[train_ids].std(0)
    return ((x - mean) / std).astype(np.float32)


def lepton_fraction(features: np.ndarray, labels: np.ndarray, train_ids: np.ndarray) -> dict:
    """train 噴流裡至少有一個電子或 μ 子的比例，分 H→bb（hbb）和輕夸克（q）。"""
    has_lepton = (features[:, COL_N_ELECTRONS] + features[:, COL_N_MUONS]) > 0
    train_labels = labels[train_ids]
    hbb = float(has_lepton[train_ids][train_labels == 1].mean())
    q = float(has_lepton[train_ids][train_labels == 0].mean())
    return {"hbb": hbb, "q": q}
