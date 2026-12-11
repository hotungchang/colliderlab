"""讀 fat-jet 資料，算每個粒子相對於噴流的運動學量，並把 80,000 個噴流固定切成 train / validation / test。

資料是兩個 ROOT 檔：H→bb 的 fat jet 和輕夸克的 jet，各 40,000 個噴流。檔案裡每一列是一個粒子：
`id`（它屬於第幾個噴流）、`code`（粒子種類的代碼）、動量 (px, py, pz)。粒子當成沒有質量（E = |p|）。
H→bb 的噴流編號是 0–39999，輕夸克的編號加 40000，合在一起處理。

load_jet_data / build_jet_data 讀檔、合併，再算這些量（公式用 kinematics.py 的）：

    噴流的動量 (jx, jy, jz) = 噴流裡所有粒子動量的總和
    jpt = sqrt(jx^2 + jy^2)，jeta = artanh(jz / |j|)，jphi = atan2(jy, jx)
    jmass = sqrt(max(E^2 - |j|^2, 0))，E = 所有粒子 |p| 的總和
    deta = eta - jeta，dphi = phi - jphi（摺回 [-π, π)），dR = sqrt(deta^2 + dphi^2)
    z = pT / jpt    每個粒子佔噴流 pT 的比例

split_jets 做固定的 70 / 15 / 15 切分（兩類各一半），另外抽出 M0 用的小訓練集。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from colliderlab import kinematics as kin
from colliderlab.paths import read_tree

SEED = 2026  # 切分、訓練、重抽用的亂數種子（和解答 notebook 一樣）

# 粒子種類（ptype）：0 光子、1 電子、2 μ 子、3 帶電強子、4 中性強子
PARTICLE_TYPE_NAMES = ["photon", "electron", "muon", "charged hadron", "neutral hadron"]
LEPTON_CODES = [1, 2, 3, 4]  # code 1、2 是電子（-、+），3、4 是 μ 子（-、+）


@dataclass
class JetData:
    """所有粒子的運動學量（每個 array 一個粒子一個數）和每個噴流的總量（一個噴流一個數）。"""

    n_jets: int
    labels: np.ndarray       # (n_jets,) 1 = H→bb，0 = 輕夸克
    jet: np.ndarray          # 每個粒子屬於哪個噴流（已排序）
    code: np.ndarray         # 粒子種類代碼（0–7）
    start: np.ndarray        # 每個噴流的第一個粒子在粒子 array 裡的位置
    pt: np.ndarray           # 粒子的 pT [GeV]
    p: np.ndarray            # 粒子的動量大小 |p| [GeV]
    deta: np.ndarray         # η - 噴流的 η
    dphi: np.ndarray         # φ - 噴流的 φ，摺回 [-π, π)
    dr: np.ndarray           # ΔR
    z: np.ndarray            # 粒子的 pT 佔噴流 pT 的比例
    charge: np.ndarray       # -1、0、+1
    ptype: np.ndarray        # 粒子種類 0–4
    jpt: np.ndarray          # 噴流的 pT [GeV]
    jenergy: np.ndarray      # 噴流的能量（粒子 |p| 的總和）[GeV]
    jmass: np.ndarray        # 噴流的質量 [GeV]
    hbb_particles: dict      # H→bb 檔的原始粒子（float64），用來和老師的 notebook 的 get_jet_image 比對


@dataclass
class Split:
    """噴流編號的切分。val、test 的順序是固定的，所有模型用同一個 test。"""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_small: np.ndarray  # M0 用：每類 7,000 個訓練噴流（老師的 notebook 每類用 10k 個，其中 70% 訓練）


def load_jet_data() -> JetData:
    """讀兩個 ROOT 檔（H→bb、輕夸克），回傳 JetData。"""
    return build_jet_data(read_tree("fatjet_hbb"), read_tree("fatjet_q"))


def build_jet_data(hbb: dict, light: dict) -> JetData:
    """把兩個檔案的粒子合併，算出每個粒子和每個噴流的量。hbb、light 是 {欄位: array}。"""
    n_hbb = int(hbb["id"].max()) + 1
    n_q = int(light["id"].max()) + 1
    n_jets = n_hbb + n_q
    hbb = dict(hbb)  # 複製一份，才不會改到呼叫者的 dict
    light = dict(light)
    hbb["id"] = hbb["id"].astype(np.int64)
    light["id"] = light["id"].astype(np.int64) + n_hbb  # 輕夸克的噴流編號接在 H→bb 後面
    particles = {}
    for k in hbb:
        particles[k] = np.concatenate([hbb[k], light[k]])
    jet = particles["id"]
    assert np.all(np.diff(jet) >= 0)  # 粒子照噴流編號排好，後面 np.maximum.reduceat 等才對
    assert np.all(np.bincount(jet, minlength=n_jets) > 0)  # 每個噴流編號都至少有一個粒子，start 才不會指到別的噴流
    code = particles["code"].astype(np.int64)
    px = particles["px"].astype(np.float64)
    py = particles["py"].astype(np.float64)
    pz = particles["pz"].astype(np.float64)

    pt = kin.transverse_momentum(px, py)
    p = kin.momentum_magnitude(px, py, pz)
    phi = kin.azimuth(px, py)
    eta = kin.pseudorapidity(pz, p)
    # 噴流的動量 = 所有粒子動量加起來；np.bincount(jet, w) 是把同一個噴流的 w 加總
    jx = np.bincount(jet, px, n_jets)
    jy = np.bincount(jet, py, n_jets)
    jz = np.bincount(jet, pz, n_jets)
    je = np.bincount(jet, p, n_jets)
    jpt = kin.transverse_momentum(jx, jy)
    jeta = kin.pseudorapidity(jz, kin.momentum_magnitude(jx, jy, jz))
    jphi = kin.azimuth(jx, jy)
    jmass = np.sqrt(np.maximum(je**2 - jx**2 - jy**2 - jz**2, 0))
    deta = eta - jeta[jet]
    dphi = kin.wrap_angle(phi - jphi[jet])
    hbb_particles = {}
    for k in ("px", "py", "pz"):
        hbb_particles[k] = hbb[k].astype(np.float64)
    hbb_particles["id"] = hbb["id"]
    labels = np.concatenate([np.ones(n_hbb, np.int64), np.zeros(n_q, np.int64)])
    return JetData(
        n_jets=n_jets,
        labels=labels,
        jet=jet, code=code, start=np.searchsorted(jet, np.arange(n_jets)),
        pt=pt, p=p, deta=deta, dphi=dphi, dr=kin.delta_r(deta, dphi),
        z=pt / jpt[jet],  # 每個粒子佔噴流 pT 的比例
        charge=particle_charge(code), ptype=particle_type(code),
        jpt=jpt, jenergy=je, jmass=jmass,
        hbb_particles=hbb_particles,
    )


def particle_charge(code: np.ndarray) -> np.ndarray:
    """電荷：code 1、3、5 是 -1，code 2、4、6 是 +1，其他（光子、中性強子）是 0。"""
    return np.select([np.isin(code, [1, 3, 5]), np.isin(code, [2, 4, 6])], [-1.0, 1.0], 0.0)


def particle_type(code: np.ndarray) -> np.ndarray:
    """粒子種類：0 光子、1 電子、2 μ 子、3 帶電強子（code 5、6）、4 中性強子（code 7 和其他）。"""
    return np.select([code == 0, np.isin(code, [1, 2]), np.isin(code, [3, 4]), np.isin(code, [5, 6])],
                     [0, 1, 2, 3], 4)


def split_jets(labels: np.ndarray, seed: int = SEED, n_small: int = 7000) -> Split:
    """固定的 train / validation / test = 70 / 15 / 15 切分，兩類各一半。

    下面每一步用 rng 的順序都照解答 notebook（先 H→bb、後輕夸克各洗牌一次，再 train、val、test 各洗牌一次，
    最後抽小訓練集）；順序一換，切出來的噴流就和解答 notebook 不一樣。
    """
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    for cls in (1, 0):
        ids = rng.permutation(np.where(labels == cls)[0])
        n_tr = int(0.70 * len(ids))
        n_va = int(0.15 * len(ids))
        train_parts.append(ids[:n_tr])
        val_parts.append(ids[n_tr:n_tr + n_va])
        test_parts.append(ids[n_tr + n_va:])
    train = rng.permutation(np.concatenate(train_parts))  # 把兩類混在一起
    val = rng.permutation(np.concatenate(val_parts))
    test = rng.permutation(np.concatenate(test_parts))
    small_hbb = rng.choice(train[labels[train] == 1], n_small, replace=False)
    small_q = rng.choice(train[labels[train] == 0], n_small, replace=False)
    small = np.concatenate([small_hbb, small_q])
    return Split(train=train, val=val, test=test, train_small=small)
