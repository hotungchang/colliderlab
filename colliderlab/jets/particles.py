"""粒子列表表示法：不畫影像，直接把噴流當成一串粒子（給 M5 的全連接網路和 M6 的 Particle Flow Network 用）。

每個噴流的粒子照 pT 從大排到小，最多留 N_MAX = 96 個（99% 以上的噴流粒子數比這少），
不夠的補 0，另外記一個 mask（真的粒子是 1，補的是 0）。

每個粒子 13 個特徵：log pT、log E、log(pT / 噴流 pT)、log(E / 噴流 E)、Δη、Δφ、ΔR、電荷、粒子種類 one-hot（5 種）。
前 7 個（連續的量）用 train 粒子的平均和標準差標準化。

函數 → 步驟：

    sort_particles     噴流內照 pT 由大到小排，rank = 排第幾
    particle_arrays    PART (n_jets, 96, 13) 和 MASK (n_jets, 96)；M6 的輸入
    top_particles      最硬的 10 個粒子（pT 比例、Δη、Δφ、電荷、種類 one-hot，共 9 個數）攤平成 90 個數；M5 的輸入
"""
from __future__ import annotations

import numpy as np

from colliderlab.jets.data import JetData

N_MAX = 96   # 每個噴流最多留幾個粒子
N_TOP = 10   # M5 只看最硬的幾個粒子
N_STANDARDIZED = 7  # 前 7 個特徵是連續的量，要標準化
N_PARTICLE_FEATURES = 13  # 每個粒子的特徵個數
N_TOP_FEATURES = N_TOP * 9  # M5 的輸入個數：10 個粒子 × (z、Δη、Δφ、電荷、5 種 one-hot)


def sort_particles(data: JetData) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (order, rank)：order 是先照噴流、再照 pT 由大到小排好的粒子編號，rank 是該粒子在噴流裡排第幾（從 0 起）。"""
    # np.lexsort 以最後一個 key 為主：先比 data.jet，同一個噴流裡再比 -pT（負號讓 pT 大的排前面）。
    order = np.lexsort((-data.pt, data.jet))
    # 排好之後，同一個噴流的粒子是連在一起的，從 data.start[噴流] 這個位置開始。
    # 所以「在排好的 array 裡的位置 − 這個噴流的起點」就是它在噴流裡排第幾。
    # 例：三個粒子都在噴流 0，start[0] = 0，pT 是 [5, 20, 10] → order = [1, 2, 0]，
    #     位置 0、1、2 減掉起點 0 → rank = [0, 1, 2]（粒子 1 最硬，排第 0）。
    rank = np.arange(len(order)) - data.start[data.jet[order]]
    return order, rank


def particle_arrays(data: JetData, train_ids: np.ndarray, order: np.ndarray, rank: np.ndarray):
    """回傳 (PART, MASK, mu, sd)：粒子特徵 (n_jets, N_MAX, 13)、mask (n_jets, N_MAX)、標準化用的平均和標準差。"""
    keep = rank < N_MAX  # 每個噴流只留最硬的 N_MAX 個
    o = order[keep]    # 留下來的粒子編號（照噴流、pT 排好）
    rk = rank[keep]    # 這些粒子在噴流裡排第幾，也就是它在 PART 裡的列
    # pf：每個粒子一列的特徵（particle features），先放 7 個連續量和電荷，下面再接 one-hot
    pf = np.stack([np.log(data.pt), np.log(data.p), np.log(data.z), np.log(data.p / data.jenergy[data.jet]),
                   data.deta, data.dphi, data.dr, data.charge], axis=1)
    one_hot = np.eye(5)[data.ptype]  # 粒子種類 one-hot：第 ptype 個是 1，其他是 0
    pf = np.hstack([pf, one_hot]).astype(np.float32)
    in_train = np.zeros(data.n_jets, bool)
    in_train[train_ids] = True
    train_particles = in_train[data.jet]  # 標準化只用 train 的粒子
    mu = pf[train_particles, :N_STANDARDIZED].mean(0)
    sd = pf[train_particles, :N_STANDARDIZED].std(0)
    pf[:, :N_STANDARDIZED] = (pf[:, :N_STANDARDIZED] - mu) / sd
    part = np.zeros((data.n_jets, N_MAX, pf.shape[1]), np.float32)
    mask = np.zeros((data.n_jets, N_MAX), np.float32)
    # 一次填好所有噴流：粒子 o[k] 放進 part 的第 data.jet[o[k]] 個噴流、第 rk[k] 列
    part[data.jet[o], rk] = pf[o]
    mask[data.jet[o], rk] = 1.0
    return part, mask, mu, sd


def top_particles(data: JetData, order: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """每個噴流最硬的 N_TOP 個粒子攤平，形狀 (n_jets, N_TOP × 9)；粒子不夠的補 0。"""
    top = np.zeros((data.n_jets, N_TOP, 9), np.float32)
    o10 = order[rank < N_TOP]  # 每個噴流最硬的 10 個粒子的編號（和 particle_arrays 的 o 同一個做法）
    r10 = rank[rank < N_TOP]   # 它們排第幾（0–9）
    feats = np.hstack([np.stack([data.z, data.deta, data.dphi, data.charge], 1), np.eye(5)[data.ptype]])
    top[data.jet[o10], r10] = feats[o10]
    return top.reshape(data.n_jets, -1)

