"""讀 H → ττ 資料，並切成 train / validation / test。

資料檔每列是一個事件：兩顆 τ 的 GEN 動量（模擬時的真值）和 REC 動量（偵測器重建的結果）。
回歸要做的事：從 REC 預測 GEN，讓重建出來的 M(ττ) 越接近 125 GeV 越好。

切分的重點：有些事件的 GEN 動量完全一樣（同一個事件配到不同的重建候選者）。
逐列隨機切的話，同一個事件可能一份在 train、一份在 test，等於偷看答案，
所以先把 GEN 一樣的事件分成一組（group），整組一起分。

函數 -> 步驟：

    load_columns   讀 TTree，全部轉成 float64
    split_events   依 GEN 動量分組 → 隨機排組別 → 累積比例切 70/15/15 → 組內再洗牌
    split_momenta  取出某一份（train / val / test）的兩顆 τ 的 REC / GEN 動量
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from colliderlab import kinematics as kin
from colliderlab.paths import read_tree

SEED = 2026  # 切分和訓練用的 random seed
M_TAU = 1.77693  # τ 的質量 [GeV]（PDG 值）
M_H = 125.0  # 這個樣本的 Higgs 質量 [GeV]：每個事件的 M(ττ) 真值都是它
PART_NAMES = ("train", "val", "test")


@dataclass
class DitauData:
    """整份資料和切分結果。

    columns：{欄位名稱: float64 array}；index：{"train"/"val"/"test": 事件編號 array}；
    group：每個事件所屬的 GEN 組別；group_size：每組有幾個事件。
    """

    columns: dict[str, np.ndarray]
    index: dict[str, np.ndarray]
    group: np.ndarray
    group_size: np.ndarray

    @property
    def n_events(self) -> int:
        return len(self.columns["rec_px1"])


@dataclass
class Momenta:
    """某一份事件裡兩顆 τ 的 REC 動量 r、REC 質量 rm、GEN 動量 g（動量形狀 (N, 3)，單位 GeV）。"""

    r1: np.ndarray
    rm1: np.ndarray
    r2: np.ndarray
    rm2: np.ndarray
    g1: np.ndarray
    g2: np.ndarray


def load_columns() -> dict[str, np.ndarray]:
    """讀 ditau 的 TTree，每個欄位轉成 float64（float32 會讓後面的算術有不同的捨入）。"""
    return {key: value.astype(np.float64) for key, value in read_tree("ditau").items()}


def vecs(columns: dict[str, np.ndarray], prefix: str, i: int, sel=None) -> tuple[np.ndarray, np.ndarray]:
    """第 i 顆 τ 的動量 (N, 3) 和質量。prefix 是 "rec" 或 "gen"；sel 是要取的事件編號（預設全部）。"""
    if sel is None:
        sel = slice(None)  # 全部的事件
    px = columns[f"{prefix}_px{i}"][sel]
    py = columns[f"{prefix}_py{i}"][sel]
    pz = columns[f"{prefix}_pz{i}"][sel]
    mass = columns[f"{prefix}_m{i}"][sel]
    return kin.stack_momentum(px, py, pz), mass


def split_events(columns: dict[str, np.ndarray], seed: int = SEED) -> DitauData:
    """把事件依 GEN 動量分組，整組分進 train / validation / test = 70 / 15 / 15。

    步驟（亂數的使用順序不能變，不然切法就不同）：
      1. 六個 GEN 動量分量完全一樣的事件屬於同一組。
      2. 用 rng.permutation 把組別隨機排序，依序累積事件數，累積比例 ≤ 0.70 進 train、≤ 0.85 進 val，其餘進 test。
      3. 每一份內部再用同一個 rng 洗牌一次（順序：train、val、test）。
    """
    n = len(columns["rec_px1"])
    gen_names = ["gen_px1", "gen_py1", "gen_pz1", "gen_px2", "gen_py2", "gen_pz2"]
    gen_key = np.stack([columns[name] for name in gen_names], axis=1)  # 每個事件一列，6 個數
    # np.unique 找出不同的列（axis=0）：
    #   group[i]      第 i 個事件屬於第幾組（return_inverse）
    #   group_size[g] 第 g 組有幾個事件（return_counts）
    # 例：5 個事件的 GEN 是 A、B、A、C、B → group = [0, 1, 0, 2, 1]，group_size = [2, 2, 1]
    _, group, group_size = np.unique(gen_key, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    n_groups = len(group_size)

    rng = np.random.default_rng(seed)
    g_order = rng.permutation(n_groups)  # 組別的隨機順序
    cum = np.cumsum(group_size[g_order]) / n  # 到每一組（含）為止的事件比例
    # part_in_order 是照 g_order 的「位置」排的：第 k 個位置的組分到哪一份
    part_in_order = np.full(n_groups, 2)  # 0 train、1 val、2 test；先全部當 test
    part_in_order[cum <= 0.85] = 1
    part_in_order[cum <= 0.70] = 0
    # 換回「組 → 份」。例：g_order = [2, 0, 1] 表示位置 0 放的是組 2、位置 1 是組 0、位置 2 是組 1；
    # part_in_order = [0, 0, 2] 時，這行得到 part_of_group[2] = 0、[0] = 0、[1] = 2，也就是 [0, 2, 0]
    part_of_group = np.empty(n_groups, int)
    part_of_group[g_order] = part_in_order
    event_part = part_of_group[group]  # 每個事件跟著它的組分到同一份

    index = {}
    for j, name in enumerate(PART_NAMES):
        events = np.where(event_part == j)[0]
        index[name] = rng.permutation(events)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(group[index[a]]) & set(group[index[b]]), "有一組 GEN 一樣的事件被分到兩份裡"
    return DitauData(columns, index, group, group_size)


def split_momenta(data: DitauData, part: str) -> Momenta:
    """取出 part（"train" / "val" / "test"）的兩顆 τ 的 REC / GEN 動量。"""
    sel = data.index[part]
    r1, rm1 = vecs(data.columns, "rec", 1, sel)
    r2, rm2 = vecs(data.columns, "rec", 2, sel)
    g1, _ = vecs(data.columns, "gen", 1, sel)
    g2, _ = vecs(data.columns, "gen", 2, sel)
    return Momenta(r1, rm1, r2, rm2, g1, g2)
