"""噴流影像：把噴流裡的粒子畫成 η-φ 平面上的 32×32 像素圖，像素的值是落在裡面的粒子的 pT 比例。

老師的 notebook 裡的 `get_jet_image` 每做一個噴流都要把整個檔案（約 180 萬個粒子）掃一遍，很慢。
這裡先一次算出每個粒子在哪個像素，再用 `np.bincount` 一次填好所有噴流的影像（80,000 個噴流幾秒就好）。

函數 → 公式或步驟：

    pixel                 座標 v -> 像素編號 i，邊界 -0.4、-0.4 + 0.025、…、+0.4（和 np.histogram2d 的規則一樣）
    PixelMap              每個粒子的像素 (ix, iy)，以及它有沒有落在 ±0.4 的方框裡
    build_images          像素 (i, j) 的值 = 落在這格的粒子的權重加總，權重是 z = pT / jet pT（pT 比例）或 1（粒子個數）
    standard_channels     1 個 channel（全部粒子）和 5 個 channel（帶電強子、光子、中性強子、輕子、帶電粒子個數）
    box_fraction          方框裡的 pT 佔噴流所有粒子 pT 的比例（用來說明為什麼不放大影像範圍）
    get_jet_image_original  老師的 notebook 的算法，用來檢查上面的快速版
    mean_image            一群噴流的平均影像
"""
from __future__ import annotations

import numpy as np

from colliderlab.jets.data import JetData
from colliderlab.jets.physics import is_lepton

N_PIXELS = 32     # 影像是 32×32 像素
HALF_RANGE = 0.4  # 範圍是 Δη、Δφ 從 -0.4 到 +0.4
EDGES = np.linspace(-HALF_RANGE, HALF_RANGE, N_PIXELS + 1)
CHANNEL_NAMES_5 = ["charged hadrons", "photons", "neutral hadrons", "leptons", "charged multiplicity"]


def pixel(v: np.ndarray) -> np.ndarray:
    """座標 v（Δη 或 Δφ）所在的像素編號；範圍外會得到 -1 或 N_PIXELS。"""
    i = np.searchsorted(EDGES, v, side="right") - 1  # 和 np.histogram2d 分格的方式一樣
    i[v == HALF_RANGE] = N_PIXELS - 1  # 最右邊的邊界算在最後一格
    return i


class PixelMap:
    """每個粒子落在哪個像素。`inside` 為 True 的粒子才畫得進影像（落在 ±0.4 的方框裡）。"""

    def __init__(self, data: JetData):
        self.ix = pixel(data.deta)
        self.iy = pixel(data.dphi)
        self.inside = (self.ix >= 0) & (self.ix < N_PIXELS) & (self.iy >= 0) & (self.iy < N_PIXELS)


def build_images(data: JetData, pixels: PixelMap, channels: list) -> np.ndarray:
    """channels 是 [(哪些粒子, 權重), ...]；回傳形狀 (n_jets, C, 32, 32) 的 float32 影像。"""
    out = np.zeros((data.n_jets, len(channels), N_PIXELS, N_PIXELS), np.float32)
    for c, (mask, weight) in enumerate(channels):
        sel = pixels.inside & mask
        # (噴流, ix, iy) 攤平成一個編號，用一次 bincount 就把所有噴流的所有像素加好。
        # 編號 = (jet × 32 + ix) × 32 + iy，例如噴流 2 的像素 (5, 7) 是 (2 × 32 + 5) × 32 + 7 = 2215；
        # 每個噴流佔 32 × 32 = 1024 個連續的編號，最後 reshape 就回到 (噴流, 32, 32)。
        flat =(data.jet[sel] * N_PIXELS + pixels.ix[sel]) * N_PIXELS + pixels.iy[sel]
        summed = np.bincount(flat, weight[sel], data.n_jets * N_PIXELS * N_PIXELS)
        out[:, c] = summed.reshape(data.n_jets, N_PIXELS, N_PIXELS)
    return out


def standard_channels(data: JetData) -> tuple[list, list]:
    """回傳 (1 channel 的定義, 5 channel 的定義)；每個 channel 是 (粒子遮罩, 權重)。"""
    all_particles = [(np.ones_like(data.z, bool), data.z)]
    ones = np.ones_like(data.z)
    five = [(data.ptype == 3, data.z), (data.ptype == 0, data.z), (data.ptype == 4, data.z),
            (is_lepton(data.code), data.z), (data.charge != 0, ones)]
    return all_particles, five


def box_fraction(data: JetData, labels: np.ndarray, train_ids: np.ndarray) -> dict:
    """train 噴流裡，±0.4 的方框平均包含多少比例的 pT，分 H→bb（hbb）和輕夸克（q）。"""
    # 這裡用嚴格的 <，pixel() 卻把剛好在 ±0.4 上的粒子也算進影像；兩個方框的邊界差這一點，對比例的影響可以忽略
    in_box = (np.abs(data.deta) < HALF_RANGE) & (np.abs(data.dphi) < HALF_RANGE)
    pt_in_box = np.bincount(data.jet, data.pt * in_box, data.n_jets)
    pt_total = np.bincount(data.jet, data.pt, data.n_jets)
    frac = pt_in_box / pt_total
    train_labels = labels[train_ids]
    hbb = float(frac[train_ids][train_labels == 1].mean())
    q = float(frac[train_ids][train_labels == 0].mean())
    return {"hbb": hbb, "q": q}


def get_jet_image_original(col: dict, jet_id: int) -> np.ndarray:
    """老師的 notebook 裡的 get_jet_image：直接用 np.histogram2d 做一個噴流的影像（慢，只用來檢查）。

    col 是 {px, py, pz, id} 的 float64 array（H→bb 檔）。權重是 pT / jet pT。
    """
    idx = (col["id"] == jet_id)
    px_, py_, pz_ = col["px"][idx], col["py"][idx], col["pz"][idx]
    pt_ = (px_**2 + py_**2)**0.5
    phi_ = np.arctan2(py_, px_)
    eta_ = np.arctanh(pz_ / (px_**2 + py_**2 + pz_**2)**0.5)
    jpx, jpy, jpz = px_.sum(), py_.sum(), pz_.sum()
    jpt_ = (jpx**2 + jpy**2)**0.5
    jphi_, jeta_ = np.arctan2(jpy, jpx), np.arctanh(jpz / (jpx**2 + jpy**2 + jpz**2)**0.5)
    dphi_ = ((phi_ - jphi_ + np.pi) % (np.pi * 2.)) - np.pi
    return np.histogram2d(eta_ - jeta_, dphi_, bins=N_PIXELS, range=[[-HALF_RANGE, HALF_RANGE]] * 2,
                          weights=pt_ / jpt_)[0]


def image_check_max_diff(data: JetData, images_1ch: np.ndarray, n_check: int = 200) -> float:
    """快速版影像和老師的 notebook 版影像在前 n_check 個噴流上的最大差（float32 的捨入誤差，約 1e-8）。"""
    diffs = []
    for j in range(n_check):
        original = get_jet_image_original(data.hbb_particles, j)
        diffs.append(np.abs(original - images_1ch[j, 0]).max())
    return max(diffs)


def mean_image(images: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """噴流 ids 的平均影像，形狀 (32, 32)。images 是某一個 channel 的 (n_jets, 32, 32)。"""
    return images[ids].mean(0)
