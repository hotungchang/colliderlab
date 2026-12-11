"""給互動 app 用的功能：看單一噴流、載入訓練好的模型、替任意噴流打分數、算 working point。

老師的 notebook 和解答 notebook 都沒有這些，是為了 app 加的；只讀資料和存好的模型，不會重新訓練。

    jet_image        單一噴流的影像（同 images.build_images 的規則，但只做一個噴流，很快）
    jet_particles    單一噴流的粒子表：種類、pT 比例 z、Δη、Δφ、電荷（照 pT 由大到小）
    load_model       從 cache 載入訓練好的模型（權重在 results/task3_cache/M*.pt）
    score_jets       模型對任意噴流的分數 p(H→bb)；給 test 集的編號時，等於 cache 裡的 M*_scores.npy
    working_point    選定 threshold 後的 signal efficiency、background efficiency、background rejection

working point（分數 > threshold 就判成 H→bb）：
ε_s = 被判成 H→bb 的 signal 數 / signal 總數，ε_q = 被判成 H→bb 的 background 數 / background 總數，
background rejection = 1 / ε_q（ε_q = 0 時是無限大）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from colliderlab.jets import images
from colliderlab.jets.data import PARTICLE_TYPE_NAMES, JetData
from colliderlab.jets.inputs import ModelInputs
from colliderlab.jets.registry import find_spec
from colliderlab.jets.train import predict
from colliderlab.paths import results_dir

IMAGE_CHANNELS = ["all"] + images.CHANNEL_NAMES_5


def particle_range(data: JetData, jet_id: int) -> np.ndarray:
    """噴流 jet_id 的粒子在粒子 array 裡的位置。jet_id 要在 0 到 n_jets-1 之間，否則丟 IndexError。"""
    if not 0 <= jet_id < data.n_jets:
        raise IndexError(f"jet_id 要在 0 到 {data.n_jets - 1} 之間，收到 {jet_id}")
    if jet_id + 1 < data.n_jets:
        end = data.start[jet_id + 1]  # 下一個噴流的第一個粒子
    else:
        end = len(data.jet)           # 最後一個噴流：到 array 的結尾
    return np.arange(data.start[jet_id], end)


def jet_image(data: JetData, jet_id: int, channel: str = "all") -> np.ndarray:
    """單一噴流的 32×32 影像（float32）。channel 是 "all"（pT 比例）或 CHANNEL_NAMES_5 的其中一個。

    和 images.build_images 同一個規則：像素的值 = 落在這格的粒子的權重（z 或 1）總和。
    """
    idx = particle_range(data, jet_id)
    ptype = data.ptype[idx]
    weight = data.z[idx]  # 像素的值是 pT 比例的總和
    if channel == "all":
        mask = np.ones(len(idx), bool)
    elif channel == "charged hadrons":
        mask = ptype == 3
    elif channel == "photons":
        mask = ptype == 0
    elif channel == "neutral hadrons":
        mask = ptype == 4
    elif channel == "leptons":
        mask = np.isin(ptype, [1, 2])
    elif channel == "charged multiplicity":
        mask = data.charge[idx] != 0
        weight = np.ones(len(idx))  # 這個 channel 數粒子個數
    else:
        raise KeyError(f"沒有這個 channel：{channel}（可用的：{', '.join(IMAGE_CHANNELS)}）")
    n = images.N_PIXELS
    ix = images.pixel(data.deta[idx])
    iy = images.pixel(data.dphi[idx])
    sel = mask & (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)  # 只留落在影像範圍裡的粒子
    flat = ix[sel] * n + iy[sel]  # 像素 (ix, iy) 攤平成一個編號
    image = np.bincount(flat, weight[sel], n * n).reshape(n, n)
    return image.astype(np.float32)


def jet_particles(data: JetData, jet_id: int) -> list[dict]:
    """噴流 jet_id 的每個粒子（pT 由大到小）：type、z（pT 比例）、deta、dphi、charge。"""
    idx = particle_range(data, jet_id)
    idx = idx[np.argsort(-data.pt[idx], kind="stable")]  # pT 由大到小
    rows = []
    for i in idx:
        rows.append({"type": PARTICLE_TYPE_NAMES[data.ptype[i]], "z": float(data.z[i]), "deta": float(data.deta[i]),
                     "dphi": float(data.dphi[i]), "charge": int(data.charge[i])})
    return rows


def load_model(name: str, cache_dir: Path | None = None) -> torch.nn.Module:
    """從 cache 載入訓練好的模型（eval 模式）。name 是 "M3" 這種短名稱或完整名稱。"""
    spec = find_spec(name)
    if cache_dir is None:
        cache_dir = results_dir() / "task3_cache"
    model = spec.make_model()
    model.load_state_dict(torch.load(cache_dir / f"{spec.key}.pt", weights_only=True))
    return model.eval()


def score_jets(name: str, jet_ids: np.ndarray, inputs: ModelInputs, cache_dir: Path | None = None) -> np.ndarray:
    """模型 name 對噴流 jet_ids 的分數 p(H→bb)。inputs 是 pipeline.prepare().inputs（所有 80,000 個噴流的輸入）。"""
    spec = find_spec(name)
    return predict(load_model(name, cache_dir), spec.kind, np.asarray(jet_ids), inputs)


def working_point(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """分數 > threshold 判成 H→bb 時的 signal efficiency、background efficiency 和 background rejection。"""
    selected = scores > threshold
    eff_signal = float(selected[labels == 1].mean())
    eff_background = float(selected[labels == 0].mean())
    rejection = float("inf") if eff_background == 0 else 1.0 / eff_background
    return dict(signal_efficiency=eff_signal, background_efficiency=eff_background, background_rejection=rejection)
