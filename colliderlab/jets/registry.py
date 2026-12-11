"""所有模型的設定表：每個模型用什麼網路、什麼輸入、怎麼訓練。

模型是一步一步改出來的（有幾步一次改了不只一件事）：

    M0   老師的 notebook 裡的 CNN（14k 個訓練噴流、30 epochs、用最後一個 epoch）
    M1   同一個 CNN，用全部訓練資料（56k）+ early stopping，另外學習率遇到平台就減半（兩個都由 patience 開關）
    M2   較深的 CNN（4 層 conv + BatchNorm）+ 翻轉，batch 64 改成 128
    M3   M2 + 5 個 channel：帶電強子、光子、中性強子、輕子、帶電粒子數
    M4   M3 + 噴流整體特徵
    M5   最硬的 10 個粒子 → 全連接網路（作業提示的做法）
    M6   Particle Flow Network：把噴流當成一堆粒子
    M0L  「訓練更久」：M0 的設定，epoch 從 30 拉到 100（不放進結果總表）
    M1L  「訓練更久」：M1 的 epoch 上限從 40 提高到 150（不放進結果總表）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from colliderlab.jets.models import MLP, PFN, NotebookCNN, TagCNN
from colliderlab.jets.particles import N_PARTICLE_FEATURES, N_TOP_FEATURES
from colliderlab.jets.physics import N_GLOBAL


@dataclass(frozen=True)
class ModelSpec:
    """一個模型的完整設定。make_model() 回傳還沒訓練的網路。"""

    name: str                   # 完整名稱（結果表裡的名字）
    make_model: Callable
    kind: str                   # 輸入種類，見 inputs.make_inputs
    subset: str                 # "small" = M0 用的 14k 個訓練噴流，"train" = 全部 56k
    epochs: int                 # epoch 上限
    batch: int
    lr: float = 1e-3
    patience: int | None = None  # None = 固定學習率、不 early stop
    keep: str = "best"          # "best" = 留 validation loss 最低的，"last" = 留最後一個 epoch
    augment: bool = False       # 是否隨機翻轉影像

    @property
    def key(self) -> str:
        """短名稱，例如 "M3"；cache 檔名用它。"""
        return self.name.split(" ", 1)[0]


# make_model 要放「建網路的函數」而不是網路本身：每次訓練（或換 seed 重來）都要一個新的網路。
# 需要參數的網路用 lambda 包起來，例如 lambda: TagCNN(5) 呼叫時才建出 TagCNN(5)。
MAIN_SPECS = [
    ModelSpec("M0 Notebook CNN (14k jets, 30 ep)", NotebookCNN, "img1", "small", 30, 64, keep="last"),
    ModelSpec("M1 Notebook CNN + all data", NotebookCNN, "img1", "train", 40, 64, patience=5),
    ModelSpec("M2 Deeper CNN + flips", lambda: TagCNN(1), "img1", "train", 40, 128, patience=5, augment=True),
    ModelSpec("M3 Deeper CNN, 5 channels", lambda: TagCNN(5), "img5", "train", 40, 128, patience=5, augment=True),
    ModelSpec("M4 5-channel CNN + jet features", lambda: TagCNN(5, N_GLOBAL), "img5+g", "train", 40, 128,
              patience=5, augment=True),
    ModelSpec("M5 Top-10 particles, dense NN", lambda: MLP(N_TOP_FEATURES), "top10", "train", 60, 256, patience=6),
    ModelSpec("M6 Particle Flow Network", lambda: PFN(N_PARTICLE_FEATURES, N_GLOBAL), "pfn", "train", 60, 256,
              patience=6),
]

LONG_SPECS = [
    ModelSpec("M0L Notebook CNN (14k jets, 100 ep)", NotebookCNN, "img1", "small", 100, 64, keep="last"),
    ModelSpec("M1L Notebook CNN + all data (up to 150 ep)", NotebookCNN, "img1", "train", 150, 64,
              patience=5),
]


def find_spec(name: str) -> ModelSpec:
    """用短名稱（"M3"）或完整名稱找模型設定。"""
    for spec in MAIN_SPECS + LONG_SPECS:
        if name in (spec.key, spec.name):
            return spec
    raise KeyError(f"沒有這個模型：{name}（可用的：{', '.join(s.key for s in MAIN_SPECS + LONG_SPECS)}）")
