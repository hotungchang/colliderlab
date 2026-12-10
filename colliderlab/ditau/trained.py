"""訓練好的實驗：把 REC τ 動量變成修正後的動量和 M(ττ)，並能存檔、讀檔（不用重新訓練）。

流程（和訓練時完全一樣）：

    REC 動量 → features → 標準化 (x - xm)/xs → 網路 → 還原 pred*ys + ym → decode → 修正後的 τ 動量 → M(ττ)

標準化常數 xm、xs、ym、ys 是 train 的平均和標準差，所以存檔時要和網路權重存在一起。
存檔位置：results/task2_cache/<實驗代號>.pt（實驗代號是 "E0" ... "E6"）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from colliderlab.ditau.features import decode, features
from colliderlab.ditau.metrics import tau_pair_mass
from colliderlab.ditau.model import MLP, predict
from colliderlab.paths import results_dir


@dataclass(frozen=True)
class ExperimentConfig:
    """一個實驗的設定：輸入 feat、目標 targ、是否標準化 std，以及網路和訓練的超參數。"""

    feat: str
    targ: str
    std: bool
    hidden: tuple[int, ...]
    act: str
    epochs: int
    batch: int
    lr: float
    dropout: float = 0.0
    wd: float = 0.0
    cosine: bool = False
    patience: int | None = None
    keep: str = "best"


@dataclass
class TrainedModel:
    """訓練好的網路加上標準化常數。xm、xs 標準化輸入；ym、ys 標準化目標（不標準化時是 0 和 1）。"""

    config: ExperimentConfig
    model: MLP
    xm: np.ndarray | float
    xs: np.ndarray | float
    ym: np.ndarray | float
    ys: np.ndarray | float

    def correct(self, r1: np.ndarray, m1: np.ndarray, r2: np.ndarray, m2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """REC 的兩顆 τ 動量 (N, 3) 和質量 → 修正後的兩顆 τ 動量。"""
        x = features(r1, m1, r2, m2, self.config.feat)
        pred = predict(self.model, (x - self.xm) / self.xs) * self.ys + self.ym
        return decode(pred, r1, r2, self.config.targ)

    def mass(self, r1: np.ndarray, m1: np.ndarray, r2: np.ndarray, m2: np.ndarray) -> np.ndarray:
        """修正後的 M(ττ) [GeV]。"""
        return tau_pair_mass(*self.correct(r1, m1, r2, m2))


def short_name(name: str) -> str:
    """"E3 physics features" → "E3"。"""
    return name.split(" ", 1)[0]


def cache_path(name: str) -> Path:
    """實驗 name 的存檔路徑：results/task2_cache/<代號>.pt。"""
    return results_dir() / "task2_cache" / f"{short_name(name)}.pt"


def save_trained(name: str, trained: TrainedModel) -> Path:
    """存權重、設定和標準化常數。常數轉成 Python list，讓 torch.load(weights_only=True) 讀得回來。"""
    path = cache_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = asdict(trained.config)
    config["hidden"] = list(config["hidden"])
    scales = {"xm": np.asarray(trained.xm).tolist(), "xs": np.asarray(trained.xs).tolist(),
              "ym": np.asarray(trained.ym).tolist(), "ys": np.asarray(trained.ys).tolist()}
    n_in = trained.model.net[0].in_features
    n_out = trained.model.net[-1].out_features
    torch.save(dict(config=config, scales=scales, n_in=n_in, n_out=n_out,
                    state_dict=trained.model.state_dict()), path)
    return path


def load_trained(experiment: str) -> TrainedModel:
    """讀回 save_trained 存的實驗。experiment 可以寫 "E3"，也可以寫完整名稱 "E3 physics features"。"""
    path = cache_path(experiment)
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，請先執行 python -m colliderlab ditau 訓練並存檔")
    blob = torch.load(path, weights_only=True)
    config = dict(blob["config"])
    config["hidden"] = tuple(config["hidden"])
    config = ExperimentConfig(**config)
    model = MLP(blob["n_in"], list(config.hidden), blob["n_out"], config.act, config.dropout)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    s = blob["scales"]
    return TrainedModel(config, model, np.asarray(s["xm"]), np.asarray(s["xs"]),
                        np.asarray(s["ym"]), np.asarray(s["ys"]))
