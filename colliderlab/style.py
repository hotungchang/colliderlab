"""所有圖共用的樣式，和存圖的函數。"""
from __future__ import annotations

from pathlib import Path

from colliderlab.paths import results_dir

# 色盲也分得出來的顏色（Okabe-Ito 配色；黃色太淡，不用）
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]


def use_style() -> None:
    """設定 matplotlib 的預設樣式。畫圖的函數開頭呼叫一次。"""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 15,
                         "axes.prop_cycle": plt.cycler(color=COLORS)})


def save_figure(fig, filename: str) -> Path:
    """把圖存到 results 資料夾，回傳路徑。"""
    path = results_dir() / filename
    fig.savefig(path, bbox_inches="tight")
    return path
