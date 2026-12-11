"""Task 2 的三張圖。每個函數建立並回傳 matplotlib Figure，不存檔、不 show（存檔交給 style.save_figure）。

    plot_mass_comparison  M(ττ) 分佈比較（REC、固定縮放、E0、E4、E6）
    plot_rms_bars         每個方法的 rms 與 σ68，黑色短線是用完美回歸的 rms
    plot_loss_curves      訓練曲線（E4、E5、E6 的 train / validation loss）
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from colliderlab.ditau.data import M_H
from colliderlab.style import use_style

# 圖例用的短名字
SHORT_LABELS = {"REC (no correction)": "REC", "E0 Baseline (notebook)": "E0",
                "E4 deep network": "E4", "E6 3-direction correction": "E6"}
MASS_PLOT_ORDER = ["REC (no correction)", "Fixed scaling", "E0 Baseline (notebook)", "E4 deep network",
                   "E6 3-direction correction"]
CURVE_EXPERIMENTS = ["E4 deep network", "E5 log-ratio target", "E6 3-direction correction"]


def plot_mass_comparison(results: dict[str, dict], masses: dict[str, np.ndarray], fixed_scale: float):
    """重建的 M(ττ) 直方圖（test set，每格 2 GeV）；圖例寫「平均 / rms」。

    fixed_scale 是固定縮放的係數。兩顆 τ 各有一個，但兩個幾乎一樣，圖例只寫第一顆的。
    """
    use_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bins = np.linspace(0, 250, 126)
    labels = dict(SHORT_LABELS)
    labels["Fixed scaling"] = f"Fixed ×{fixed_scale:.2f}"
    shown = [name for name in MASS_PLOT_ORDER if name in masses]
    for i, name in enumerate(shown):
        r = results[name]
        if i % 2 == 0:  # 實線和虛線輪流，重疊的線比較分得出來
            line_style = "-"
        else:
            line_style = "--"
        ax.hist(masses[name], bins=bins, histtype="step", lw=1.8, color=f"C{i}", ls=line_style,
                label=f"{labels[name]}: {r['mean']:.0f} / {r['rms']:.1f}")
    ax.axvline(M_H, color="gray", ls=":", lw=1)
    ax.set_xlabel("Reconstructed M(ττ) [GeV]")
    ax.set_ylabel("Events / 2 GeV (test set)")
    ax.legend(fontsize=12, loc="upper left", title="mean / rms [GeV]", title_fontsize=12)
    return fig


def _rms_label_x(r: dict) -> float:
    """rms 數字的位置：預設貼在橫條右端；如果黑色短線（完美回歸的 rms）剛好在那裡，就放到短線右邊。

    0.4、0.5、3.0、0.7 [GeV] 是照現在的結果調出來的間距，結果變了可能要重調。
    """
    x = r["rms"] + 0.4
    ceiling = r.get("ceiling_rms")
    if ceiling is not None and x - 0.5 <= ceiling <= x + 3.0:
        x = ceiling + 0.7
    return x


def plot_rms_bars(results: dict[str, dict]):
    """每個方法兩條橫條：rms 和 σ68；有網路目標的實驗再畫一個黑色短線，標出完美回歸的 rms。"""
    use_style()
    names = list(results)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.18, [results[n]["rms"] for n in names], height=0.36, color="C0", label="rms")
    ax.barh(y - 0.18, [results[n]["s68"] for n in names], height=0.36, color="C1", label="σ68 (core width)")
    for yy, n in zip(y, names):
        ax.text(_rms_label_x(results[n]), yy + 0.18, f"{results[n]['rms']:.1f}", va="center", fontsize=12)
        ax.text(results[n]["s68"] + 0.4, yy - 0.18, f"{results[n]['s68']:.1f}", va="center", fontsize=12)
    ceil_y = [yy + 0.18 for yy, n in zip(y, names) if "ceiling_rms" in results[n]]
    ceil_x = [results[n]["ceiling_rms"] for n in names if "ceiling_rms" in results[n]]
    ax.plot(ceil_x, ceil_y, "k|", ms=11, mew=2.5, label="rms with the exact target")
    ax.set_xlim(0, 39)  # 右邊留空間給最長那條的數字；上限是照現在的結果定的，超過 39 GeV 的橫條和數字會被切掉
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=12)
    ax.set_xlabel("Width of the M(ττ) distribution [GeV] (test set)")
    ax.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    return fig


def plot_loss_curves(hists: dict[str, dict]):
    """E4、E5、E6（hists 裡有的）的 train / validation loss；點線是 validation 最低的 epoch。

    loss 的範圍不到一個 decade，用對數軸刻度會擠成一團，所以 y 軸用一般的線性刻度。"""
    use_style()
    names = [n for n in CURVE_EXPERIMENTS if n in hists]
    n_panels = max(len(names), 1)  # 只跑 E0–E3 時沒有曲線可畫，仍回傳一張空白的圖
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 4.2), squeeze=False)
    for ax, name in zip(axes[0], names):
        h = hists[name]
        ax.plot(np.arange(1, len(h["train"]) + 1), h["train"], label="train")
        ax.plot(np.arange(1, len(h["val"]) + 1), h["val"], label="validation")
        ax.axvline(h["best_epoch"], color="gray", ls=":", lw=1)
        ax.set_title(name, fontsize=13)
        ax.set_xlabel("Epoch")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[0][0].set_ylabel("MSE loss\n(standardised targets)")
    if names:
        axes[0][0].legend()
    fig.tight_layout()
    return fig
