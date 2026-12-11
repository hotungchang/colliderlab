"""所有的圖。每個函數建立並回傳一個 matplotlib Figure（不呼叫 plt.show()，存檔由呼叫的人用 style.save_figure）。

    plot_global_features  噴流質量、粒子數、輕子個數的分佈（H→bb 和輕夸克）
    plot_average_images   H→bb 和輕夸克的平均噴流影像，每個 channel 一欄
    plot_longer_training  「訓練更久」：M0L 的 loss 曲線，以及 M0L、M1L 的 validation AUC
    plot_roc              ROC 曲線（左：訊號效率對背景效率；右：訊號效率對背景排斥 1/ε_q，log 軸）
    plot_loss_curves      每個神經網路的 train / validation loss
    plot_jet              單一噴流的影像（給互動 app 用）
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from colliderlab.jets import evaluate as ev
from colliderlab.jets import images
from colliderlab.jets.physics import COL_JET_MASS, COL_N_ELECTRONS, COL_N_MUONS, COL_N_PARTICLES
from colliderlab.style import use_style

CLASSES = [(1, "H→bb", "C1"), (0, "light quark", "C0")]  # (標籤, 圖例文字, 顏色)
# ROC 圖要畫的模型（完整名稱）和圖例上的短名稱
ROC_NAMES = {
    "Jet mass only": "jet mass only",
    "M0 Notebook CNN (14k jets, 30 ep)": "M0 notebook CNN",
    "M2 Deeper CNN + flips": "M2 deeper CNN",
    "M4 5-channel CNN + jet features": "M4 5-channel CNN + jet features",
    "M5 Top-10 particles, dense NN": "M5 10 particles, dense NN",
    "M6 Particle Flow Network": "M6 Particle Flow Network",
}


def plot_global_features(features: np.ndarray, labels: np.ndarray, train_ids: np.ndarray):
    """噴流質量、粒子數、電子加 μ 子的個數（3 個以上放在最後一格）的分佈；只用 train 的噴流。"""
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    leptons = np.minimum(features[:, COL_N_ELECTRONS] + features[:, COL_N_MUONS], 3)
    panels = [(features[:, COL_JET_MASS], np.linspace(0, 300, 61), "Jet mass [GeV]"),
              (features[:, COL_N_PARTICLES], np.arange(0, 121, 3), "Number of particles"),
              (leptons, np.arange(-0.5, 4.5), "Electrons + muons")]
    for ax, (values, bins, xlabel) in zip(axes, panels):
        for cls, name, color in CLASSES:
            ax.hist(values[train_ids][labels[train_ids] == cls], bins=bins, histtype="step", lw=1.8, density=True,
                    label=name, color=color)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Normalized")
    axes[2].set_xticks([0, 1, 2, 3], ["0", "1", "2", "3+"])
    axes[2].legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_average_images(img1: np.ndarray, img5: np.ndarray, labels: np.ndarray, train_ids: np.ndarray):
    """平均噴流影像（train 的噴流）。H→bb 比較散（兩個 b 夸克，每個事件的位置都不一樣，平均起來就變寬），
    輕夸克集中在中間；輕子那一欄 H→bb 比較亮。"""
    use_style()
    titles = ["all particles (pT)", "charged hadrons", "photons", "neutral hadrons", "leptons"]
    stacks = [img1[:, 0], img5[:, 0], img5[:, 1], img5[:, 2], img5[:, 3]]
    norm = LogNorm(vmin=1e-5, vmax=0.3)  # 每張圖用同一個色階，才能互相比
    half = images.HALF_RANGE
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.3), layout="constrained")
    for col, (title, stack) in enumerate(zip(titles, stacks)):
        for row, (cls, name, _) in enumerate(CLASSES):  # 上排 H→bb、下排輕夸克
            ax = axes[row, col]
            ids = train_ids[labels[train_ids] == cls]
            mean = images.mean_image(stack, ids) + 1e-7  # 加一點點，log 色階才不會遇到 0
            im = ax.imshow(mean, origin="lower", cmap="YlGnBu", norm=norm, extent=(-half, half, -half, half))
            if row == 0:
                ax.set_title(title, fontsize=14)
            if col == 0:
                ax.set_ylabel(f"{name}\nΔη")
                ax.set_yticks([-half, 0, half])
            else:
                ax.set_yticks([])
            if row == 1:
                ax.set_xlabel("Δφ")
            if row == 1 and col == 0:  # 只在左下角標刻度，不然會擠在一起
                ax.set_xticks([-half, 0, half])
            else:
                ax.set_xticks([])
    fig.colorbar(im, ax=axes, shrink=0.85, label="mean pT fraction per pixel")
    return fig


def plot_longer_training(h0: dict, h1: dict):
    """h0、h1 是 M0L、M1L 的訓練曲線。左：M0L 的 loss（validation loss 最低的 epoch，h0["best_epoch"]，
    之後 validation loss 上升 = overfitting）；右：M0L、M1L 的 validation AUC。

    兩條灰色點線的 30、40 是 registry 裡 M0、M1 的 epoch 上限（MAIN_SPECS[0].epochs、MAIN_SPECS[1].epochs），
    右圖的 y 範圍也是照現在的結果定的；改了 registry 的設定，這幾個數字要跟著改。"""
    use_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ep0 = np.arange(1, len(h0["val"]) + 1)
    ep1 = np.arange(1, len(h1["val"]) + 1)
    a1.plot(ep0, h0["train"], label="training loss")
    a1.plot(ep0, h0["val"], label="validation loss")
    a1.axvline(30, color="gray", ls=":", lw=1.2, label="epoch 30: the original notebook stops")
    a1.axvline(h0["best_epoch"], color="C3", ls="--", lw=1.2,
               label=f"epoch {h0['best_epoch']}: lowest validation loss")
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Cross-entropy loss")
    a1.set_title("Original CNN, 14k training jets, fixed learning rate", fontsize=13)
    a1.set_ylim(top=0.95)
    a1.legend(fontsize=12, loc="upper center")
    a2.plot(ep0, h0["val_auc"], label="14k jets, no early stopping (M0L)")
    a2.plot(ep1, h1["val_auc"], label="56k jets, early stopping (M1L)")
    a2.axvline(40, color="gray", ls=":", lw=1.2, label="epoch 40: where M1 was cut off")
    a2.set_ylim(0.805, 0.906)
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Validation AUC")
    a2.set_title("Original CNN: validation AUC against training time", fontsize=13)
    a2.legend(fontsize=12, loc="lower center")
    fig.tight_layout()
    return fig


def plot_roc(y_test: np.ndarray, scores: dict, results: dict):
    """左邊是老師的 notebook 的畫法（x 是輕夸克效率，y 是 H→bb 效率）。右邊是同樣的曲線，
    縱軸換成 1/ε_q（log），好的模型之間比較看得出差別。scores、results 是 {完整名稱: ...}。"""
    use_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    line_styles = ["-", "--", "-.", ":"]
    names = [name for name in ROC_NAMES if name in scores]  # 這次有跑到的模型
    top = 1.0  # 右圖 y 軸的上限
    for i, name in enumerate(names):
        fpr, tpr = ev.roc_points(y_test, scores[name])
        label = f"{ROC_NAMES[name]} ({results[name]['auc']:.3f})"
        color = f"C{i}"
        ls = line_styles[i % 4]
        a1.plot(fpr, tpr, label=label, color=color, ls=ls, lw=1.8)
        ok = fpr > 0  # 1/fpr 在 fpr = 0 時沒有意義
        a2.plot(tpr[ok], 1 / fpr[ok], label=label, color=color, ls=ls, lw=1.8)
        visible = ok & (tpr >= 0.1)  # 右圖 x 軸從 0.1 開始，只看看得到的部分
        if visible.any():
            top = max(top, (1 / fpr[visible]).max())
    a1.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1)
    a1.set_xlabel("Efficiency for q (false positive rate)")
    a1.set_ylabel("Efficiency for H→bb")
    fig.legend(*a1.get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=14,
               title="model (AUC)", title_fontsize=14)
    a2.set_yscale("log")
    a2.set_xlim(0.1, 1)
    a2.set_ylim(1, 1.5 * top)  # 上限跟著資料走，最硬的曲線才不會被切掉
    a2.set_xlabel("Efficiency for H→bb (signal)")
    a2.set_ylabel("Background rejection 1/ε_q")
    a2.grid(alpha=0.3, which="both")
    return fig


def plot_loss_curves(hist: dict, n_cols: int = 4):
    """每個神經網路一格：train 和 validation 的 loss，點線是 validation loss 最低的 epoch。hist 是 {完整名稱: 訓練曲線}。

    點線不一定是實際留下來的 epoch：M0 用的是最後一個 epoch（見 registry 的 keep）。

    格子排成幾列（每列 n_cols 格），讓每一格夠大；所有格子共用 y 軸，才能互相比較。
    圖例放在最後一個空格裡，每一格都不用再放。"""
    use_style()
    n_rows = math.ceil(len(hist) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax, (name, h) in zip(flat, hist.items()):
        epochs = np.arange(1, len(h["train"]) + 1)
        ax.plot(epochs, h["train"], label="train")
        ax.plot(epochs, h["val"], label="validation")
        ax.axvline(h["best_epoch"], color="gray", ls=":", lw=1.2, label="lowest validation loss")
        ax.set_title(name.split(" ", 1)[0], fontsize=15)
        ax.set_xlabel("Epoch")
    for row in range(n_rows):
        axes[row, 0].set_ylabel("Cross-entropy loss")
    handles, labels = flat[0].get_legend_handles_labels()
    spare = flat[len(hist):]
    for ax in spare:
        ax.axis("off")
    if len(spare):
        spare[0].legend(handles, labels, loc="center", fontsize=14)
    else:
        flat[0].legend(handles, labels, fontsize=11)
    fig.tight_layout()
    return fig


def plot_jet(image: np.ndarray, title: str = ""):
    """單一噴流的影像（η-φ 平面，色階是 pT 比例，log 軸）。"""
    use_style()
    half = images.HALF_RANGE
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(image + 1e-7, origin="lower", cmap="YlGnBu", norm=LogNorm(vmin=1e-5, vmax=0.3),
                   extent=(-half, half, -half, half))
    ax.set_xlabel("Δφ")
    ax.set_ylabel("Δη")
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, label="pT fraction per pixel")
    return fig
