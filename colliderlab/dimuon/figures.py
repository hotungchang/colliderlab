"""Task 1 的圖：每個區間的 fit 圖已經在 BinnedFit.plot，這裡放其他兩張圖和每張圖的標題、檔名。

    plot_mass_offsets   每個峰的 (m_fit/m_PDG − 1) [‰]，橫軸是 PDG 質量（log）
    plot_spectrum       整個質量譜，x、y 都用 log：每 GeV 的事件數 = 每格事件數 / 格寬
    fit_figures         每個 fit 的圖：回傳 [(檔名, Figure)]
"""
from __future__ import annotations

import numpy as np

from colliderlab.dimuon.binned_fit import use_dimuon_style

# 區間 → (標題, 檔名, 成分的圖例文字, plot 的額外選項)
FIT_PLOTS = {
    "omega_phi": ("ω(782) and φ(1020)", "task1_fit_omega_phi.png",
                  {"omega": "ω signal (Voigt)", "phi": "φ signal (Voigt)", "bkg": "Background"},
                  dict(legend_loc="upper center", headroom=1.5, legend_cols=2)),
    "charmonium": ("J/ψ(1S) and ψ(2S)", "task1_fit_charmonium.png",
                   {"jpsi": "J/ψ signal\n(Crystal Ball + Gaussian)", "psi2s": "ψ(2S) signal",
                    "bkg": "Background"}, {}),
    "upsilon": ("Υ(1S), Υ(2S), Υ(3S)", "task1_fit_upsilon.png",
                {"ups1s": "Υ(1S)", "ups2s": "Υ(2S)", "ups3s": "Υ(3S)", "bkg": "Background"},
                dict(legend_loc="upper right", headroom=1.05, legend_cols=2)),
    "z": ("Z boson", "task1_fit_z.png", {"z": "Z signal (Voigt)", "bkg": "Background"},
          dict(legend_loc="upper left")),  # 圖例放左上，不要擋到峰下降的那一邊
}
SINGLE_CB_PLOT = ("J/ψ(1S) and ψ(2S), first try: one Crystal Ball", "task1_fit_charmonium_single_cb.png",
                  {"jpsi": "J/ψ signal (Crystal Ball)", "psi2s": "ψ(2S) signal", "bkg": "Background"}, {})

# 讓標籤不要互相壓到的位置微調（point）和質量譜上標籤的位置（GeV, events/GeV）
LABEL_OFFSET = {"ups1s": (-54, -4), "ups3s": (10, -14), "ups2s": (-22, 42), "jpsi": (-30, -32), "psi2s": (10, -22),
                "z": (8, -4)}
LABEL_POS = {"omega": (0.55, 6e4), "phi": (1.45, 6e4), "jpsi": (3.1, 3e5), "psi2s": (4.6, 1.5e4),
             "ups1s": (6.3, 6e4), "ups2s": (10.0, 2e5), "ups3s": (15.5, 6e4), "z": (91.2, 1e4)}


def fit_figures(fits: dict, single_cb) -> list[tuple[str, object]]:
    """五張 fit 圖：[(檔名, Figure)]。single_cb 是 J/ψ 第一次嘗試（一個 Crystal Ball）的 fit。"""
    figures = []
    for region, (title, filename, labels, options) in FIT_PLOTS.items():
        figures.append((filename, fits[region].plot(title, labels, **options)))
    title, filename, labels, options = SINGLE_CB_PLOT
    figures.append((filename, single_cb.plot(title, labels, **options)))
    return figures


def plot_mass_offsets(rows: list[dict], rel: dict):
    """每個峰和 PDG 的相對差 (m_fit/m_PDG − 1) [‰]；誤差棒是統計誤差（Z 再加上 fit 範圍）。"""
    import matplotlib.pyplot as plt

    use_dimuon_style()
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    for r in rows:
        key = r["key"]
        offset, error = rel[key]
        ax.errorbar(r["pdg_mass"], offset, yerr=error, fmt="o", color="C3" if key == "z" else "C0", capsize=3,
                    zorder=3)
        ax.annotate(r["label"].replace(" boson", ""), (r["pdg_mass"], offset), LABEL_OFFSET.get(key, (6, 6)),
                    textcoords="offset points", fontsize=15)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("PDG mass [GeV]")
    ax.set_ylabel("(m_fit / m_PDG − 1)  [‰]")
    ax.set_title("Fitted peak position relative to PDG", fontsize=16)
    return fig


def plot_spectrum(masses, reference: dict):
    """整個質量譜：x 用 log 格（0.3 到 150 GeV 分 600 格），y 是每 GeV 的事件數，也用 log。"""
    import matplotlib.pyplot as plt

    use_dimuon_style()
    bins = np.logspace(np.log10(0.3), np.log10(150), 600)
    counts, _ = np.histogram(masses, bins=bins)
    density = counts / np.diff(bins)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(bins[:-1], density, where="post", color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 150)
    ax.set_ylim(0.5, 8e5)
    ax.set_xlabel("Dimuon invariant mass [GeV]")
    ax.set_ylabel("Events / GeV")
    for key, (text_x, text_y) in LABEL_POS.items():
        mass = reference[key]["mass"]
        height = density[np.searchsorted(bins, mass) - 1]
        ax.annotate(reference[key]["label"].replace(" boson", ""), (mass, height * 1.15), (text_x, text_y),
                    ha="center", fontsize=15, color="C3", arrowprops=dict(arrowstyle="-", color="C3", lw=0.6))
    ax.set_title(f"Dimuon invariant mass spectrum ({len(masses):,} opposite-charge pairs)", fontsize=15)
    return fig
