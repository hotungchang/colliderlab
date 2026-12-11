"""通用的單峰 fit：一個峰 + exp_poly 背景。互動 app 讓使用者自己選範圍、格數和峰的形狀時用。

老師的 notebook 和解答 notebook 都沒有這個功能，是為了 app 另外加的；正式分析的 fit 在 resonances.py，和這個檔案無關。

起始值是自動決定的：峰位置是最高那一格的中心（或使用者給的 mass_start），σ 是範圍的 1/20，
N 是比背景多出來的事件數（每格的中位數當作背景），背景一開始是平的。
限制是為了讓 fit 穩定：m 在 [lo, hi]、σ 在 [格寬/4, 範圍/3]、N >= 0；
Voigt 的自然寬度 Γ 是自由參數、下限 0；Crystal Ball 的 α、n 和 resonances.py 用一樣的限制。
"""
from __future__ import annotations

import numpy as np

from colliderlab.dimuon.binned_fit import BinnedFit, background_start
from colliderlab.dimuon.lineshapes import crystal_ball, exp_poly, gaussian, voigt

SHAPES = ("gauss", "voigt", "crystal_ball")


def _density(x, P, shape, bkg_order, lo, hi):
    """一個峰 + exp_poly 背景；成分的名字是 "peak" 和 "bkg"。"""
    if shape == "gauss":
        peak = gaussian(x, P["N"], P["m"], P["sigma"])
    elif shape == "voigt":
        peak = voigt(x, P["N"], P["m"], P["sigma"], P["width"])
    else:
        peak = crystal_ball(x, P["N"], P["m"], P["sigma"], P["alpha"], P["n"])
    bkg = exp_poly(x, [P[f"b{i}"] for i in range(bkg_order + 1)], lo, hi)
    return peak + bkg, {"peak": peak, "bkg": bkg}


def _start_and_limits(masses, lo, hi, nbins, shape, bkg_order, mass_start) -> tuple[dict, dict]:
    """起始值和限制（見檔案開頭的說明）。"""
    counts, edges = np.histogram(masses, bins=nbins, range=(lo, hi))
    bin_width = (hi - lo) / nbins
    if mass_start is None:
        top = np.argmax(counts)  # 事件最多的那一格
        mass_start = 0.5 * (edges[top] + edges[top + 1])
    sigma = (hi - lo) / 20
    excess = np.maximum(counts - np.median(counts), 0)  # 每一格比背景多出來的事件，負的當 0
    n_peak = max(float(np.sum(excess)), 1.0)
    start = dict(N=n_peak, m=float(mass_start), sigma=sigma)
    limits = dict(N=(0, None), m=(lo, hi), sigma=(bin_width / 4, (hi - lo) / 3))
    if shape == "voigt":
        start["width"] = 0.1 * sigma  # 從比 σ 小的自然寬度開始；下限 0 = 沒有自然寬度（純 Gaussian）
        limits["width"] = (0, None)
    if shape == "crystal_ball":
        start.update(alpha=1.5, n=3.0)
        limits.update(alpha=(0.3, 5), n=(1.05, 60))
    start.update(background_start(masses, lo, hi, nbins, bkg_order))
    return start, limits


def fit_single_peak(masses, lo: float, hi: float, nbins: int, shape: str, bkg_order: int = 2,
                    mass_start: float | None = None) -> BinnedFit:
    """在 [lo, hi] 用 nbins 格 fit 一個峰加 exp_poly 背景（bkg_order 次多項式），回傳 run() 過的 BinnedFit。

    shape 是 "gauss"、"voigt" 或 "crystal_ball"。參數叫 N、m、sigma，Voigt 多一個 width，
    Crystal Ball 多 alpha、n；背景是 b0、b1…。成分叫 "peak" 和 "bkg"。
    """
    if shape not in SHAPES:
        raise ValueError(f"shape 要是 {SHAPES} 其中之一，收到 {shape}")
    start, limits = _start_and_limits(masses, lo, hi, nbins, shape, bkg_order, mass_start)

    def density(x, P):
        return _density(x, P, shape, bkg_order, lo, hi)

    return BinnedFit(masses, lo, hi, nbins, start, density, limits=limits).run(tolerate_limit=True)
