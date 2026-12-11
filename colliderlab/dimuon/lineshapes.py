"""峰和背景的數學形狀（lineshape）。

質量譜裡的一個粒子是「訊號峰 + 平滑的背景」。這個模組放用到的幾種形狀。
所有形狀的單位都是 events/GeV：對 x 積分就得到事件數。

符號：N 是事件數，m 是峰的位置，σ 是解析度，Γ 是自然寬度。

注意兩個 n：函數參數裡的小寫 `n` 是事件數 N；Crystal Ball 尾巴的指數在公式裡也叫 n，
但在這裡的參數名稱是 `power`。fit 的參數表（resonances.py 的 P["n"]）裡的 "n" 則是尾巴的指數。

    exp_poly         背景 exp(c0 + c1*t + c2*t^2 + ...)
    gaussian         Gaussian 峰
    voigt            Breit-Wigner 和 Gaussian 的 convolution
    crystal_ball     Gaussian 核心 + 左邊的 power-law 尾巴
    cb_plus_gauss    Crystal Ball + 同中心、比較寬的 Gaussian
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats


def exp_poly(x, coeffs, lo, hi):
    """背景 b(x) = exp(c0 + c1*t + c2*t^2 + ...)，coeffs = [c0, c1, ...]。

    t = (2x - lo - hi) / (hi - lo) 是把 x 從 [lo, hi] 換到 [-1, 1]，讓各階係數的大小差不多、fit 比較穩。
    取 exp 之後一定是正的，所以不會有負的事件數。
    """
    t = (2 * x - lo - hi) / (hi - lo)
    return np.exp(np.polynomial.polynomial.polyval(t, coeffs))


def gaussian(x, n, m, sigma):
    """Gaussian 峰：n * exp(-(x - m)^2 / (2 sigma^2)) / (sigma * sqrt(2π))。"""
    return n * stats.norm.pdf(x, m, sigma)


def voigt(x, n, m, sigma, width):
    """Voigt 峰：Breit-Wigner 和 Gaussian 的 convolution。

    粒子本身的質量分布是 Breit-Wigner（Lorentzian），全寬 Γ = `width`；
    偵測器再把它抹成 Gaussian，標準差 σ = `sigma`。兩個一起就是 Voigt。
    scipy 的 voigt_profile 要的是 Lorentzian 的半寬 Γ/2，所以傳 width / 2。
    """
    return n * special.voigt_profile(x - m, sigma, width / 2)


def crystal_ball(x, n, m, sigma, alpha, power):
    """Crystal Ball：Gaussian 核心 + 左邊的 power-law 尾巴。

    μ子放出光子時，算出來的質量會偏低，所以峰的左邊有一條尾巴。
    令 z = (x - m) / sigma：z > -alpha 的地方是 Gaussian，再往左換成 (n/alpha - alpha - z)^(-n) 形狀的尾巴，
    兩段在 z = -alpha 接起來。`power` 就是尾巴的指數 n（要大於 1）。公式用 scipy 的 crystalball。
    """
    return n * stats.crystalball.pdf(x, alpha, power, loc=m, scale=sigma)


def cb_plus_gauss(x, n, m, sigma, alpha, power, f2, k2):
    """Crystal Ball 加上同一個中心、較寬的 Gaussian：n * [(1 - f2) * CB + f2 * Gaussian(寬度 sigma * k2)]。

    f2 是寬的 Gaussian 佔的比例，k2 是它的寬度為核心 sigma 的幾倍。
    偵測器中間和前後兩邊的動量解析度不同，峰其實是兩種寬度混在一起。
    """
    core = crystal_ball(x, 1.0, m, sigma, alpha, power)
    wide = stats.norm.pdf(x, m, sigma * k2)
    return n * ((1 - f2) * core + f2 * wide)
