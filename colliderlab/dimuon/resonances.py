"""每個質量區間的 fit：模型（density）、起始值、限制，和它們的變化版本。

每個函數吃整個質量 array，在 [lo, hi] 分成 nbins 格做 binned fit，回傳已經 run() 過的 BinnedFit。
lo、hi、nbins 的預設值就是解答 notebook 用的值；改它們就能換 fit 範圍和分格（互動 app 會用到）。
起始值和限制照解答 notebook，不隨 lo、hi 改變（除了背景的起始值，它由資料算）。

區間和模型：

    omega_phi            ω(782)、φ(1020)：兩個 Voigt（自然寬度固定為 PDG）+ exp_poly 背景；兩峰共用相對解析度 r = σ/m
    charmonium           J/ψ、ψ(2S)：(Crystal Ball + 較寬的 Gaussian) + exp_poly 背景；ψ(2S) 的寬度按質量比例放大
    charmonium_tail_check  把尾巴指數 n 固定在別的值再 fit，看峰位會動多少
    charmonium_single_cb   第一次嘗試：只用一個 Crystal Ball（用來和 nominal 比較）
    upsilon              Υ(1S、2S、3S)：三個 Gaussian（解析度按質量比例）+ 三次多項式的 exp_poly 背景
    z / z_range_variants Z：Voigt（自然寬度固定為 PDG 的 Γ_Z）+ 一次多項式的 exp_poly 背景；換 fit 範圍估系統誤差
"""
from __future__ import annotations

from colliderlab.dimuon.binned_fit import BinnedFit, background_start
from colliderlab.dimuon.lineshapes import cb_plus_gauss, crystal_ball, exp_poly, gaussian, voigt

UPSILON_KEYS = ("ups1s", "ups2s", "ups3s")


def _background(x, P: dict, order: int, lo: float, hi: float):
    """exp_poly 背景，係數取 P 裡的 b0 … b{order}。"""
    return exp_poly(x, [P[f"b{i}"] for i in range(order + 1)], lo, hi)


# ---------------------------------------------------------------- ω(782) 與 φ(1020)

def _density_omega_phi(x, P, widths, lo, hi):
    """兩個 Voigt（σ = r·m，兩峰共用 r）+ 二次的背景。"""
    omega = voigt(x, P["N_omega"], P["m_omega"], P["r"] * P["m_omega"], widths["omega"])
    phi = voigt(x, P["N_phi"], P["m_phi"], P["r"] * P["m_phi"], widths["phi"])
    bkg = _background(x, P, 2, lo, hi)
    return omega + phi + bkg, {"omega": omega, "phi": phi, "bkg": bkg}


def omega_phi(masses, reference: dict, lo: float = 0.62, hi: float = 1.12, nbins: int = 100) -> BinnedFit:
    """ω(782) 和 φ(1020) 一起 fit。

    自然寬度（ω 8.7 MeV、φ 4.2 MeV）和偵測器解析度差不多大，所以用 Voigt，寬度固定為 PDG 的值。
    ρ(770) 也衰變成 μ⁺μ⁻，但它的寬度有 147 MeV，在這裡會被背景吸收，分不出獨立的峰。
    """
    widths = {k: reference[k]["width"] for k in ("omega", "phi")}
    start = dict(N_omega=250, m_omega=0.78, N_phi=250, m_phi=1.02, r=0.012,
                 **background_start(masses, lo, hi, nbins, 2))
    limits = dict(N_omega=(0, None), N_phi=(0, None), r=(0.001, 0.05))

    def density(x, P):
        return _density_omega_phi(x, P, widths, lo, hi)

    return BinnedFit(masses, lo, hi, nbins, start, density, limits=limits).run()


# ---------------------------------------------------------------- J/ψ 與 ψ(2S)

CHARMONIUM_LIMITS = dict(N_jpsi=(0, None), N_psi2s=(0, None), s_jpsi=(0.005, 0.1), alpha=(0.3, 5), n=(1.05, 60),
                         f2=(0, 1), k2=(1.05, 5))


def _density_charmonium(x, P, lo, hi):
    """J/ψ 和 ψ(2S) 用同一組形狀參數；ψ(2S) 的 σ 是 J/ψ 的 σ 乘上質量比。"""
    shape = (P["alpha"], P["n"], P["f2"], P["k2"])
    jpsi = cb_plus_gauss(x, P["N_jpsi"], P["m_jpsi"], P["s_jpsi"], *shape)
    sigma2 = P["s_jpsi"] * P["m_psi2s"] / P["m_jpsi"]
    psi2s = cb_plus_gauss(x, P["N_psi2s"], P["m_psi2s"], sigma2, *shape)
    bkg = _background(x, P, 2, lo, hi)
    return jpsi + psi2s + bkg, {"jpsi": jpsi, "psi2s": psi2s, "bkg": bkg}


def _charmonium_start(masses, lo, hi, nbins) -> dict:
    return dict(N_jpsi=7000, m_jpsi=3.094, s_jpsi=0.025, alpha=1.5, n=3.0, f2=0.3, k2=1.8, N_psi2s=250,
                m_psi2s=3.686, **background_start(masses, lo, hi, nbins, 2))


def charmonium(masses, lo: float = 2.75, hi: float = 4.05, nbins: int = 130,
               fixed_n: float | None = None) -> BinnedFit:
    """J/ψ(1S) 和 ψ(2S) 一起 fit（nominal 模型）。

    一開始只用一個 Crystal Ball 的 D/ndf 是 183/120，峰右邊的 pull 有明顯的結構；
    所以加一個同中心、比較寬的 Gaussian（偵測器中間和前後兩邊的解析度不同）。
    fit 出來的尾巴指數 n 停在下限 1.05：n 接近 1 時尾巴掉得很慢，很多面積在 fit 範圍外，
    所以參數 N_jpsi 不能直接當訊號數，要用 signal_in_range。

    fixed_n：不是 None 的話，把 n 固定在這個值再 fit（用來檢查尾巴對峰位的影響）。
    """
    start = _charmonium_start(masses, lo, hi, nbins)
    fixed = ()
    if fixed_n is not None:
        start["n"] = fixed_n
        fixed = ("n",)

    def density(x, P):
        return _density_charmonium(x, P, lo, hi)

    return BinnedFit(masses, lo, hi, nbins, start, density, limits=CHARMONIUM_LIMITS, fixed=fixed).run()


def charmonium_tail_check(masses, nominal: BinnedFit, n_values=(1.5, 2, 3, 5, 10), lo: float = 2.75,
                          hi: float = 4.05, nbins: int = 130) -> dict:
    """把 n 固定在 n_values 裡的每個值再 fit，看 J/ψ 和 ψ(2S) 的峰位離 nominal 最多差多少 [GeV]。"""
    fits = []
    for n_fixed in n_values:
        f = charmonium(masses, lo, hi, nbins, fixed_n=n_fixed)
        fits.append(dict(n=n_fixed, m_jpsi=f.p["m_jpsi"], m_psi2s=f.p["m_psi2s"], deviance=f.minuit.fval,
                         ndf=f.ndf))
    max_shift = {}
    for k in ("jpsi", "psi2s"):
        max_shift[k] = max(abs(t[f"m_{k}"] - nominal.p[f"m_{k}"]) for t in fits)
    return dict(n_nominal=nominal.p["n"], fits=fits, max_shift=max_shift)


def _density_single_cb(x, P, lo, hi):
    jpsi = crystal_ball(x, P["N_jpsi"], P["m_jpsi"], P["s_jpsi"], P["alpha"], P["n"])
    sigma2 = P["s_jpsi"] * P["m_psi2s"] / P["m_jpsi"]
    psi2s = crystal_ball(x, P["N_psi2s"], P["m_psi2s"], sigma2, P["alpha"], P["n"])
    bkg = _background(x, P, 2, lo, hi)
    return jpsi + psi2s + bkg, {"jpsi": jpsi, "psi2s": psi2s, "bkg": bkg}


def charmonium_single_cb(masses, nominal: BinnedFit, lo: float = 2.75, hi: float = 4.05,
                         nbins: int = 130) -> BinnedFit:
    """第一次嘗試：J/ψ 和 ψ(2S) 都只用一個 Crystal Ball（沒有較寬的 Gaussian）。

    起始值用 nominal fit 的結果，只有 n 從 3.0 開始。
    """
    start = dict(nominal.p)
    start["n"] = 3.0
    limits = dict(CHARMONIUM_LIMITS)
    for name in ("f2", "k2"):  # 沒有寬的 Gaussian，就沒有這兩個參數
        del start[name]
        del limits[name]

    def density(x, P):
        return _density_single_cb(x, P, lo, hi)

    return BinnedFit(masses, lo, hi, nbins, start, density, limits=limits).run()


# ---------------------------------------------------------------- Υ(1S)、Υ(2S)、Υ(3S)

def _density_upsilon(x, P, lo, hi):
    """三個 Gaussian，σ 依質量比例縮放（σₖ = σ₁ · mₖ/m₁）+ 三次的背景。"""
    comps = {}
    for key in UPSILON_KEYS:
        sigma = P["s_ups1s"] * P[f"m_{key}"] / P["m_ups1s"]
        comps[key] = gaussian(x, P[f"N_{key}"], P[f"m_{key}"], sigma)
    comps["bkg"] = _background(x, P, 3, lo, hi)
    return sum(comps.values()), comps


def upsilon(masses, lo: float = 8.6, hi: float = 11.4, nbins: int = 140) -> BinnedFit:
    """Υ(1S)、Υ(2S)、Υ(3S) 一起 fit。背景在這一段上升得很快，用三次多項式的指數。"""
    start = dict(N_ups1s=1800, m_ups1s=9.45, s_ups1s=0.07, N_ups2s=500, m_ups2s=10.01, N_ups3s=350,
                 m_ups3s=10.35, **background_start(masses, lo, hi, nbins, 3))
    limits = {}
    for k in UPSILON_KEYS:
        limits[f"N_{k}"] = (0, None)
    limits.update(s_ups1s=(0.02, 0.3), m_ups2s=(9.85, 10.15), m_ups3s=(10.2, 10.5))

    def density(x, P):
        return _density_upsilon(x, P, lo, hi)

    return BinnedFit(masses, lo, hi, nbins, start, density, limits=limits).run()


# ---------------------------------------------------------------- Z 玻色子

def _density_z(x, P, width, lo, hi):
    signal = voigt(x, P["N_z"], P["m_z"], P["s_z"], width)
    bkg = _background(x, P, 1, lo, hi)
    return signal + bkg, {"z": signal, "bkg": bkg}


def z(masses, reference: dict, lo: float = 80.0, hi: float = 102.0, nbins: int = 44) -> BinnedFit:
    """Z 的 fit：Voigt 的 Breit-Wigner 寬度固定為 PDG 的 Γ_Z，Gaussian σ 是偵測器解析度。

    Voigt 是對稱的，沒有低質量尾巴。如果 μ子放出光子（末態輻射 FSR）讓 Z 峰左邊多一條尾巴，
    fit 的結果就會跟著 fit 範圍變，見 z_range_variants。
    """
    start = dict(N_z=4000, m_z=91.0, s_z=1.5, **background_start(masses, lo, hi, nbins, 1))
    limits = dict(N_z=(0, None), s_z=(0.1, 5), m_z=(85, 97))
    width = reference["z"]["width"]

    def density(x, P):
        return _density_z(x, P, width, lo, hi)

    return BinnedFit(masses, lo, hi, nbins, start, density, limits=limits).run()


Z_VARIANT_RANGES = [(76, 106), (78, 104), (82, 100), (84, 98), (86, 96)]


def z_range_variants(masses, reference: dict, ranges=Z_VARIANT_RANGES, bin_width: float = 0.5) -> dict:
    """換不同的 fit 範圍重做 Z 的 fit：回傳 {(lo, hi): BinnedFit}，格寬都是 bin_width [GeV]。

    預設的 Z_VARIANT_RANGES 只有這五個範圍，不含 nominal fit 的 80–102 GeV。
    """
    fits = {}
    for lo, hi in ranges:
        nbins = int(round((hi - lo) / bin_width))
        fits[(lo, hi)] = z(masses, reference, lo, hi, nbins)
    return fits
