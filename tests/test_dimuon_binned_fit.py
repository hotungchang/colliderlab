"""BinnedFit 的測試：用已知答案的 toy 資料，檢查 deviance、fit、自由度、訊號數和誤差傳遞。"""
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from colliderlab.dimuon.binned_fit import BinnedFit, background_start  # noqa: E402
from colliderlab.dimuon.lineshapes import exp_poly, gaussian  # noqa: E402

LO, HI, NBINS = 2.8, 3.4, 60
TRUE = dict(N=3000, m=3.1, sigma=0.03)


def gauss_plus_flat(x, P):
    peak = gaussian(x, P["N"], P["m"], P["sigma"])
    bkg = exp_poly(x, [P["b0"]], LO, HI)
    return peak + bkg, {"peak": peak, "bkg": bkg}


def toy_data(seed=7, n_bkg=6000):
    """3000 個 Gaussian 峰 + 6000 個平的背景，固定 seed。"""
    rng = np.random.default_rng(seed)
    peak = rng.normal(TRUE["m"], TRUE["sigma"], TRUE["N"])
    return np.concatenate([peak, rng.uniform(LO, HI, n_bkg)])


def make_fit(data, fixed=()):
    start = dict(N=2000, m=3.08, sigma=0.04, **background_start(data, LO, HI, NBINS, 0))
    limits = dict(N=(0, None), sigma=(0.005, 0.2))
    return BinnedFit(data, LO, HI, NBINS, start, gauss_plus_flat, limits=limits, fixed=fixed)


def test_background_start_is_flat_with_the_mean_rate():
    data = np.linspace(LO, HI, 6001)[:-1] + 0.0001  # 每格 100 個
    start = background_start(data, LO, HI, NBINS, 2)
    assert list(start) == ["b0", "b1", "b2"]
    assert start["b0"] == pytest.approx(np.log(100 / ((HI - LO) / NBINS)))
    assert start["b1"] == start["b2"] == 0.0


def test_deviance_is_zero_when_the_model_equals_the_data():
    # 每格剛好 k 個事件；常數模型 μ = k 時，每一項 μ − n + n ln(n/μ) 都是 0
    k = 20
    centers = LO + (np.arange(NBINS) + 0.5) * (HI - LO) / NBINS
    data = np.repeat(centers, k)
    fit = BinnedFit(data, LO, HI, NBINS, dict(a=k / ((HI - LO) / NBINS)),
                    lambda x, P: (np.full_like(x, P["a"]), {"flat": np.full_like(x, P["a"])}))
    assert fit.deviance([k / ((HI - LO) / NBINS)]) == pytest.approx(0.0, abs=1e-9)
    assert fit.deviance([2 * k / ((HI - LO) / NBINS)]) > 100  # 模型差一倍就很大


def test_fit_recovers_the_toy_parameters_within_3_sigma():
    fit = make_fit(toy_data()).run()
    for name in ("N", "m", "sigma"):
        assert abs(fit.p[name] - TRUE[name]) < 3 * fit.e[name], name
    assert fit.minuit.fval / fit.ndf < 1.5  # 模型就是產生資料的模型，D/ndf 應該約 1


def test_ndf_counts_bins_minus_free_parameters():
    data = toy_data()
    free = make_fit(data).run()
    fixed = make_fit(data, fixed=("sigma",)).run()
    assert free.ndf == NBINS - 4  # N、m、sigma、b0
    assert fixed.ndf == NBINS - 3
    assert fixed.p["sigma"] == 0.04  # 固定的參數沒有動


def test_signal_in_range_equals_yield_when_the_peak_is_inside():
    fit = make_fit(toy_data()).run()
    n_range, n_range_err = fit.signal_in_range("peak")
    assert n_range == pytest.approx(fit.p["N"], rel=1e-3)
    assert n_range_err == pytest.approx(fit.e["N"], rel=0.05)  # 訊號數 ≈ N，誤差也該 ≈ δN


def test_signal_in_range_error_of_a_counting_experiment_is_sqrt_n():
    # 只有一個常數：fit 範圍內的事件數的統計誤差是 √(總事件數)（Poisson）
    rng = np.random.default_rng(11)
    data = rng.uniform(LO, HI, 8000)
    start = dict(a=8000 / (HI - LO))
    fit = BinnedFit(data, LO, HI, NBINS, start,
                    lambda x, P: (np.full_like(x, P["a"]), {"flat": np.full_like(x, P["a"])})).run()
    n_range, n_range_err = fit.signal_in_range("flat")
    assert n_range == pytest.approx(8000, rel=1e-3)
    assert n_range_err == pytest.approx(np.sqrt(8000), rel=0.02)


def test_plot_returns_a_figure_with_data_and_pull_panels():
    import matplotlib.pyplot as plt

    fit = make_fit(toy_data()).run()
    fig = fit.plot("toy", {"peak": "peak", "bkg": "bkg"})
    assert len(fig.axes) == 2
    assert "toy" in fig.axes[0].get_title()
    plt.close(fig)
