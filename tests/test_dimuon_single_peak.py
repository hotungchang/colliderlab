"""fit_single_peak 的測試：產生已知的「一個峰 + 背景」toy 資料（固定 seed），看 fit 能不能找回參數。"""
import numpy as np
import pytest
from scipy import stats

from colliderlab.dimuon.single_peak import SHAPES, fit_single_peak

LO, HI, NBINS = 2.6, 3.6, 100
TRUE_M, TRUE_SIGMA, N_PEAK, N_BKG = 3.1, 0.03, 4000, 8000


def toy_peak(shape, rng):
    if shape == "gauss":
        return rng.normal(TRUE_M, TRUE_SIGMA, N_PEAK)
    if shape == "voigt":  # Voigt = Gaussian + Lorentzian（半寬 0.02）的隨機數相加
        return rng.normal(TRUE_M, TRUE_SIGMA, N_PEAK) + 0.02 * rng.standard_cauchy(N_PEAK)
    return stats.crystalball.rvs(1.5, 3.0, loc=TRUE_M, scale=TRUE_SIGMA, size=N_PEAK, random_state=rng)


def toy_data(shape, seed=5):
    """一個峰 + 向下掉的指數背景：背景用 inverse-CDF 抽樣，x = lo − ln(1 − u(1 − e^{−kL}))/k。"""
    rng = np.random.default_rng(seed)
    k, length = 1.0, HI - LO
    bkg = LO - np.log(1 - rng.uniform(size=N_BKG) * (1 - np.exp(-k * length))) / k
    peak = toy_peak(shape, rng)
    return np.concatenate([peak[(peak > LO) & (peak < HI)], bkg])


@pytest.mark.parametrize("shape", SHAPES)
def test_fit_recovers_mass_and_yield_within_3_sigma(shape):
    fit = fit_single_peak(toy_data(shape), LO, HI, NBINS, shape)
    assert abs(fit.p["m"] - TRUE_M) < 3 * fit.e["m"]
    # 範圍內的訊號數 ≈ 產生的 4000 個事件。Crystal Ball 的尾巴有一部分被背景吸收，所以容許 10%
    signal, _ = fit.signal_in_range("peak")
    assert signal == pytest.approx(N_PEAK, rel=0.10)


def test_gauss_fit_also_recovers_sigma():
    fit = fit_single_peak(toy_data("gauss"), LO, HI, NBINS, "gauss")
    assert abs(fit.p["sigma"] - TRUE_SIGMA) < 3 * fit.e["sigma"]


def test_voigt_natural_width_is_free_and_not_negative():
    fit = fit_single_peak(toy_data("voigt"), LO, HI, NBINS, "voigt")
    assert fit.p["width"] >= 0
    assert fit.p["width"] > 0.02  # toy 的自然寬度是 2 × 0.02 = 0.04，fit 不該把它丟成 0
    gauss_only = fit_single_peak(toy_data("gauss"), LO, HI, NBINS, "voigt")
    assert gauss_only.p["width"] < 0.02  # 沒有自然寬度的資料：fit 出的寬度小


def test_mass_start_selects_which_peak_is_fitted():
    # 兩個峰：3.1（比較高）和 3.35。不給 mass_start 抓最高的格 → 3.1；給 3.35 → 從那裡開始 fit
    rng = np.random.default_rng(2)
    bkg = rng.uniform(LO, HI, 6000)
    data = np.concatenate([bkg, rng.normal(3.1, 0.03, 3000), rng.normal(3.35, 0.03, 1500)])
    assert fit_single_peak(data, LO, HI, NBINS, "gauss").p["m"] == pytest.approx(3.1, abs=0.01)
    assert fit_single_peak(data, LO, HI, NBINS, "gauss", mass_start=3.35).p["m"] == pytest.approx(3.35, abs=0.01)


def test_background_order_sets_the_number_of_background_parameters():
    data = toy_data("gauss")
    assert [n for n in fit_single_peak(data, LO, HI, NBINS, "gauss", bkg_order=1).names if n.startswith("b")] \
        == ["b0", "b1"]
    assert [n for n in fit_single_peak(data, LO, HI, NBINS, "gauss", bkg_order=3).names if n.startswith("b")] \
        == ["b0", "b1", "b2", "b3"]


def test_unknown_shape_is_rejected():
    with pytest.raises(ValueError):
        fit_single_peak(toy_data("gauss"), LO, HI, NBINS, "lorentz")
