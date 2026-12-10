"""lineshapes 的測試：每個形狀積分起來應該是它的事件數 N，和幾個一看就知道答案的極限。"""
import numpy as np
import pytest

from colliderlab.dimuon import lineshapes as ls


def integral(f, lo, hi, points=400001):
    x = np.linspace(lo, hi, points)
    return np.trapezoid(f(x), x)


def test_exp_poly_constant_is_exp_of_c0():
    x = np.linspace(1.0, 2.0, 5)
    assert np.allclose(ls.exp_poly(x, [0.7], 1.0, 2.0), np.exp(0.7))


def test_exp_poly_maps_range_to_minus_one_one():
    # coeffs = [0, 1] → exp(t)：x = lo 時 t = −1，x = hi 時 t = +1，中點 t = 0
    values = ls.exp_poly(np.array([1.0, 1.5, 2.0]), [0.0, 1.0], 1.0, 2.0)
    assert values == pytest.approx([np.exp(-1), 1.0, np.exp(1)])


def test_exp_poly_is_always_positive():
    x = np.linspace(0, 10, 50)
    assert np.all(ls.exp_poly(x, [-50.0, 30.0, -80.0], 0, 10) > 0)


def test_gaussian_integrates_to_yield():
    assert integral(lambda x: ls.gaussian(x, 500.0, 3.0, 0.05), 2.0, 4.0) == pytest.approx(500.0, rel=1e-6)


def test_voigt_integrates_to_yield():
    # Lorentzian 的尾巴很長，積分範圍取寬一點；剩下的尾巴比 1e-3 小
    total = integral(lambda x: ls.voigt(x, 500.0, 3.0, 0.03, 0.01), -7.0, 13.0, 2_000_001)
    assert total == pytest.approx(500.0, rel=1e-3)


def test_voigt_without_natural_width_is_gaussian():
    x = np.linspace(2.8, 3.2, 41)
    assert np.allclose(ls.voigt(x, 100.0, 3.0, 0.03, 0.0), ls.gaussian(x, 100.0, 3.0, 0.03))


def test_voigt_without_resolution_is_breit_wigner():
    # σ = 0：Lorentzian，峰高 = N / (π·Γ/2)
    width = 0.2
    peak = ls.voigt(np.array([3.0]), 100.0, 3.0, 0.0, width)[0]
    assert peak == pytest.approx(100.0 / (np.pi * width / 2))


def test_crystal_ball_integrates_to_yield():
    total = integral(lambda x: ls.crystal_ball(x, 500.0, 3.0, 0.03, 1.5, 3.0), 0.0, 4.0, 1_000_001)
    assert total == pytest.approx(500.0, rel=1e-4)


def test_crystal_ball_has_heavier_left_tail_than_gaussian():
    # 左邊 5σ 處：Gaussian 幾乎是 0，Crystal Ball 的 power-law 尾巴還有明顯的值
    left = np.array([3.0 - 5 * 0.03])
    assert ls.crystal_ball(left, 1.0, 3.0, 0.03, 1.5, 3.0)[0] > 1e3 * ls.gaussian(left, 1.0, 3.0, 0.03)[0]
    # 右邊沒有尾巴：兩者只差一個歸一化常數（Crystal Ball 的面積有一部分在左尾巴）
    right = 3.0 + np.array([1.0, 2.0, 3.0]) * 0.03
    ratio = ls.crystal_ball(right, 1.0, 3.0, 0.03, 1.5, 3.0) / ls.gaussian(right, 1.0, 3.0, 0.03)
    assert np.allclose(ratio, ratio[0]) and ratio[0] < 1


def test_cb_plus_gauss_integrates_to_yield_and_reduces_to_cb():
    total = integral(lambda x: ls.cb_plus_gauss(x, 500.0, 3.0, 0.03, 1.5, 3.0, 0.3, 1.8), 0.0, 6.0, 1_000_001)
    assert total == pytest.approx(500.0, rel=1e-4)
    x = np.linspace(2.8, 3.2, 41)
    assert np.allclose(ls.cb_plus_gauss(x, 100.0, 3.0, 0.03, 1.5, 3.0, 0.0, 1.8),
                       ls.crystal_ball(x, 100.0, 3.0, 0.03, 1.5, 3.0))
