"""kinematics 模組的測試：用手算得出答案的例子檢查每條公式。"""
import numpy as np
import pytest

from colliderlab import kinematics as kin


def test_energy_of_particle_at_rest_is_its_mass():
    p = np.zeros((1, 3))
    assert kin.energy(p, 0.105658)[0] == pytest.approx(0.105658)


def test_energy_3_4_5_triangle():
    # |p| = 3、m = 4 → E = 5
    assert kin.energy(np.array([[3.0, 0.0, 0.0]]), 4.0)[0] == pytest.approx(5.0)


def test_invariant_mass_back_to_back_massless():
    # 兩個沒有質量的粒子背對背、各帶能量 E：M = 2E
    p1 = np.array([[0.0, 45.0, 0.0]])
    assert kin.invariant_mass(p1, -p1, 0.0, 0.0)[0] == pytest.approx(90.0)


def test_invariant_mass_collinear_massless_is_zero():
    p1 = np.array([[10.0, 0.0, 0.0]])
    assert kin.invariant_mass(p1, 2 * p1, 0.0, 0.0)[0] == pytest.approx(0.0, abs=1e-6)


def test_invariant_mass_is_lorentz_invariant():
    # 母粒子（質量 M）靜止時衰變成兩個粒子，再沿 z 方向 boost：算出來的 M 不變
    rng = np.random.default_rng(1)
    big_m, m = 3.0969, 0.105658
    p_star = np.sqrt(big_m**2 / 4 - m**2)  # 靜止系裡每個子粒子的動量大小
    direction = rng.normal(size=(200, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    p1, p2 = p_star * direction, -p_star * direction
    beta = 0.9
    gamma = 1 / np.sqrt(1 - beta**2)

    def boost_z(p):
        e = kin.energy(p, m)
        out = p.copy()
        out[:, 2] = gamma * (p[:, 2] + beta * e)
        return out

    assert np.allclose(kin.invariant_mass(p1, p2, m, m), big_m)
    assert np.allclose(kin.invariant_mass(boost_z(p1), boost_z(p2), m, m), big_m)


def test_pt_phi_eta_of_simple_directions():
    assert kin.transverse_momentum(3.0, 4.0) == pytest.approx(5.0)
    assert kin.azimuth(0.0, 1.0) == pytest.approx(np.pi / 2)
    assert kin.pseudorapidity(0.0, 1.0) == pytest.approx(0.0)  # 垂直 beam
    theta = np.deg2rad(30.0)
    eta = kin.pseudorapidity(np.cos(theta), 1.0)
    assert eta == pytest.approx(-np.log(np.tan(theta / 2)))


def test_wrap_angle_and_delta_r():
    assert kin.wrap_angle(np.deg2rad(350.0) - np.deg2rad(10.0)) == pytest.approx(np.deg2rad(-20.0))
    assert kin.wrap_angle(3 * np.pi) == pytest.approx(-np.pi)
    assert kin.delta_r(3.0, 4.0) == pytest.approx(5.0)
