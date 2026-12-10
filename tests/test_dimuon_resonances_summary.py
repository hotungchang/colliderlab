"""resonances 和 summary 的測試：toy 資料上的區間 fit，和結果表的公式。"""
from types import SimpleNamespace

import numpy as np
import pytest

from colliderlab.dimuon import resonances, summary

REFERENCE = {"omega": {"width": 0.00868}, "phi": {"width": 0.004249}, "z": {"width": 2.4955}}


def flat_plus_peaks(lo, hi, n_bkg, peaks, seed):
    """平的背景 + 幾個 Gaussian 峰 (質量, σ, 事件數)。"""
    rng = np.random.default_rng(seed)
    parts = [rng.uniform(lo, hi, n_bkg)] + [rng.normal(m, s, n) for m, s, n in peaks]
    return np.concatenate(parts)


def test_omega_phi_recovers_both_masses_on_toy_data():
    data = flat_plus_peaks(0.62, 1.12, 12000, [(0.7827, 0.0094, 400), (1.0195, 0.0122, 500)], seed=1)
    fit = resonances.omega_phi(data, REFERENCE)
    assert abs(fit.p["m_omega"] - 0.7827) < 3 * fit.e["m_omega"]
    assert abs(fit.p["m_phi"] - 1.0195) < 3 * fit.e["m_phi"]
    assert fit.ndf == 100 - 8  # 100 格；N×2、m×2、r、b0..b2 共 8 個自由參數


def test_omega_phi_range_and_binning_can_be_changed():
    data = flat_plus_peaks(0.62, 1.12, 12000, [(0.7827, 0.0094, 400), (1.0195, 0.0122, 500)], seed=1)
    fit = resonances.omega_phi(data, REFERENCE, lo=0.65, hi=1.1, nbins=45)
    assert len(fit.n) == 45 and fit.lo == 0.65 and fit.hi == 1.1


def test_z_recovers_the_mass_on_toy_data():
    rng = np.random.default_rng(6)
    # Z toy：Breit-Wigner（Cauchy，半寬 Γ/2）再加上 Gaussian 的解析度 = Voigt
    z_events = 91.0 + 1.5 * rng.normal(size=6000) + 0.5 * 2.4955 * rng.standard_cauchy(6000)
    data = np.concatenate([z_events, rng.uniform(70, 110, 2000)])
    fit = resonances.z(data, REFERENCE)
    assert abs(fit.p["m_z"] - 91.0) < 3 * fit.e["m_z"]


def test_z_range_variants_use_half_gev_bins():
    rng = np.random.default_rng(4)
    data = np.concatenate([91.0 + 1.5 * rng.normal(size=6000) + 1.25 * rng.standard_cauchy(6000),
                           rng.uniform(70, 110, 2000)])
    variants = resonances.z_range_variants(data, REFERENCE, ranges=[(78, 104), (84, 98)])
    assert list(variants) == [(78, 104), (84, 98)]
    assert [len(f.n) for f in variants.values()] == [52, 28]


# ---------------------------------------------------------------- summary

def test_resolution_of_simple_peaks():
    omega_phi = dict(r=0.012, m_omega=0.78, m_phi=1.02)
    assert summary.resolution("omega", omega_phi) == pytest.approx(0.012 * 0.78)
    upsilon = dict(s_ups1s=0.08, m_ups1s=9.46, m_ups2s=10.02)
    assert summary.resolution("ups2s", upsilon) == pytest.approx(0.08 * 10.02 / 9.46)  # 按質量比例
    assert summary.resolution("z", dict(s_z=1.27)) == 1.27


def test_resolution_of_two_gaussian_mixture_is_the_rms_width():
    # 兩個同中心的 Gaussian（σ₁ 佔 1−f₂，k₂σ₁ 佔 f₂）：方差 = σ₁²[(1−f₂) + f₂k₂²]
    p = dict(s_jpsi=0.025, m_jpsi=3.0969, m_psi2s=3.686, f2=0.3, k2=2.0)
    core = 0.025 * 3.686 / 3.0969
    assert summary.resolution("psi2s", p) == pytest.approx(core * np.sqrt(0.7 + 0.3 * 4))
    assert summary.resolution("jpsi", dict(p, f2=0.0)) == pytest.approx(0.025)  # 沒有寬的那部分 → 就是 σ₁


def test_z_range_syst_is_half_of_max_minus_min():
    variants = {(76, 106): SimpleNamespace(p={"m_z": 90.78}), (86, 96): SimpleNamespace(p={"m_z": 90.88}),
                (82, 100): SimpleNamespace(p={"m_z": 90.83})}
    assert summary.z_range_syst(variants) == pytest.approx(0.05)


def test_relative_to_pdg_in_permille_and_z_error_includes_the_range_systematic():
    rows = [dict(key="jpsi", fit_mass=3.0969 * 0.999, fit_mass_err=0.0003, pdg_mass=3.0969),
            dict(key="z", fit_mass=90.0, fit_mass_err=0.03, pdg_mass=100.0)]
    rel = summary.relative_to_pdg(rows, z_syst=0.04)
    assert rel["jpsi"][0] == pytest.approx(-1.0)  # (0.999 − 1) × 1000 ‰
    assert rel["jpsi"][1] == pytest.approx(1e3 * 0.0003 / 3.0969)
    assert rel["z"][0] == pytest.approx(-100.0)
    assert rel["z"][1] == pytest.approx(1e3 * 0.05 / 100.0)  # √(0.03² + 0.04²) = 0.05
