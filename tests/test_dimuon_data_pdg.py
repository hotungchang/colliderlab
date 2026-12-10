"""data.py 和 pdg.py 的測試：已知質量的衰變算得回來；數字格式和備用的 PDG 數值。"""
import numpy as np
import pytest

from colliderlab.dimuon import data, pdg


def decay_columns(parent_mass, n=5, seed=3):
    """母粒子（質量 parent_mass）靜止時衰變成 μ⁺μ⁻，方向亂數：回傳 float32 的欄位，像資料檔那樣。"""
    rng = np.random.default_rng(seed)
    p_star = np.sqrt(parent_mass**2 / 4 - data.M_MU**2)  # 每個 μ子的動量大小
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    p1 = (p_star * direction).astype(np.float32)
    cols = {f"p{c}1": p1[:, i] for i, c in enumerate("xyz")}
    cols.update({f"p{c}2": -p1[:, i] for i, c in enumerate("xyz")})
    return cols


def test_pair_mass_recovers_parent_mass_as_float64():
    mass = data.pair_mass(decay_columns(3.0969))
    assert mass.dtype == np.float64
    assert np.allclose(mass, 3.0969, atol=1e-4)  # float32 的精度


def test_pair_mass_of_two_identical_muons_is_twice_the_muon_mass():
    # 兩個 μ子的 four-momentum 完全一樣：一起看就是一個靜止的 2m_μ 系統，M = 2m_μ
    cols = decay_columns(3.0969, n=3)
    same = {k: cols[k.replace("2", "1")] for k in cols}
    assert np.allclose(data.pair_mass(same), 2 * data.M_MU, atol=1e-3)


# ---------------------------------------------------------------- pdg

def test_fmt_pm_two_significant_digits_of_the_error():
    assert pdg.fmt_pm(3.0969, 0.0000062) == "3.0969000 ± 0.0000062"
    assert pdg.fmt_pm(90.8165, 0.039) == "90.817 ± 0.039"


def test_fmt_br_percent_above_0p1_percent_and_power_of_ten_below():
    assert pdg.fmt_br(0.05961, 0.00033) == "(5.961 ± 0.033) %"
    assert pdg.fmt_br(7.4e-5, 1.8e-5) == "(7.4 ± 1.8) × 10^-5"


def test_fallback_reference_has_every_particle(monkeypatch):
    def no_api():
        raise ModuleNotFoundError("pdg")

    monkeypatch.setattr(pdg, "_read_pdg_api", no_api)
    reference, source = pdg.load_reference()
    assert "fallback" in source
    assert [k for k, *_ in pdg.PARTICLES] == list(reference)
    assert reference["z"]["width"] == pytest.approx(2.4955)
    assert reference["jpsi"]["label"] == "J/ψ(1S)"


def test_reference_values_are_sane():
    reference, _ = pdg.load_reference()
    assert reference["z"]["mass"] == pytest.approx(91.1876, abs=0.01)
    for entry in reference.values():
        assert entry["mass"] > 0 and entry["width"] > 0 and 0 < entry["br"] < 1
