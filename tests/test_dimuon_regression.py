"""和 tests/reference/task1_results.json 比對：整個分析重跑一次，每個數字都要一樣。

這些測試讀真實資料、做完整的 fit，要加 `-m slow` 才會跑。
"""
import argparse
import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from colliderlab import cli  # noqa: E402
from colliderlab.dimuon import data, pdg  # noqa: E402
from colliderlab.dimuon.pipeline import run_analysis  # noqa: E402
from colliderlab.dimuon.single_peak import fit_single_peak  # noqa: E402
from conftest import REFERENCE_DIR  # noqa: E402

REL_TOL = 1e-9
FIGURES = ["task1_fit_omega_phi.png", "task1_fit_charmonium.png", "task1_fit_charmonium_single_cb.png",
           "task1_fit_upsilon.png", "task1_fit_z.png", "task1_mass_offsets.png", "task1_spectrum.png"]


@pytest.fixture(scope="module")
def reference_json():
    with open(REFERENCE_DIR / "task1_results.json", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def dimuon_data():
    return data.load_dimuon()


@pytest.fixture(scope="module")
def analysis(dimuon_data):
    reference, source = pdg.load_reference()
    return run_analysis(dimuon_data.mass, reference, source)


def compare(new, ref, path=""):
    """遞迴比較兩個 JSON 結構：key 和文字要一樣，數字的相對差 <= REL_TOL。"""
    if isinstance(ref, dict):
        assert list(new) == list(ref), path
        for key in ref:
            compare(new[key], ref[key], f"{path}/{key}")
    elif isinstance(ref, list):
        assert len(new) == len(ref), path
        for i, (a, b) in enumerate(zip(new, ref)):
            compare(a, b, f"{path}/{i}")
    elif isinstance(ref, float):
        assert new == pytest.approx(ref, rel=REL_TOL), path
    else:
        assert new == ref, path


@pytest.mark.slow
def test_data_summary(dimuon_data):
    assert dimuon_data.n_pairs == 100000
    assert dimuon_data.all_opposite_sign


@pytest.mark.slow
def test_pair_mass_is_bit_identical_to_the_notebook_formula():
    """pair_mass 和老師的 notebook 的寫法（float32 直接代公式）逐位元一樣。"""
    col = data.read_tree("dimuon")
    e1 = np.sqrt(col["px1"]**2 + col["py1"]**2 + col["pz1"]**2 + data.M_MU**2)
    e2 = np.sqrt(col["px2"]**2 + col["py2"]**2 + col["pz2"]**2 + data.M_MU**2)
    px, py, pz = col["px1"] + col["px2"], col["py1"] + col["py2"], col["pz1"] + col["pz2"]
    notebook = np.sqrt((e1 + e2)**2 - (px**2 + py**2 + pz**2)).astype(np.float64)
    assert np.array_equal(data.pair_mass(col), notebook)


@pytest.mark.slow
def test_full_analysis_reproduces_the_reference_json(analysis, reference_json):
    results = json.loads(json.dumps(analysis.results()))  # 和存檔一樣：先變成 JSON 再比
    compare(results, reference_json)


@pytest.mark.slow
@pytest.mark.parametrize("lo, hi, nbins, shape, tolerance_gev", [
    (2.9, 3.3, 80, "gauss", 0.005), (2.9, 3.3, 80, "voigt", 0.005), (2.9, 3.3, 80, "crystal_ball", 0.005),
    (2.75, 4.05, 130, "crystal_ball", 0.005),
    (80.0, 102.0, 44, "gauss", 0.1), (80.0, 102.0, 44, "voigt", 0.1), (80.0, 102.0, 44, "crystal_ball", 0.1),
])
def test_single_peak_agrees_with_the_nominal_fit(analysis, dimuon_data, lo, hi, nbins, shape, tolerance_gev):
    # J/ψ 的視窗要和 nominal 差在 5 MeV 以內，Z 在 100 MeV 以內
    region, key = ("charmonium", "m_jpsi") if hi < 10 else ("z", "m_z")
    fit = fit_single_peak(dimuon_data.mass, lo, hi, nbins, shape)
    assert abs(fit.p["m"] - analysis.fits[region].p[key]) < tolerance_gev


@pytest.mark.slow
def test_cli_writes_all_figures_and_the_reference_json(tmp_path, monkeypatch, reference_json):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    assert cli.main(["dimuon"]) == 0
    for name in FIGURES:
        assert (tmp_path / name).stat().st_size > 5000, name
    with open(tmp_path / "task1_results.json", encoding="utf-8") as fh:
        compare(json.load(fh), reference_json)


@pytest.mark.slow
def test_cli_single_region_saves_only_that_figure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    assert cli.main(["dimuon", "--region", "z"]) == 0
    # 只做一個區間：輸出寫到 partial/，results 資料夾本身不放任何檔案
    assert [p.name for p in tmp_path.iterdir()] == ["partial"]
    assert [p.name for p in (tmp_path / "partial").iterdir()] == ["task1_fit_z.png"]
    assert "m_z" in capsys.readouterr().out  # 印出參數表


def test_cli_registers_the_dimuon_subcommand():
    args = cli.build_parser().parse_args(["dimuon", "--region", "upsilon"])
    assert isinstance(args, argparse.Namespace) and args.region == "upsilon"
    assert callable(args.func)
