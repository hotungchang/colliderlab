"""colliderlab/app/helpers.py 的測試：非 UI 的邏輯（讀結果檔、fit、表格、圖）。

快的測試用合成資料（答案已知）或很快的真實資料；和結果 JSON 逐個數字比對的檢查確認「畫面上的數字就是套件算的數字」。
"""
import inspect
import json
import math

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from colliderlab.app import helpers  # noqa: E402
from colliderlab.dimuon import resonances  # noqa: E402
from colliderlab.paths import results_dir  # noqa: E402


@pytest.fixture(scope="module")
def pdg_reference():
    return helpers.load_pdg()[0]


@pytest.fixture(scope="module")
def masses():
    return helpers.load_masses()


@pytest.fixture(scope="module")
def ditau_setup():
    return helpers.load_ditau_setup()


def load_result_file(task: int) -> dict:
    results, command = helpers.read_results(task)
    if results is None:
        pytest.skip(f"沒有 results/task{task}_results.json（{command}）")
    return results


# ---------------------------------------------------------------- 總覽

def test_read_results_missing_file_names_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    results, command = helpers.read_results(2)
    assert results is None
    assert command == "python -m colliderlab ditau"


def test_read_results_reads_the_json(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    (tmp_path / "task1_results.json").write_text(json.dumps({"a": 1.5}), encoding="utf-8")
    assert helpers.read_results(1)[0] == {"a": 1.5}


def test_headlines_pick_the_right_entries():
    task2 = {"results": {"REC (no correction)": {"rms": 21.0}, "E0 a": {"rms": 16.0}, "E6 b": {"rms": 11.0},
                         "E3 c": {"rms": 12.0}}}
    head = helpers.headline_ditau(task2)
    assert (head["rec_rms"], head["best_name"], head["best_rms"]) == (21.0, "E6 b", 11.0)
    task3 = {"results": {"Jet mass only": {"auc": 0.7}, "M0 cnn": {"auc": 0.89}, "M4 x": {"auc": 0.95}},
             "best_by_validation": "M4 x"}
    head = helpers.headline_jets(task3)
    assert (head["first_name"], head["first_auc"], head["best_auc"]) == ("M0 cnn", 0.89, 0.95)


def test_headline_dimuon_values_come_from_the_json():
    results = load_result_file(1)
    rows = helpers.headline_dimuon(results)
    assert [r["label"] for r in rows] == ["J/ψ(1S)", "Z boson"]
    z_row = next(r for r in results["rows"] if r["key"] == "z")
    assert rows[1]["fit_mass"] == z_row["fit_mass"] and rows[1]["pull"] == z_row["pull"]


# ---------------------------------------------------------------- dimuon

def test_region_defaults_equal_the_analysis_defaults():
    functions = {"omega_phi": resonances.omega_phi, "charmonium": resonances.charmonium,
                 "upsilon": resonances.upsilon, "z": resonances.z}
    for region, function in functions.items():
        _, lo, hi, nbins, min_lo, max_hi = helpers.REGIONS[region]
        defaults = {k: v.default for k, v in inspect.signature(function).parameters.items()}
        assert (lo, hi, nbins) == (defaults["lo"], defaults["hi"], defaults["nbins"])
        assert min_lo < lo < hi < max_hi


@pytest.mark.parametrize("region", ["omega_phi", "z", "upsilon", "charmonium"])
def test_default_region_fit_equals_the_results_json(region, masses, pdg_reference):
    """用預設的範圍和格數，表格的 fit 質量、誤差和 pull 和 task1_results.json 完全一樣。"""
    results = load_result_file(1)
    _, lo, hi, nbins, _, _ = helpers.REGIONS[region]
    fit, error = helpers.fit_region(masses, pdg_reference, region, lo, hi, nbins)
    assert error is None
    for row in helpers.region_peak_rows(fit, region, pdg_reference):
        expected = next(r for r in results["rows"] if r["label"] == row["label"])
        assert row["fit_mass"] == pytest.approx(expected["fit_mass"], rel=1e-9)
        assert row["fit_err"] == pytest.approx(expected["fit_mass_err"], rel=1e-9)
        assert row["pull"] == pytest.approx(expected["pull"], rel=1e-9)
        assert row["diff"] == pytest.approx(row["fit_mass"] - expected["pdg_mass"], rel=1e-9)
    summary = helpers.fit_summary(fit)
    assert (summary["deviance"], summary["ndf"]) == pytest.approx(tuple(results["fit_quality"][region]), rel=1e-9)


def test_region_fits_find_phi_and_z_near_their_masses(masses, pdg_reference):
    """ω/φ 區間 fit 出的 φ 質量和 Z 區間 fit 出的 Z 質量，都在已知值附近。"""
    fits = {}
    for region in ("omega_phi", "z"):
        _, lo, hi, nbins, _, _ = helpers.REGIONS[region]
        fits[region] = helpers.fit_region(masses, pdg_reference, region, lo, hi, nbins)[0]
    assert fits["omega_phi"].p["m_phi"] == pytest.approx(1.0195, abs=0.002)
    assert fits["z"].p["m_z"] == pytest.approx(91.19, abs=0.5)  # 資料的 Z 峰比 PDG 低約 0.4 GeV（見 task1 結果）


def test_changing_the_bins_changes_the_fit_but_not_much(masses, pdg_reference):
    default = helpers.fit_region(masses, pdg_reference, "z", 80.0, 102.0, 44)[0]
    finer = helpers.fit_region(masses, pdg_reference, "z", 80.0, 102.0, 88)[0]
    assert finer.ndf == default.ndf + 44
    assert finer.p["m_z"] != default.p["m_z"]
    assert abs(finer.p["m_z"] - default.p["m_z"]) < 0.1


def test_failed_fit_returns_a_message_not_an_exception(masses, pdg_reference):
    fit, error = helpers.fit_region(masses, pdg_reference, "z", 0.001, 0.002, 44)  # 範圍裡沒有資料
    assert fit is None
    assert "fit 失敗" in error and "沒有收斂" in error
    fit, error = helpers.fit_custom_peak(masses, 20.0, 30.0, 50, "crystal_ball", 3)  # 範圍裡沒有峰
    assert fit is None and "fit 失敗" in error
    # 瀏覽器裡把兩個滑桿拉到同一點（寬度 0）：給說明，不丟 ZeroDivisionError
    fit, error = helpers.fit_custom_peak(masses, 95.0, 95.0, 44, "voigt", 1)
    assert fit is None and "寬度是 0" in error
    fit, error = helpers.fit_region(masses, pdg_reference, "z", 91.0, 91.0, 44)
    assert fit is None and "寬度是 0" in error


@pytest.mark.parametrize("shape", ["gauss", "voigt", "crystal_ball"])
def test_custom_fit_recovers_a_toy_peak(shape):
    """toy 資料：峰在 5.0 GeV、σ = 0.2 GeV 的 Gaussian + 平的背景；fit 的峰位要在 4 個誤差以內。"""
    rng = np.random.default_rng(1)
    toy = np.concatenate([rng.normal(5.0, 0.2, 5000), rng.uniform(3.0, 7.0, 4000)])
    fit, error = helpers.fit_custom_peak(toy, 3.0, 7.0, 80, shape, 1)
    assert error is None
    assert abs(fit.p["m"] - 5.0) < 4 * fit.e["m"]
    assert fit.p["sigma"] == pytest.approx(0.2, rel=0.2)
    signal, signal_err = helpers.signal_events(fit)
    assert signal == pytest.approx(5000, abs=4 * max(signal_err, 70))


def test_parameter_rows_list_every_fit_parameter():
    rng = np.random.default_rng(2)
    toy = np.concatenate([rng.normal(5.0, 0.2, 3000), rng.uniform(3.0, 7.0, 3000)])
    fit, _ = helpers.fit_custom_peak(toy, 3.0, 7.0, 60, "gauss", 2)
    rows = helpers.parameter_rows(fit)
    assert [r["name"] for r in rows] == ["N", "m", "sigma", "b0", "b1", "b2"]
    assert all(r["error"] > 0 for r in rows if not r["fixed"])


def test_spectrum_figure_shades_the_window(masses, pdg_reference):
    plain = helpers.spectrum_figure(masses, pdg_reference, 80.0, 102.0)
    shaded_patches = plain.axes[0].patches
    assert len(shaded_patches) == 1
    shade = shaded_patches[0]
    assert (shade.get_x(), shade.get_x() + shade.get_width()) == (80.0, 102.0)
    assert plain.axes[0].get_xscale() == "log" and plain.axes[0].get_yscale() == "log"


def test_dimuon_figures_restore_the_shared_font_size(masses, pdg_reference):
    """dimuon 的畫圖函數會把 font.size 設成 17；helper 畫完要設回 15，不然別頁（jet 影像）的刻度會擠在一起。"""
    import matplotlib.pyplot as plt

    helpers.spectrum_figure(masses, pdg_reference, 80.0, 102.0)
    assert plt.rcParams["font.size"] == 15
    toy = np.random.default_rng(3).normal(5.0, 0.2, 3000)
    fit, _ = helpers.fit_custom_peak(toy, 4.0, 6.0, 60, "gauss", 1)
    helpers.custom_figure(fit, "gauss")
    assert plt.rcParams["font.size"] == 15
    _, lo, hi, nbins, _, _ = helpers.REGIONS["z"]
    fit, _ = helpers.fit_region(masses, pdg_reference, "z", lo, hi, nbins)
    helpers.region_figure(fit, "z")
    assert plt.rcParams["font.size"] == 15


# ---------------------------------------------------------------- ditau

def test_ditau_mass_table_equals_the_results_json(ditau_setup):
    """每個方法的 mean、rms、σ68 和 task2_results.json 一樣（網路輸出是 float32，容許 1e-6 的相對誤差）。"""
    results = load_result_file(2)["results"]
    names = helpers.method_names(ditau_setup)
    assert names[:2] == ["REC (no correction)", "Fixed scaling"]
    for row in helpers.mass_table(ditau_setup, names):
        expected = results[row["method"]]
        assert row["mean"] == pytest.approx(expected["mean"], rel=1e-6)
        assert row["rms"] == pytest.approx(expected["rms"], rel=1e-6)
        assert row["s68"] == pytest.approx(expected["s68"], rel=1e-6)


def test_ditau_mass_figure_draws_the_chosen_methods(ditau_setup):
    names = helpers.method_names(ditau_setup)
    fig = helpers.mass_figure(ditau_setup, [names[0], names[-1]])
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend == ["REC (no correction)", "E6", "125 GeV"]
    assert any(abs(line.get_xdata()[0] - 125.0) < 1e-9 for line in fig.axes[0].lines)


def test_event_info_is_consistent_with_the_mass_arrays(ditau_setup):
    position = 17
    for name in helpers.method_names(ditau_setup):
        info = helpers.event_info(ditau_setup, name, position)
        assert info["masses"]["corrected"] == pytest.approx(ditau_setup.masses[name][position], rel=1e-5)
        assert info["masses"]["GEN"] == pytest.approx(125.0, abs=0.5)  # 真值的 M(ττ) 就是 Higgs 質量
    rows = info["rows"]
    assert [(r["tau"], r["kind"]) for r in rows] == [(1, "REC"), (1, "corrected"), (1, "GEN"),
                                                    (2, "REC"), (2, "corrected"), (2, "GEN")]
    for r in rows:
        assert r["p"] == pytest.approx(math.sqrt(r["px"]**2 + r["py"]**2 + r["pz"]**2))


def test_event_without_correction_keeps_the_rec_momenta(ditau_setup):
    info = helpers.event_info(ditau_setup, "REC (no correction)", 3)
    rec, corrected = info["rows"][0], info["rows"][1]
    assert (rec["px"], rec["py"], rec["pz"]) == (corrected["px"], corrected["py"], corrected["pz"])
    assert info["masses"]["corrected"] == info["masses"]["REC"]


def test_event_correction_moves_the_mass_towards_125(ditau_setup):
    """E6 在 test 集的平均：修正後的 M(ττ) 離 125 GeV 比 REC 近。"""
    errors = {"REC": [], "corrected": []}
    for position in range(30):
        masses = helpers.event_info(ditau_setup, "E6 3-direction correction", position)["masses"]
        for key in errors:
            errors[key].append(abs(masses[key] - 125.0))
    assert np.mean(errors["corrected"]) < np.mean(errors["REC"])


# ---------------------------------------------------------------- jets（不需要 80,000 個噴流的部分）

def test_cached_model_keys_follow_the_files(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    (tmp_path / "task3_cache").mkdir()
    for key in ("M2", "M0", "M1L"):
        (tmp_path / "task3_cache" / f"{key}.pt").write_bytes(b"")
    assert helpers.cached_model_keys() == ["M0", "M2", "M1L"]


def test_model_title():
    assert helpers.model_title("M3") == "M3 Deeper CNN, 5 channels"


def test_random_test_position_has_the_requested_label():
    labels = np.array([0, 1, 1, 0, 0, 1, 0, 0])
    rng = np.random.default_rng(0)
    for label in (0, 1):
        positions = {helpers.random_test_position(labels, label, rng) for _ in range(50)}
        assert positions == set(np.where(labels == label)[0])


def test_threshold_summary_of_a_perfect_and_a_random_classifier():
    labels = np.array([1] * 500 + [0] * 500)
    perfect = np.r_[np.full(500, 0.9), np.full(500, 0.1)]
    wp = helpers.threshold_summary(labels, perfect, 0.5)
    assert (wp["signal_efficiency"], wp["background_efficiency"]) == (1.0, 0.0)
    assert wp["background_rejection"] == math.inf
    uniform = np.random.default_rng(0).uniform(size=len(labels))
    wp = helpers.threshold_summary(labels, uniform, 0.8)
    assert wp["signal_efficiency"] == pytest.approx(0.2, abs=0.06)
    assert wp["background_rejection"] == pytest.approx(1 / wp["background_efficiency"])


def test_roc_figure_legend_has_the_auc():
    labels = np.array([1] * 300 + [0] * 300)
    perfect = np.r_[np.full(300, 0.9), np.full(300, 0.1)]
    chance = np.random.default_rng(3).uniform(size=600)
    fig = helpers.roc_figure(labels, {"perfect": perfect, "chance": chance}, mark=("chance", 0.5))
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend[0] == "perfect (AUC = 1.0000)"
    assert legend[1].startswith("chance (AUC = 0.5")
    assert legend[2] == "working point"


def test_score_figure_draws_the_threshold():
    labels = np.array([1, 0] * 100)
    score = np.random.default_rng(4).uniform(size=200)
    fig = helpers.score_figure(labels, score, 0.37, "toy")
    positions = [line.get_xdata()[0] for line in fig.axes[0].lines]
    assert positions == [0.37]


def test_the_app_needs_these_result_files():
    """app 在執行時讀的檔案都在 results/ 裡（要 commit 進 repository）。"""
    folder = results_dir()
    for task in (1, 2, 3):
        assert (folder / helpers.RESULT_FILES[task][0]).exists()
    assert len(helpers.cached_model_keys()) == 9
    assert len(list((folder / "task2_cache").glob("E*.pt"))) == 7
