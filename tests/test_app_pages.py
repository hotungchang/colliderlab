"""app 的頁面測試：用 streamlit.testing.v1.AppTest 在沒有瀏覽器的情況下執行每個頁面，改 widget，檢查畫面上的輸出。

每個測試都比對「畫面上的數字」和「結果 JSON 或快取的分數」：數字必須是套件算出來的。
第一次載入 80,000 個噴流要約 20 秒，所以 jets 頁的測試標成 slow（pytest -m slow）。
"""
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from streamlit.testing.v1 import AppTest  # noqa: E402

from colliderlab.app import helpers  # noqa: E402

PAGES = Path(__file__).resolve().parents[1] / "colliderlab" / "app" / "pages"


def open_page(name: str, timeout: int = 180) -> AppTest:
    """執行頁面 name（pages/ 裡的檔名），回傳跑完的 AppTest。"""
    at = AppTest.from_file(str(PAGES / name), default_timeout=timeout).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def result_file(task: int) -> dict:
    results, command = helpers.read_results(task)
    if results is None:
        pytest.skip(f"沒有 results/task{task}_results.json（{command}）")
    return results


# ---------------------------------------------------------------- 總覽

def test_overview_shows_the_headline_numbers_from_the_json():
    at = open_page("overview.py")
    shown = {m.label: m.value for m in at.metric}
    head2 = helpers.headline_ditau(result_file(2))
    assert shown[f"M(ττ) 的 rms：{head2['best_name']} [GeV]"] == f"{head2['best_rms']:.1f}"
    assert shown["M(ττ) 的 rms：不修正 [GeV]"] == f"{head2['rec_rms']:.1f}"
    head3 = helpers.headline_jets(result_file(3))
    assert shown[f"AUC：{head3['best_name']}"] == f"{head3['best_auc']:.4f}"
    z_row = helpers.headline_dimuon(result_file(1))[1]
    assert shown["Z boson 的 fit 質量 [GeV]"] == f"{z_row['fit_mass']:.4f} ± {z_row['fit_mass_err']:.4f}"


def test_overview_without_results_names_the_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    at = open_page("overview.py")
    warnings = [w.value for w in at.warning]
    assert len(warnings) == 3
    for command in ("colliderlab dimuon", "colliderlab ditau", "colliderlab jets"):
        assert any(command in w for w in warnings)
    assert not at.metric


# ---------------------------------------------------------------- dimuon

def test_dimuon_page_standard_analysis_changes_with_the_region():
    results = result_file(1)
    at = open_page("dimuon_page.py")
    table = at.dataframe[0].value
    assert list(table["粒子"]) == ["ω(782)", "φ(1020)"]
    phi_row = next(r for r in results["rows"] if r["key"] == "phi")
    assert table["fit 質量 [GeV]"][1] == pytest.approx(phi_row["fit_mass"], rel=1e-9)

    at.selectbox[0].select("z").run()
    assert not at.exception
    table = at.dataframe[0].value
    z_row = next(r for r in results["rows"] if r["key"] == "z")
    assert list(table["粒子"]) == ["Z boson"]
    assert table["fit 質量 [GeV]"][0] == pytest.approx(z_row["fit_mass"], rel=1e-9)
    assert table["pull"][0] == pytest.approx(z_row["pull"], rel=1e-9)
    deviance, ndf = results["fit_quality"]["z"]
    assert at.metric[0].value == f"{deviance:.1f} / {ndf}"


def test_dimuon_page_range_and_bins_change_the_fit():
    at = open_page("dimuon_page.py")
    at.selectbox[0].select("z").run()
    before = at.dataframe[0].value["fit 質量 [GeV]"][0]
    at.slider(key="range_z").set_value((82.0, 100.0)).run()
    at.slider(key="bins_z").set_value(36).run()
    assert not at.exception and not at.error
    after = at.dataframe[0].value["fit 質量 [GeV]"][0]
    assert after != before
    assert abs(after - before) < 0.3
    assert "/ 31" in at.metric[0].value  # 36 格 − 5 個自由參數（N、m、σ、兩個背景係數）


def test_dimuon_page_failed_fit_shows_a_message_not_a_traceback():
    at = open_page("dimuon_page.py")
    at.selectbox[0].select("upsilon").run()
    at.slider(key="range_upsilon").set_value((8.6, 9.0)).run()
    at.slider(key="bins_upsilon").set_value(20).run()
    assert not at.exception
    assert len(at.error) == 1 and "fit 失敗" in at.error[0].value


def test_dimuon_page_custom_fit_shapes():
    at = open_page("dimuon_page.py")
    at.radio[0].set_value("自訂單峰擬合").run()
    assert not at.exception
    names = list(at.dataframe[0].value["參數"])
    assert names[:4] == ["N", "m", "sigma", "width"]  # 預設是 Voigt
    assert 80 < at.dataframe[0].value["值"][1] < 100  # 預設範圍 80–102 GeV：峰在 Z 附近
    at.selectbox[0].select("crystal_ball").run()
    assert not at.exception
    assert list(at.dataframe[0].value["參數"])[:5] == ["N", "m", "sigma", "alpha", "n"]
    at.selectbox[0].select("gauss").run()
    assert list(at.dataframe[0].value["參數"])[:3] == ["N", "m", "sigma"]
    assert "b2" not in list(at.dataframe[0].value["參數"])  # 背景預設一階：b0、b1
    at.selectbox[1].select(2).run()
    assert "b2" in list(at.dataframe[0].value["參數"])


# ---------------------------------------------------------------- ditau

def test_ditau_page_table_equals_the_results_json():
    results = result_file(2)["results"]
    at = open_page("ditau_page.py")
    table = at.dataframe[0].value
    assert list(table["方法"]) == ["REC (no correction)", "Fixed scaling", "E6 3-direction correction"]
    for _, row in table.iterrows():
        expected = results[row["方法"]]
        assert row["平均 [GeV]"] == pytest.approx(expected["mean"], rel=1e-6)
        assert row["rms [GeV]"] == pytest.approx(expected["rms"], rel=1e-6)
        assert row["σ68 [GeV]"] == pytest.approx(expected["s68"], rel=1e-6)


def test_ditau_page_method_selection_changes_the_table():
    results = result_file(2)["results"]
    at = open_page("ditau_page.py")
    all_names = at.multiselect[0].options
    assert len(all_names) == 9
    at.multiselect[0].set_value([all_names[3], all_names[5]]).run()
    table = at.dataframe[0].value
    assert list(table["方法"]) == [all_names[3], all_names[5]]
    assert table["rms [GeV]"][1] == pytest.approx(results[all_names[5]]["rms"], rel=1e-6)
    at.multiselect[0].set_value([]).run()
    assert not at.exception and len(at.info) == 1


def test_ditau_page_event_view_follows_the_event_number_and_method():
    at = open_page("ditau_page.py")
    setup_masses = {m.label: m.value for m in at.metric}
    assert float(setup_masses["M(ττ)：GEN [GeV]"]) == pytest.approx(125.0, abs=0.5)
    at.number_input(key="event").set_value(1234).run()
    assert not at.exception
    from colliderlab.app import cache

    expected = helpers.event_info(cache.ditau_setup(), at.selectbox[0].value, 1234)["masses"]
    shown = {m.label: float(m.value) for m in at.metric}
    assert shown["M(ττ)：REC [GeV]"] == pytest.approx(expected["REC"], abs=0.05)
    assert shown["M(ττ)：GEN [GeV]"] == pytest.approx(expected["GEN"], abs=0.05)
    rows = at.dataframe[1].value
    assert len(rows) == 6 and list(rows["動量"][:3]) == ["REC", "corrected", "GEN"]
    at.selectbox[0].select("REC (no correction)").run()
    shown = {m.label: float(m.value) for m in at.metric}
    assert shown["M(ττ)：REC (no correction) 修正後 [GeV]"] == shown["M(ττ)：REC [GeV]"]


def test_ditau_page_random_button_changes_the_event():
    at = open_page("ditau_page.py")
    assert at.number_input(key="event").value == 0
    at.button[0].click().run()
    assert not at.exception
    assert at.number_input(key="event").value != 0


# ---------------------------------------------------------------- jets（要載入 80,000 個噴流）

@pytest.mark.slow
def test_jets_page_scores_equal_the_cached_test_scores():
    at = open_page("jets_page.py")
    keys = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M0L", "M1L"]
    for position in (0, 4321):
        at.number_input(key="jet").set_value(position).run()
        assert not at.exception
        shown = at.dataframe[1].value["分數 p(H→bb)"]
        for key, score in zip(keys, shown):
            assert score == pytest.approx(helpers.cached_test_scores(key)[position], abs=1e-5)


@pytest.mark.slow
def test_jets_page_random_buttons_pick_the_requested_class():
    from colliderlab.app import cache

    prep = cache.jets()
    labels = helpers.test_labels(prep)
    at = open_page("jets_page.py")
    for button, label in (("隨機 H→bb", 1), ("隨機 light-quark", 0)):
        next(b for b in at.button if b.label == button).click().run()
        assert not at.exception
        position = at.number_input(key="jet").value
        assert labels[position] == label
        text = " ".join(m.value for m in at.markdown)
        assert ("真實標籤：**H→bb**" if label == 1 else "真實標籤：**light quark**") in text
    jet_id = prep.split.test[position]
    assert len(at.dataframe[0].value) == len(helpers.jet_particle_rows(prep, int(jet_id)))


@pytest.mark.slow
def test_jets_page_threshold_changes_the_working_point():
    from colliderlab.app import cache
    from colliderlab.jets.evaluate import auc_score

    at = open_page("jets_page.py")
    labels = helpers.test_labels(cache.jets())
    model = at.selectbox[1].value
    scores = helpers.cached_test_scores(model)
    first = {m.label: m.value for m in at.metric}
    assert first["signal efficiency ε_s"] == f"{(scores[labels == 1] > 0.5).mean():.4f}"
    at.slider[0].set_value(0.9).run()
    assert not at.exception
    second = {m.label: m.value for m in at.metric}
    assert second["signal efficiency ε_s"] == f"{(scores[labels == 1] > 0.9).mean():.4f}"
    assert float(second["signal efficiency ε_s"]) < float(first["signal efficiency ε_s"])
    assert float(second["background efficiency ε_q"]) < float(first["background efficiency ε_q"])
    assert second["background rejection 1/ε_q"] != first["background rejection 1/ε_q"]
    assert auc_score(labels, scores) > 0.9  # 這個模型確實有分辨力


@pytest.mark.slow
def test_jets_page_roc_models_can_be_chosen():
    at = open_page("jets_page.py")
    at.multiselect[0].set_value(["M0", "M6"]).run()
    assert not at.exception
    assert at.selectbox[1].options == ["M0", "M6"]
    at.multiselect[0].set_value([]).run()
    assert not at.exception and len(at.info) == 1


# ---------------------------------------------------------------- 入口 main.py 和命令列

def test_main_navigation_lists_the_four_pages_and_opens_the_overview():
    at = AppTest.from_file(str(PAGES.parent / "main.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "colliderlab：對撞機資料分析"
    at.switch_page("pages/ditau_page.py").run()
    assert not at.exception
    assert at.title[0].value == "H→ττ 質量回歸"


def test_cli_registers_the_app_command_and_builds_the_streamlit_command(monkeypatch):
    import subprocess

    from colliderlab.cli import build_parser

    calls = []
    monkeypatch.setattr(subprocess, "call", lambda command, cwd: calls.append((command, cwd)) or 0)
    args = build_parser().parse_args(["app", "--port", "8123", "--headless"])
    assert args.func(args) == 0
    command, cwd = calls[0]
    assert command[1:4] == ["-m", "streamlit", "run"] and command[4].endswith("main.py")
    assert "8123" in command and "--server.headless" in command
    assert (Path(cwd) / "colliderlab" / "__init__.py").exists()  # 從 repo 最上層啟動
