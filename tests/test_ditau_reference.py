"""ditau 的回歸測試：重跑流程，和 tests/reference 裡驗證過的結果比對。要加 -m slow 才會跑。

比對規則：整數、字串要完全一樣；浮點數的相對誤差 ≤ 1e-9；只有 train_seconds（計時）不比。
結果存在暫時的資料夾（COLLIDERLAB_RESULTS），不會動到 results/。
"""
import json
import re

import numpy as np
import pytest

from conftest import REFERENCE_DIR

REL_TOL = 1e-9


def compare(reference, got, path="", worst=None):
    """遞迴比對兩個 JSON 結構，回傳最大的相對誤差；有不同就 raise AssertionError。"""
    worst = worst if worst is not None else [0.0]
    if isinstance(reference, dict):
        assert list(reference) == list(got), f"{path}: keys differ {list(reference)} vs {list(got)}"
        for key in reference:
            if key != "train_seconds":
                compare(reference[key], got[key], f"{path}/{key}", worst)
    elif isinstance(reference, list):
        assert len(reference) == len(got), f"{path}: length differs"
        for i, (a, b) in enumerate(zip(reference, got)):
            compare(a, b, f"{path}[{i}]", worst)
    elif isinstance(reference, float):
        rel = abs(got - reference) / max(abs(reference), 1e-300)
        worst[0] = max(worst[0], rel)
        assert rel <= REL_TOL, f"{path}: reference {reference!r}, got {got!r}"
    else:
        assert reference == got, f"{path}: reference {reference!r}, got {got!r}"
    return worst[0]


def strip_timing(line: str) -> str:
    """訓練記錄一行去掉最後的 "NN s]" 計時。"""
    return re.sub(r", \d+ s\]$", "]", line.strip())


def check_load_trained_matches_training(outcome, name, data):
    """load_trained 算出的 test M(ττ) 要和訓練完當下算出的完全一樣（逐位元）。"""
    from colliderlab.ditau.data import split_momenta
    from colliderlab.ditau.trained import load_trained

    test = split_momenta(data, "test")
    loaded = load_trained(name.split(" ", 1)[0])
    assert np.array_equal(outcome.masses[name], loaded.mass(test.r1, test.rm1, test.r2, test.rm2))


@pytest.mark.slow
def test_e0_alone_reproduces_reference(tmp_path, monkeypatch):
    """只跑 E0（約 30 秒）：指標和 reference 一樣，且存檔再讀回來的 M(ττ) 逐位元一樣。"""
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    from colliderlab.ditau.data import load_columns, split_events
    from colliderlab.ditau.experiments import run_experiments
    from colliderlab.ditau.trained import save_trained

    data = split_events(load_columns())
    outcome = run_experiments(data, ["E0"], on_done=lambda name, result, trained: save_trained(name, trained))
    reference = json.loads((REFERENCE_DIR / "task2_results.json").read_text(encoding="utf-8"))
    name = "E0 Baseline (notebook)"
    drop = ("ceiling_rms", "rms_ci", "s68_ci")  # 這三項要等完美回歸和 bootstrap 的分析才有
    for method in (name, "Fixed scaling"):
        expected = {k: v for k, v in reference["results"][method].items() if k not in drop}
        compare(expected, outcome.results[method])
    check_load_trained_matches_training(outcome, name, data)


@pytest.mark.slow
def test_e0_other_seed_reproduces_reference():
    """換 seed 再訓練裡 E0 用 seed 1 的那一次（約 35 秒），和 reference 的 e0_seeds[1] 一樣。"""
    from colliderlab.ditau.analysis import rerun
    from colliderlab.ditau.data import load_columns, split_events, split_momenta

    data = split_events(load_columns())
    train, val, test = (split_momenta(data, part) for part in ("train", "val", "test"))
    reference = json.loads((REFERENCE_DIR / "task2_results.json").read_text(encoding="utf-8"))
    compare(reference["e0_seeds"][1], rerun("E0 Baseline (notebook)", 1, train, val, test))


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """完整流程跑一次（含換 seed 再訓練，約 25 分鐘），回傳 (結果 dict, 結果資料夾)。"""
    import os

    folder = tmp_path_factory.mktemp("task2_results")
    os.environ["COLLIDERLAB_RESULTS"] = str(folder)
    try:
        from colliderlab.ditau.pipeline import run_task2

        summary = run_task2(None, log=lambda line: None)
    finally:
        del os.environ["COLLIDERLAB_RESULTS"]
    return summary, folder


@pytest.mark.slow
def test_full_run_reproduces_every_number_in_reference(full_run):
    summary, folder = full_run
    reference = json.loads((REFERENCE_DIR / "task2_results.json").read_text(encoding="utf-8"))
    saved = json.loads((folder / "task2_results.json").read_text(encoding="utf-8"))
    assert list(reference) == list(saved)
    worst = compare(reference, saved)
    print(f"largest relative deviation: {worst:.3e}")


@pytest.mark.slow
def test_full_run_training_log_matches_reference(full_run):
    _, folder = full_run
    expected = (REFERENCE_DIR / "task2_training_log.txt").read_text(encoding="utf-8").splitlines()
    got = (folder / "task2_training_log.txt").read_text(encoding="utf-8").splitlines()
    assert [strip_timing(x) for x in got] == [strip_timing(x) for x in expected]


@pytest.mark.slow
def test_full_run_writes_figures_and_model_cache(full_run):
    _, folder = full_run
    for name in ("task2_mass_comparison.png", "task2_rms_bars.png", "task2_loss_curves.png"):
        assert (folder / name).stat().st_size > 10_000
    assert sorted(p.name for p in (folder / "task2_cache").glob("*.pt")) == [f"E{i}.pt" for i in range(7)]


@pytest.mark.slow
def test_loaded_models_give_the_masses_stored_in_the_results(full_run):
    """用存檔的網路（不重新訓練）算 test 的 M(ττ)，rms 要和結果檔裡的一樣。"""
    import os

    summary, folder = full_run
    os.environ["COLLIDERLAB_RESULTS"] = str(folder)
    try:
        from colliderlab.ditau.data import load_columns, split_events, split_momenta
        from colliderlab.ditau.trained import load_trained

        test = split_momenta(split_events(load_columns()), "test")
        for short in ("E3", "E6"):
            mass = load_trained(short).mass(test.r1, test.rm1, test.r2, test.rm2)
            name = next(n for n in summary["results"] if n.startswith(short))
            assert float(mass.std()) == summary["results"][name]["rms"]
    finally:
        del os.environ["COLLIDERLAB_RESULTS"]
