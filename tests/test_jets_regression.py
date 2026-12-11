"""jets 子套件和 tests/reference 的比對：用 reference 的 cache 重跑整個分析，數字要一模一樣。

這些測試要讀真實資料（約 20 秒）、建 80,000 個噴流的影像和粒子表，所以標成 slow（`pytest -m slow`）。
"""
import json
import os
import shutil

import numpy as np
import pytest

from conftest import REFERENCE_DIR

pytestmark = pytest.mark.slow

REFERENCE_CACHE = REFERENCE_DIR / "task3_cache"
SCORED_MODELS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M0L", "M1L"]


@pytest.fixture(scope="module")
def analysis(tmp_path_factory):
    """在暫存的 results 資料夾裡放 reference 的 cache，跑完整分析（只讀 cache，不訓練）。"""
    from colliderlab.jets import pipeline

    results = tmp_path_factory.mktemp("results")
    shutil.copytree(REFERENCE_CACHE, results / "task3_cache")
    old = os.environ.get("COLLIDERLAB_RESULTS")
    os.environ["COLLIDERLAB_RESULTS"] = str(results)
    try:
        yield pipeline.run()
    finally:
        if old is None:
            del os.environ["COLLIDERLAB_RESULTS"]
        else:
            os.environ["COLLIDERLAB_RESULTS"] = old


def test_results_json_is_identical_to_reference(analysis):
    from colliderlab.jets import pipeline

    produced = json.dumps(pipeline.results_dict(analysis), indent=1, ensure_ascii=False)
    with open(REFERENCE_DIR / "task3_results.json", encoding="utf-8") as fh:
        assert produced == fh.read()


def test_split_sizes_and_labels(analysis):
    prep = analysis.prepared
    assert (len(prep.split.train), len(prep.split.val), len(prep.split.test)) == (56000, 12000, 12000)
    assert prep.data.n_jets == 80000 and prep.data.labels.sum() == 40000
    assert prep.inputs.img5.shape == (80000, 5, 32, 32) and prep.inputs.part.shape == (80000, 96, 13)


def test_fast_images_agree_with_original_function(analysis):
    """快速版影像和老師的 notebook 的 get_jet_image 的最大差（compute_extras 算的）等於上次記下的值，約 3e-8。"""
    assert analysis.extras["image_check_max_diff"] == pytest.approx(2.8648446281920315e-08, rel=1e-9)


def test_jet_mass_distance_to_peak_beats_raw_mass(analysis):
    # m0 在 H→bb 的峰（約 120 GeV），離峰多遠當分數比直接用質量好很多
    assert analysis.extras["jet_mass_center"] == pytest.approx(119.96, abs=0.01)
    assert analysis.extras["jet_mass_raw_auc"] == pytest.approx(0.7037, abs=1e-4)
    assert analysis.results["Jet mass only"]["auc"] == pytest.approx(0.8550, abs=1e-4)


@pytest.mark.parametrize("name", SCORED_MODELS)
def test_score_jets_reproduces_cached_scores_from_cached_weights(analysis, name):
    from colliderlab.jets.explore import score_jets

    prep = analysis.prepared
    scores = score_jets(name, prep.split.test, prep.inputs, cache_dir=REFERENCE_CACHE)
    assert np.array_equal(scores, np.load(REFERENCE_CACHE / f"{name}_scores.npy"))


def test_working_point_matches_roc_curve(analysis):
    from sklearn.metrics import roc_curve

    from colliderlab.jets.explore import working_point

    prep = analysis.prepared
    y_test = prep.data.labels[prep.split.test]
    scores = np.load(REFERENCE_CACHE / "M6_scores.npy")
    wp = working_point(scores, y_test, 0.9)
    # roc_curve 的點「分數 >= t」；t 取比 0.9 大的最小分數，就等於「分數 > 0.9」
    fpr, tpr, thresholds = roc_curve(y_test, scores)
    i = np.where(thresholds == scores[scores > 0.9].min())[0][0]
    assert wp["signal_efficiency"] == pytest.approx(tpr[i], abs=1e-12)
    assert wp["background_efficiency"] == pytest.approx(fpr[i], abs=1e-12)
    assert wp["background_rejection"] == pytest.approx(1 / fpr[i])
