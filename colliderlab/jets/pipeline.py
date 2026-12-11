"""把整個分析串起來：讀資料 → 切分 → baseline → 訓練（或讀 cache）所有模型 → AUC 和誤差 → 結果表。

步驟的順序照解答 notebook：亂數是一路依序用下去的，順序換了，重訓出來的模型就和解答 notebook 的結果對不起來。

    1. prepare             資料、切分、整體特徵、影像、粒子表
    2. run_baselines       只用噴流質量、只用輕子的 AUC
    3. run_models          M0–M6，再來 M0L、M1L（「訓練更久」，不放進結果總表）
    4. bootstrap_errors    每個模型的 AUC 誤差（同一組重抽）
    5. compute_extras      其他要存的數字（老師的 notebook 的 AUC 公式、影像檢查、輕子比例…）
    6. results_dict        存成 task3_results.json 的內容

1–5 在 run() 裡依序呼叫；results_dict 由 cli.py 在存檔時呼叫。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from colliderlab.jets import evaluate as ev
from colliderlab.jets import images, particles, physics
from colliderlab.jets.data import JetData, Split, load_jet_data, split_jets
from colliderlab.jets.inputs import ModelInputs, build_model_inputs
from colliderlab.jets.registry import LONG_SPECS, MAIN_SPECS
from colliderlab.jets.train import TrainContext, fit
from colliderlab.paths import results_dir

JET_MASS_NAME = "Jet mass only"
LEPTON_NAME = "Lepton count + lepton pT"
M0_NAME = MAIN_SPECS[0].name


class TrainingLog:
    """把訓練過程印在螢幕上，同時寫進 results/task3_training_log.txt（建立時先清空）。

    有 __call__，所以建好的物件可以像函數一樣用：log("...")。
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.write_text("", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


@dataclass
class Prepared:
    """分析要用到的所有資料（只讀）。"""

    data: JetData
    split: Split
    features: np.ndarray      # (n_jets, 11) 噴流整體特徵
    inputs: ModelInputs
    pixels: images.PixelMap   # 每個粒子的像素；目前分析和 app 都沒有用到（影像在 inputs 裡已經建好）


@dataclass
class Analysis:
    """分析的結果：每個模型的 test 結果、分數、訓練曲線，和其他要存的數字。"""

    prepared: Prepared
    results: dict = field(default_factory=dict)       # 名稱 → {auc, acc, val_auc, ...}
    scores: dict = field(default_factory=dict)        # 名稱 → test 集的分數
    hist: dict = field(default_factory=dict)          # 名稱 → 訓練曲線（只有神經網路）
    longer: dict = field(default_factory=dict)        # M0L / M1L → {name, result, hist}
    longer_scores: dict = field(default_factory=dict)
    auc_err: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)        # 其他要存進 JSON 的數字


def copy_cache(full_dir: Path, keys: list) -> None:
    """只跑一部分模型時：把完整結果資料夾裡這些模型的 cache 複製到目前的 results_dir()/task3_cache。

    完整的 cache 只被讀，不會被改；副本讓 fit() 照平常的方式讀 cache，而不用重訓。
    """
    source = full_dir / "task3_cache"
    target = results_dir() / "task3_cache"
    target.mkdir(parents=True, exist_ok=True)
    for key in keys:
        for path in source.glob(f"{key}.*"):
            shutil.copy2(path, target / path.name)
        if (source / f"{key}_scores.npy").exists():
            shutil.copy2(source / f"{key}_scores.npy", target / f"{key}_scores.npy")


def prepare() -> Prepared:
    """讀資料，算切分、整體特徵、影像和粒子表（20 秒以內）。"""
    data = load_jet_data()
    split = split_jets(data.labels)
    features = physics.global_features(data)
    inputs = build_model_inputs(data, split, features)
    return Prepared(data, split, features, inputs, images.PixelMap(data))


def run_baselines(prep: Prepared, analysis: Analysis, log) -> None:
    """只用噴流質量、只用輕子（輕子個數，一樣多再比最硬輕子的 pT 比例）的 AUC。

    質量直接當分數不好（AUC 0.704）：H→bb 的質量是一個峰，輕夸克在峰的兩邊都有。
    所以分數改成離峰多遠 -|m - m0|，m0 = train 裡 H→bb 噴流質量的中位數。
    """
    labels = prep.data.labels
    split = prep.split
    y_test = labels[split.test]
    y_val = labels[split.val]
    mass = prep.features[:, physics.COL_JET_MASS]
    analysis.extras["jet_mass_raw_auc"] = float(roc_auc_score(y_test, mass[split.test]))
    m0 = float(np.median(mass[split.train][labels[split.train] == 1]))  # 只用 train 的 H→bb 噴流
    analysis.extras["jet_mass_center"] = m0
    # 每個噴流（全部 80,000 個）的分數，下面再挑出 validation 和 test 的
    all_jets = np.arange(prep.data.n_jets)
    baseline_scores = {JET_MASS_NAME: -np.abs(mass - m0),
                       LEPTON_NAME: physics.lepton_score(prep.features, all_jets)}
    for name, score in baseline_scores.items():
        val_auc = roc_auc_score(y_val, score[split.val])
        analysis.results[name] = ev.evaluate(y_test, score[split.test], val_auc)
        analysis.scores[name] = score[split.test]
        log(f"{name:40s} validation AUC {val_auc:.4f}")


def run_models(prep: Prepared, analysis: Analysis, log, keys: list | None, retrain: bool) -> None:
    """訓練（或讀 cache）選到的模型。keys = None 是 M0–M6 和 M0L、M1L 全部。"""
    ctx = TrainContext(prep.inputs, prep.data.labels, prep.split, results_dir() / "task3_cache", log)
    for spec in MAIN_SPECS:
        if keys is None or spec.key in keys:
            out = fit(spec, ctx, retrain)
            analysis.results[spec.name] = out.result
            analysis.scores[spec.name] = out.scores
            analysis.hist[spec.name] = out.hist
    for spec in LONG_SPECS:
        if keys is None or spec.key in keys:
            out = fit(spec, ctx, retrain)
            analysis.longer[spec.key] = dict(name=spec.name, result=out.result, hist=out.hist)  # 不放進總表
            analysis.longer_scores[spec.key] = out.scores


def bootstrap_errors(prep: Prepared, analysis: Analysis) -> None:
    """每個模型（含 M0L、M1L）的 AUC 95% 誤差；每個模型用同一組重抽。"""
    y_test = prep.data.labels[prep.split.test]
    boot_idx = ev.bootstrap_indices(len(y_test))
    all_scores = dict(analysis.scores)
    for t, s in analysis.longer_scores.items():
        all_scores[analysis.longer[t]["name"]] = s
    analysis.auc_err = {name: ev.auc_error95(y_test, s, boot_idx) for name, s in all_scores.items()}


def compute_extras(prep: Prepared, analysis: Analysis) -> None:
    """其他要存的數字：老師的 notebook 的錯誤 AUC 公式、影像檢查、train 的輕子比例、方框比例、被截斷的噴流比例。"""
    data, split, labels = prep.data, prep.split, prep.data.labels
    ex = analysis.extras
    ex["image_check_max_diff"] = float(images.image_check_max_diff(data, prep.inputs.img1))
    ex["lepton_fraction_train"] = physics.lepton_fraction(prep.features, labels, split.train)
    ex["image_box_fraction_train"] = images.box_fraction(data, labels, split.train)
    ex["truncated_fraction"] = float(np.mean(prep.features[:, physics.COL_N_PARTICLES] > particles.N_MAX))
    if M0_NAME in analysis.scores:
        ex["notebook_auc_formula_on_M0"] = ev.notebook_auc_formula(labels[split.test], analysis.scores[M0_NAME])


def best_by_validation(results: dict) -> str | None:
    """validation AUC 最高的神經網路（名稱以 M 開頭的）。"""
    networks = [n for n in results if n.startswith("M")]
    if not networks:
        return None
    return max(networks, key=lambda n: results[n]["val_auc"])


def run(keys: list | None = None, retrain: bool = False) -> Analysis:
    """完整分析。keys 是要跑的模型（例如 ["M0", "M2"]），None = 全部；retrain = True 不讀 cache。"""
    log = TrainingLog(results_dir() / "task3_training_log.txt")
    prep = prepare()
    analysis = Analysis(prep)
    run_baselines(prep, analysis, log)
    run_models(prep, analysis, log, keys, retrain)
    bootstrap_errors(prep, analysis)
    compute_extras(prep, analysis)
    return analysis


def results_dict(analysis: Analysis) -> dict:
    """task3_results.json 的內容（key 和解答 notebook 存的一樣）。"""
    prep = analysis.prepared
    ex = analysis.extras
    return dict(
        results=analysis.results,
        hist=analysis.hist,
        split={"train": len(prep.split.train), "val": len(prep.split.val), "test": len(prep.split.test)},
        notebook_auc_formula_on_M0=ex.get("notebook_auc_formula_on_M0"),
        image_check_max_diff=ex["image_check_max_diff"],
        global_features=physics.GLOBAL_NAMES,
        nmax=particles.N_MAX,
        truncated_fraction=ex["truncated_fraction"],
        longer_training=analysis.longer,
        best_by_validation=best_by_validation(analysis.results),
        auc_err95=analysis.auc_err,
        lepton_fraction_train=ex["lepton_fraction_train"],
        jet_mass_center=ex["jet_mass_center"],
        jet_mass_raw_auc=ex["jet_mass_raw_auc"],
        image_box_fraction_train=ex["image_box_fraction_train"],
    )


def summary_lines(analysis: Analysis) -> list[str]:
    """結果總表（test 集）：每個模型的 AUC、準確率、參數個數、epoch 數、訓練時間、validation AUC。"""
    lines = [f"{'model':42s}{'AUC':>8s}{'acc':>8s}{'params':>10s}{'epochs':>8s}{'time':>8s}{'val AUC':>9s}"]
    for name, r in analysis.results.items():
        lines.append(f"{name:42s}{r['auc']:8.4f}{r['acc']:8.4f}{r.get('params', 0):>10,}"
                     f"{r.get('epochs_run', ''):>8}{r.get('train_seconds', 0):>7.0f}s{r['val_auc']:9.4f}")
    best = best_by_validation(analysis.results)
    if best:
        lines.append(f"\nbest network by validation AUC: {best}")
    for name, err in analysis.auc_err.items():
        if name in analysis.results:
            auc = analysis.results[name]["auc"]
        else:  # M0L、M1L 不在總表裡，要到 longer 裡找
            for v in analysis.longer.values():
                if v["name"] == name:
                    auc = v["result"]["auc"]
        lines.append(f"{name:44s} AUC {auc:.4f} ± {err:.4f} (95%)")
    return lines
