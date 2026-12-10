"""app 的非 UI 邏輯：讀結果檔、載入資料和模型、算表格、畫圖。這個檔案不 import streamlit，所以可以直接用 pytest 測試。

app 顯示的每個數字都從這裡呼叫三個分析子套件得到，沒有任何手寫的結果。
重的套件（torch、iminuit…）在函數裡才 import，讓不需要它們的頁面（例如總覽）開得快。

函數 -> 用途（依頁面）：

    總覽        read_results、headline_dimuon、headline_ditau、headline_jets
    dimuon      load_masses、load_pdg、REGIONS、fit_region、region_figure、region_peak_rows、
                fit_custom_peak、custom_figure、parameter_rows、fit_summary、signal_events、spectrum_figure
    ditau       DitauSetup、load_ditau_setup、method_names、short_label、mass_table、mass_figure、corrected_momenta、
                event_info
    jets        load_jets、cached_model_keys、model_title、cached_test_scores、test_labels、jet_scores_all、
                random_test_position、jet_particle_rows、jet_figure、roc_figure、score_figure、threshold_summary
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from colliderlab.paths import results_dir

# ---------------------------------------------------------------- 總覽：結果檔

# 工作編號 -> (結果檔名, 產生它的指令)
RESULT_FILES = {
    1: ("task1_results.json", "python -m colliderlab dimuon"),
    2: ("task2_results.json", "python -m colliderlab ditau"),
    3: ("task3_results.json", "python -m colliderlab jets"),
}


def read_results(task: int) -> tuple[dict | None, str]:
    """讀 results/task<N>_results.json。回傳 (內容, 產生它的指令)；檔案不存在時內容是 None。"""
    filename, command = RESULT_FILES[task]
    path = results_dir() / filename
    if not path.exists():
        return None, command
    with open(path, encoding="utf-8") as fh:
        return json.load(fh), command


def headline_dimuon(results: dict) -> list[dict]:
    """J/ψ 和 Z 的 fit 質量 m ± δm、PDG 質量和 pull = (m - m_PDG)/δm（直接取自 JSON 的 rows）。"""
    rows = []
    for r in results["rows"]:
        if r["key"] in ("jpsi", "z"):
            rows.append(dict(label=r["label"], fit_mass=r["fit_mass"], fit_mass_err=r["fit_mass_err"],
                             pdg_mass=r["pdg_mass"], pull=r["pull"]))
    return rows


def headline_ditau(results: dict) -> dict:
    """M(ττ) 的 rms：不修正，和網路實驗（E0–E6）裡 rms 最小的那一個。"""
    table = results["results"]
    trained = [name for name in table if name.startswith("E")]
    best = min(trained, key=lambda name: table[name]["rms"])
    return dict(rec_rms=table["REC (no correction)"]["rms"], best_name=best, best_rms=table[best]["rms"])


def headline_jets(results: dict) -> dict:
    """第一個分類器（M0，老師 notebook 的 CNN）和 validation AUC 最高的模型的 test AUC。"""
    table = results["results"]
    first = [name for name in table if name.startswith("M0")][0]
    best = results["best_by_validation"]
    return dict(first_name=first, first_auc=table[first]["auc"], best_name=best, best_auc=table[best]["auc"])


# ---------------------------------------------------------------- dimuon 頁

# 區間 -> (顯示名稱, 預設 fit 範圍 lo、hi [GeV], 預設格數, 範圍滑桿能選的最小和最大值)
# 預設值等於 colliderlab.dimuon.resonances 的預設參數（tests/test_app_helpers.py 會檢查）
REGIONS = {
    "omega_phi": ("ω(782) 與 φ(1020)", 0.62, 1.12, 100, 0.4, 1.4),
    "charmonium": ("J/ψ 與 ψ(2S)", 2.75, 4.05, 130, 2.4, 4.4),
    "upsilon": ("Υ(1S)、Υ(2S)、Υ(3S)", 8.6, 11.4, 140, 8.0, 12.0),
    "z": ("Z 玻色子", 80.0, 102.0, 44, 70.0, 110.0),
}
SHAPE_LABELS = {"gauss": "Gaussian", "voigt": "Voigt", "crystal_ball": "Crystal Ball"}


def load_masses() -> np.ndarray:
    """100,000 對 μ⁺μ⁻ 的 invariant mass [GeV]。"""
    from colliderlab.dimuon.data import load_dimuon

    return load_dimuon().mass


def load_pdg() -> tuple[dict, str]:
    """PDG 參考值 {粒子: {mass, mass_err, width, ...}} 和來源說明。"""
    from colliderlab.dimuon.pdg import load_reference

    return load_reference()


def _failure_message(error: Exception) -> str:
    """fit 失敗時顯示在畫面上的說明（BinnedFit.run 不收斂時丟的錯誤文字是 "fit did not converge"）。"""
    reason = "Minuit 沒有收斂" if str(error) == "fit did not converge" else str(error)
    return (f"fit 失敗（{reason}）。請把 fit 範圍放寬一點、讓範圍裡包含完整的峰，或改變格數、"
            "背景階數再試一次。")


_EMPTY_RANGE = "fit 範圍的寬度是 0（上下限一樣），裡面沒有資料可以 fit。請把兩個滑桿拉開一點。"


def fit_region(masses: np.ndarray, reference: dict, region: str, lo: float, hi: float, nbins: int):
    """用標準分析的模型 fit 一個區間。回傳 (BinnedFit, None)；fit 沒有收斂時回傳 (None, 說明文字)。"""
    if hi <= lo:
        return None, _EMPTY_RANGE
    from colliderlab.dimuon import resonances

    try:
        if region == "omega_phi":
            return resonances.omega_phi(masses, reference, lo, hi, nbins), None
        if region == "charmonium":
            return resonances.charmonium(masses, lo, hi, nbins), None
        if region == "upsilon":
            return resonances.upsilon(masses, lo, hi, nbins), None
        return resonances.z(masses, reference, lo, hi, nbins), None
    except Exception as error:  # 不收斂、範圍裡沒有資料…：畫面上顯示說明，不要讓使用者看到 traceback
        return None, _failure_message(error)


def _restore_style() -> None:
    """dimuon 的圖建好之後，把 matplotlib 的字級設回 style.py 的 15。

    dimuon 的畫圖函數會把字級設成 17（存圖檔用的大小），這個設定是整個程式共用的，
    而且 matplotlib 要到真的把圖畫出來時才去讀它。介面的四頁都在同一個程式裡，
    所以 17 留得越久，別的圖剛好在這段時間被畫出來的機會越大（字會變大、刻度擠在一起）。
    圖一建好就設回 15，介面裡每一頁的圖也就都是同一個字級。
    """
    from colliderlab.style import use_style

    use_style()


def region_figure(fit, region: str):
    """標準分析的 fit 圖（資料、fit、各成分和 pull），用 dimuon.figures 裡這個區間的標題和圖例。"""
    from colliderlab.dimuon.figures import FIT_PLOTS

    title, _filename, labels, options = FIT_PLOTS[region]
    figure = fit.plot(title, labels, **options)
    _restore_style()
    return figure


def region_peak_rows(fit, region: str, reference: dict) -> list[dict]:
    """這個區間每個峰一列：fit 質量 m ± δm、PDG 質量、差 m - m_PDG（都是 GeV），和 pull = 差/δm（沒有單位）。"""
    from colliderlab.dimuon.summary import PEAK_REGION

    rows = []
    for key, peak_region in PEAK_REGION.items():
        if peak_region != region:
            continue
        mass = fit.p[f"m_{key}"]
        err = fit.e[f"m_{key}"]
        diff = mass - reference[key]["mass"]
        if err > 0:
            pull = diff / err
        else:
            pull = float("nan")  # 誤差是 0（參數被固定）時 pull 沒有意義
        rows.append(dict(label=reference[key]["label"], fit_mass=mass, fit_err=err, pdg_mass=reference[key]["mass"],
                         diff=diff, pull=pull))
    return rows


def fit_summary(fit) -> dict:
    """Poisson deviance D、自由度 ndf 和 D/ndf（接近 1 表示 fit 得好）。"""
    ndf = fit.ndf
    return dict(deviance=float(fit.minuit.fval), ndf=int(ndf), per_ndf=float(fit.minuit.fval / ndf))


def fit_custom_peak(masses: np.ndarray, lo: float, hi: float, nbins: int, shape: str, bkg_order: int):
    """自訂的單峰 fit（dimuon.single_peak.fit_single_peak）。回傳 (BinnedFit, None) 或 (None, 說明文字)。"""
    from colliderlab.dimuon.single_peak import fit_single_peak

    if hi <= lo:
        return None, _EMPTY_RANGE
    try:
        return fit_single_peak(masses, lo, hi, nbins, shape, bkg_order), None
    except Exception as error:  # 同 fit_region
        return None, _failure_message(error)


def custom_figure(fit, shape: str):
    """自訂單峰 fit 的圖。"""
    labels = {"peak": f"Signal ({SHAPE_LABELS[shape]})", "bkg": "Background"}
    figure = fit.plot("Single-peak fit", labels)
    _restore_style()
    return figure


def parameter_rows(fit) -> list[dict]:
    """fit 的每個參數：名稱、值、誤差、是否被固定（停在限制上的參數會被固定，誤差是 0）。"""
    return [dict(name=p.name, value=float(p.value), error=float(p.error), fixed=bool(p.is_fixed))
            for p in fit.minuit.params]


def signal_events(fit) -> tuple[float, float] | None:
    """峰在 fit 範圍內的事件數和誤差（BinnedFit.signal_in_range）；算不出來時回傳 None。"""
    try:
        return fit.signal_in_range("peak")
    except Exception:  # covariance 不能用時，只是不顯示事件數
        return None


def spectrum_figure(masses: np.ndarray, reference: dict, lo: float, hi: float):
    """整個質量譜（log-log），把 [lo, hi] 的質量範圍塗上顏色。"""
    from colliderlab.dimuon.figures import plot_spectrum

    fig = plot_spectrum(masses, reference)
    fig.axes[0].axvspan(lo, hi, color="C1", alpha=0.3, label="selected window")
    fig.axes[0].legend(loc="upper right", fontsize=12)
    _restore_style()
    return fig


# ---------------------------------------------------------------- ditau 頁

@dataclass
class DitauSetup:
    """ditau 頁要用的全部東西：資料、test 集的動量、各方法的 M(ττ)、存好的網路。"""

    data: object              # DitauData
    test: object              # test 集的 Momenta
    fixed_scale: tuple        # 固定縮放的兩個係數
    masses: dict              # 方法名稱 -> test 集每個事件的 M(ττ) [GeV]
    models: dict              # 實驗名稱 -> TrainedModel


def load_ditau_setup() -> DitauSetup:
    """讀資料、切分、載入存好的網路（不訓練），算 test 集上每個方法的 M(ττ)。

    不修正和固定縮放用 experiments.baseline_results；E0–E6 用 load_trained。results/task2_cache/ 裡
    沒有的實驗就不列出來。
    """
    from colliderlab.ditau.data import load_columns, split_events, split_momenta
    from colliderlab.ditau.experiments import EXPERIMENTS, Outcome, baseline_results
    from colliderlab.ditau.trained import cache_path, load_trained

    data = split_events(load_columns())
    train = split_momenta(data, "train")
    val = split_momenta(data, "val")
    test = split_momenta(data, "test")
    outcome = Outcome()
    baseline_results(train, test, val, outcome)
    masses = dict(outcome.masses)
    models = {}
    for name in EXPERIMENTS:
        if cache_path(name).exists():  # 只列出有存檔的實驗
            models[name] = load_trained(name)
            masses[name] = models[name].mass(test.r1, test.rm1, test.r2, test.rm2)
    return DitauSetup(data, test, outcome.fixed_scale, masses, models)


def method_names(setup: DitauSetup) -> list[str]:
    """可以選的方法：不修正、固定縮放，和有存檔的 E0…E6。"""
    return list(setup.masses)


def short_label(name: str) -> str:
    """圖例用的短名稱："E3 physics features" -> "E3"；兩個對照組保持原名。"""
    return name.split(" ", 1)[0] if name.startswith("E") else name


def mass_table(setup: DitauSetup, names: list[str]) -> list[dict]:
    """每個方法在 test 集上的 M(ττ) 平均、rms 和 σ68 [GeV]（metrics.summarize）。"""
    from colliderlab.ditau.metrics import summarize

    rows = []
    for name in names:
        s = summarize(setup.masses[name])
        rows.append(dict(method=name, mean=s["mean"], rms=s["rms"], s68=s["s68"]))
    return rows


def mass_figure(setup: DitauSetup, names: list[str]):
    """選出的方法的 M(ττ) 直方圖（每格 2 GeV），虛線是 Higgs 質量 125 GeV。顏色依方法在清單裡的位置固定。"""
    import matplotlib.pyplot as plt

    from colliderlab.ditau.data import M_H
    from colliderlab.style import COLORS, use_style

    use_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bins = np.linspace(0, 250, 126)
    for name in names:
        i = method_names(setup).index(name)
        style = "-" if i < len(COLORS) else "--"   # 方法比顏色多時，多出來的用虛線，才分得出來
        ax.hist(setup.masses[name], bins=bins, histtype="step", lw=1.8, color=COLORS[i % len(COLORS)],
                ls=style, label=short_label(name))
    ax.axvline(M_H, color="gray", ls=":", lw=1.2, label=f"{M_H:.0f} GeV")
    ax.set_xlabel("Reconstructed M(ττ) [GeV]")
    ax.set_ylabel("Events / 2 GeV (test set)")
    ax.legend(fontsize=12, loc="upper left")
    return fig


def corrected_momenta(setup: DitauSetup, name: str, r1, rm1, r2, rm2) -> tuple[np.ndarray, np.ndarray]:
    """方法 name 修正後的兩顆 τ 動量。不修正 = REC；固定縮放 = REC × 係數；E0…E6 = 網路。"""
    if name == "REC (no correction)":
        return r1, r2
    if name == "Fixed scaling":
        return r1 * setup.fixed_scale[0], r2 * setup.fixed_scale[1]
    return setup.models[name].correct(r1, rm1, r2, rm2)


def event_info(setup: DitauSetup, name: str, position: int) -> dict:
    """test 集第 position 個事件：兩顆 τ 的 REC、修正後、GEN 動量，和三個 M(ττ)。

    回傳 {"rows": [每顆 τ 每種動量一列], "masses": {"REC": …, "corrected": …, "GEN": …}}。
    REC 和 GEN 的 M(ττ) 用資料裡各自的 τ 質量；修正後的用 PDG 的 τ 質量（和 metrics.tau_pair_mass 的預設一樣）。
    """
    from colliderlab.ditau.metrics import tau_pair_mass

    t = setup.test
    one = slice(position, position + 1)  # 用 slice 取，結果還是 (1, 3) 的 array，函數可以照常用
    r1 = t.r1[one]
    rm1 = t.rm1[one]
    r2 = t.r2[one]
    rm2 = t.rm2[one]
    g1 = t.g1[one]
    g2 = t.g2[one]
    c1, c2 = corrected_momenta(setup, name, r1, rm1, r2, rm2)
    event_id = setup.data.index["test"][position]  # 這個事件在整個資料檔裡的編號
    gm1 = setup.data.columns["gen_m1"][event_id:event_id + 1]
    gm2 = setup.data.columns["gen_m2"][event_id:event_id + 1]
    rows = []
    for tau, rec, corr, gen in ((1, r1, c1, g1), (2, r2, c2, g2)):
        for kind, p in (("REC", rec), ("corrected", corr), ("GEN", gen)):
            rows.append(dict(tau=tau, kind=kind, px=float(p[0, 0]), py=float(p[0, 1]), pz=float(p[0, 2]),
                             p=float(np.linalg.norm(p[0]))))
    rec_mass = float(tau_pair_mass(r1, r2, rm1, rm2)[0])
    gen_mass = float(tau_pair_mass(g1, g2, gm1, gm2)[0])
    if name == "REC (no correction)":
        corrected_mass = rec_mass  # 沒修正：和 REC 一樣（用資料裡的 τ 質量）
    else:
        corrected_mass = float(tau_pair_mass(c1, c2)[0])
    masses = dict(REC=rec_mass, GEN=gen_mass, corrected=corrected_mass)
    return dict(rows=rows, masses=masses)


# ---------------------------------------------------------------- jets 頁

def load_jets():
    """讀 80,000 個噴流、切分、建好所有模型的輸入（jets.pipeline.prepare，約 20 秒）。"""
    from colliderlab.jets.pipeline import prepare

    return prepare()


def cached_model_keys() -> list[str]:
    """results/task3_cache/ 裡有權重檔的模型短名稱（M0…M6、M0L、M1L）。"""
    from colliderlab.jets.registry import LONG_SPECS, MAIN_SPECS

    cache = results_dir() / "task3_cache"
    return [spec.key for spec in MAIN_SPECS + LONG_SPECS if (cache / f"{spec.key}.pt").exists()]


def model_title(key: str) -> str:
    """模型的完整名稱，例如 "M3" -> "M3 Deeper CNN, 5 channels"。"""
    from colliderlab.jets.registry import find_spec

    return find_spec(key).name


def cached_test_scores(key: str) -> np.ndarray:
    """模型 key 在 test 集每個噴流的分數（訓練時存的 M*_scores.npy，順序同 split.test）。"""
    return np.load(results_dir() / "task3_cache" / f"{key}_scores.npy")


def test_labels(prep) -> np.ndarray:
    """test 集每個噴流的真實標籤：1 = H→bb，0 = 輕夸克。"""
    return prep.data.labels[prep.split.test]


def jet_scores_all(prep, keys: list[str], jet_id: int) -> dict[str, float]:
    """每個模型對噴流 jet_id 的分數 p(H→bb)（用存好的權重現算，不訓練）。"""
    from colliderlab.jets.explore import score_jets

    scores = {}
    for key in keys:
        score = score_jets(key, np.array([jet_id]), prep.inputs)  # 只有一個噴流，回傳長度 1 的 array
        scores[key] = float(score[0])
    return scores


def random_test_position(labels: np.ndarray, label: int, rng: np.random.Generator) -> int:
    """從 test 集裡隨機挑一個標籤是 label 的噴流，回傳它在 test 集裡的位置。"""
    return int(rng.choice(np.where(labels == label)[0]))


def jet_particle_rows(prep, jet_id: int) -> list[dict]:
    """噴流的粒子表（pT 由大到小）：種類、pT 比例、Δη、Δφ、電荷。"""
    from colliderlab.jets.explore import jet_particles

    return jet_particles(prep.data, jet_id)


def jet_figure(prep, jet_id: int, channel: str, title: str):
    """噴流影像（jets.explore.jet_image + jets.plots.plot_jet）。"""
    from colliderlab.jets.explore import jet_image
    from colliderlab.jets.plots import plot_jet

    return plot_jet(jet_image(prep.data, jet_id, channel), title)


def roc_figure(labels: np.ndarray, scores: dict[str, np.ndarray], mark: tuple[str, float] | None = None):
    """所選模型的 ROC 曲線：左 = 背景效率 ε_q 對訊號效率 ε_s，右 = 背景排斥 1/ε_q（log）。

    圖例寫 AUC。mark = (模型名稱, threshold)：在那條曲線上標出這個 threshold 的 working point。
    """
    import matplotlib.pyplot as plt

    from colliderlab.jets.evaluate import auc_score, roc_points
    from colliderlab.jets.explore import working_point
    from colliderlab.style import use_style

    use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    for i, (key, score) in enumerate(scores.items()):
        fpr, tpr = roc_points(labels, score)
        label = f"{key} (AUC = {auc_score(labels, score):.4f})"
        left.plot(fpr, tpr, color=f"C{i}", lw=1.8, label=label)
        ok = fpr > 0
        right.plot(tpr[ok], 1 / fpr[ok], color=f"C{i}", lw=1.8, label=label)
    if mark is not None and mark[0] in scores:
        wp = working_point(scores[mark[0]], labels, mark[1])
        left.plot(wp["background_efficiency"], wp["signal_efficiency"], "ko", ms=9, label="working point")
        if wp["background_efficiency"] > 0:
            right.plot(wp["signal_efficiency"], wp["background_rejection"], "ko", ms=9)
    left.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1)
    left.set_xlabel("Background efficiency ε_q")
    left.set_ylabel("Signal efficiency ε_s")
    left.legend(fontsize=11, loc="lower right")
    right.set_yscale("log")
    right.set_xlabel("Signal efficiency ε_s")
    right.set_ylabel("Background rejection 1/ε_q")
    right.grid(alpha=0.3, which="both")
    return fig


def score_figure(labels: np.ndarray, score: np.ndarray, threshold: float, title: str):
    """兩個類別的分數分佈（test 集），垂直線是 threshold：分數大於它就判成 H→bb。"""
    import matplotlib.pyplot as plt

    from colliderlab.style import use_style

    use_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bins = np.linspace(0, 1, 51)
    ax.hist(score[labels == 1], bins=bins, histtype="step", lw=1.8, color="C1", label="H→bb (signal)")
    ax.hist(score[labels == 0], bins=bins, histtype="step", lw=1.8, color="C0", label="light quark (background)")
    ax.axvline(threshold, color="k", ls="--", lw=1.5, label=f"threshold = {threshold:.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("Score p(H→bb)")
    ax.set_ylabel("Jets / 0.02 (test set)")
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11, loc="upper center")
    return fig


def threshold_summary(labels: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """threshold 的 working point（jets.explore.working_point）：ε_s、ε_q 和背景排斥 1/ε_q（ε_q = 0 時是 inf）。"""
    from colliderlab.jets.explore import working_point

    return working_point(score, labels, threshold)
