"""實驗做完之後的分析：這些網路的進步有多可信？

這個樣本的 M(ττ) 全是 125 GeV，網路有可能只是學到這個數字，所以要另外看：

    perfect_regression  完美回歸：網路把目標猜得完全正確時，M(ττ) 會多窄（完美回歸的 rms）
    no_network_prior    不用網路的對照：兩顆 τ 都乘 125 GeV / M_vis
    bootstrap_widths    bootstrap：從 test 重抽 1000 次，算 rms 和 σ68 的 95% 區間
    paired_differences  配對的差：網路和完美回歸的差（用同一組重抽），區間不含 0 才算真的比較窄
    input_test          輸入的比較：E3 的進步來自哪個輸入（換四種輸入、各訓練兩個 seed）
    direction_report    E6 的方向：E6 有沒有修正方向（τ 方向的改變量、分成「方向量錯」和其餘事件）
    seed_test           換 seed 再訓練：換 random seed（E0 換 8 個 seed，E1–E6 各換 2 個），看 rms 隨 seed 動多少

函數名稱裡的 test（input_test、seed_test）是「檢驗」的意思，不是 test set；
input_test 也是 task2_results.json 裡的鍵名。
"""
from __future__ import annotations

import time

import numpy as np
import torch

from colliderlab.ditau.data import M_H, SEED, Momenta
from colliderlab.ditau.experiments import EXPERIMENTS, SMALL, train_experiment
from colliderlab.ditau.features import decode, features, targets
from colliderlab.ditau.metrics import summarize, tau_pair_mass, tau_resolution
from colliderlab.ditau.model import MLP, predict
from colliderlab.ditau.train import train
from colliderlab.ditau.trained import TrainedModel, short_name

N_BOOT = 1000
EXACT_MAGNITUDE = "exact target (magnitude)"
EXACT_3DIR = "exact target (3 directions)"


# ---------- 完美回歸 ----------

def perfect_regression(test: Momenta) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """網路完全猜對目標時，test 的 M(ττ)：用 GEN 算出真正的目標，再照網路的方式 decode 回動量。

    E0–E5 的目標只修大小，方向還是 REC 的，剩下的寬度來自方向的誤差。
    E6 的目標含訓練時的限制（角度 ±0.1、沿 τ 的分量不低於 |p_gen| 的 10%），
    剩下的寬度幾乎都來自那約 2.3% 被限制的事件（test 的比例；train 是 2.5%）。
    回傳 ({"ratio"/"local3d"/"log": 摘要}, {"ratio"/"local3d": M(ττ)})。
    """
    masses = {}
    ceiling = {}
    for targ in ("ratio", "local3d"):
        t = targets(test.r1, test.r2, test.g1, test.g2, targ)
        p1, p2 = decode(t, test.r1, test.r2, targ)
        masses[targ] = tau_pair_mass(p1, p2)
        ceiling[targ] = summarize(masses[targ])
    ceiling["log"] = ceiling["ratio"]  # log 目標 decode 之後是同一組動量
    return ceiling, masses


def no_network_prior(test: Momenta) -> dict[str, float]:
    """不用網路，每個事件兩顆 τ 都乘 c = 125 GeV / M_vis，M(ττ) 就剛好是 125 GeV（rms 幾乎是 0）。

    M 對動量近似是一次齊次的（動量乘 c，M 也大約乘 c；τ 質量比動量小很多，可以忽略），
    所以這個作法只是把「樣本質量全是 125」直接用上。
    """
    c = M_H / tau_pair_mass(test.r1, test.r2)  # M_vis 用 PDG 的 τ 質量算（和解答 notebook 一樣）
    return summarize(tau_pair_mass(test.r1 * c[:, None], test.r2 * c[:, None]))


def add_ceiling(results: dict[str, dict], ceiling: dict[str, dict]) -> None:
    """把完美回歸的 rms 寫進每個有網路目標的實驗結果（鍵 "ceiling_rms"）。"""
    for r in results.values():
        if "target" in r:
            r["ceiling_rms"] = ceiling[r["target"]]["rms"]


# ---------- bootstrap ----------

def bootstrap_widths(masses: dict[str, np.ndarray], n_boot: int = N_BOOT, seed: int = 0) -> dict[str, np.ndarray]:
    """bootstrap：從 test 的 N 個事件重抽 N 個（可以重複抽），每次算 (rms, σ68)。

    所有方法用同一組重抽（配對），所以兩個方法的差可以直接比較。回傳 {名稱: 形狀 (n_boot, 2) 的 array}。
    重抽的單位是事件；test 裡約 2% 的事件和別的事件共用同一組 GEN（見 data.py），這個相關性沒有考慮，影響很小。
    """
    rng = np.random.default_rng(seed)
    n_events = len(list(masses.values())[0])  # 每個方法的事件數都一樣（同一份 test）
    boot = {name: np.empty((n_boot, 2)) for name in masses}  # 欄位：rms、σ68
    for b in range(n_boot):
        i = rng.integers(0, n_events, n_events)  # 這一次重抽到的事件編號
        for name, m in masses.items():
            resampled = m[i]
            q16, q84 = np.quantile(resampled, [0.16, 0.84])
            boot[name][b, 0] = resampled.std()
            boot[name][b, 1] = (q84 - q16) / 2
    return boot


def interval(x: np.ndarray) -> list[float]:
    """95% 區間：2.5% 和 97.5% 百分位數。"""
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def width_intervals(boot: dict[str, np.ndarray]) -> dict[str, dict]:
    """每個方法的 rms 和 σ68 的 95% 區間。"""
    out = {}
    for name, b in boot.items():
        out[name] = dict(rms=interval(b[:, 0]), s68=interval(b[:, 1]))
    return out


def _pair_label(name: str) -> str:
    """結果檔裡配對差的名字：實驗寫代號（"E3"），完美回歸寫全名。"""
    if name.startswith("E"):
        return short_name(name)
    return name


def paired_differences(boot: dict[str, np.ndarray], masses: dict[str, np.ndarray],
                       pairs: list[tuple[str, str]]) -> dict[str, dict]:
    """每一對 (網路 a, 完美回歸 b)：寬度的差（a - b）和用同一組重抽算出的 95% 區間。"""
    diff = {}
    for a, b in pairs:
        d = boot[a] - boot[b]  # 每次重抽的差
        rms_diff = float(masses[a].std() - masses[b].std())
        s68_diff = float(summarize(masses[a])["s68"] - summarize(masses[b])["s68"])
        key = f"{_pair_label(a)} - {_pair_label(b)}"
        diff[key] = dict(rms=rms_diff, rms_ci=interval(d[:, 0]), s68=s68_diff, s68_ci=interval(d[:, 1]))
    return diff


def comparison_pairs(experiment_names: list[str]) -> list[tuple[str, str]]:
    """要和完美回歸比的 (網路, 完美回歸)：E3、E4、E5 對 exact target (magnitude)，E6 對 (3 directions)。"""
    by_short = {short_name(n): n for n in experiment_names}
    wanted = [("E3", EXACT_MAGNITUDE), ("E4", EXACT_MAGNITUDE), ("E5", EXACT_MAGNITUDE), ("E6", EXACT_3DIR)]
    return [(by_short[e], exact) for e, exact in wanted if e in by_short]


# ---------- 輸入的比較：E3 的進步來自哪個輸入 ----------

def features_test(p1: np.ndarray, m1: np.ndarray, p2: np.ndarray, m2: np.ndarray, kind: str) -> np.ndarray:
    """輸入比較用的四種輸入。"raw8+mvis"：E2 的輸入加一個 log M_vis；"phys-mvis"：E3 的輸入拿掉 log M_vis（第 11 欄）。

    名稱裡的 test 是「檢驗」，這不是 pytest 的測試函數。
    """
    if kind == "raw8+mvis":
        log_mvis = np.log(tau_pair_mass(p1, p2, m1, m2))
        return np.hstack([features(p1, m1, p2, m2, "raw8"), log_mvis[:, None]])
    if kind == "phys-mvis":
        return np.delete(features(p1, m1, p2, m2, "phys"), 10, axis=1)
    return features(p1, m1, p2, m2, kind)


def _input_data(mom: Momenta, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """一份事件 → (輸入 kind, 目標 ratio)。"""
    x = features_test(mom.r1, mom.rm1, mom.r2, mom.rm2, kind)
    y = targets(mom.r1, mom.r2, mom.g1, mom.g2, "ratio")
    return x, y


def run_inputs(kind: str, seed: int, train_mom: Momenta, val_mom: Momenta, test: Momenta) -> dict[str, float]:
    """用 E2、E3 一樣的小網路（目標 ratio），換成輸入 kind、torch seed 設成 seed，訓練一次並在 test 上量寬度。

    標準化和訓練的寫法和 experiments.train_experiment 一樣，但沒有合併：這裡的輸入種類只有這個分析用到。
    合併時如果亂數的使用順序變了，結果就和 tests/reference/ 對不起來。
    """
    torch.manual_seed(seed)
    xtr, ytr = _input_data(train_mom, kind)
    xva, yva = _input_data(val_mom, kind)
    xm = xtr.mean(0)
    xs = xtr.std(0)
    ym = ytr.mean(0)
    ys = ytr.std(0)
    model = MLP(xtr.shape[1], list(SMALL["hidden"]), 2, SMALL["act"])
    model, _ = train(model, (xtr - xm) / xs, (ytr - ym) / ys, (xva - xm) / xs, (yva - ym) / ys,
                     epochs=SMALL["epochs"], batch=SMALL["batch"], lr=SMALL["lr"])
    x_test = features_test(test.r1, test.rm1, test.r2, test.rm2, kind)
    pred = predict(model, (x_test - xm) / xs) * ys + ym
    pc1, pc2 = decode(pred, test.r1, test.r2, "ratio")
    result = summarize(tau_pair_mass(pc1, pc2))
    result.update(tau_resolution(pc1, pc2, test.g1, test.g2))
    return result


INPUT_KINDS = [("raw8", "E2 inputs"), ("raw8+mvis", "E2 inputs + log M_vis"),
               ("phys-mvis", "E3 inputs without log M_vis"), ("phys", "E3 inputs")]


def input_test(train_mom: Momenta, val_mom: Momenta, test: Momenta, log=None) -> dict[str, list[dict]]:
    """四種輸入、各用兩個 seed（SEED 和 1）訓練一次。log 是接收進度文字的函數（可省略）。"""
    out = {}
    for kind, label in INPUT_KINDS:
        a = run_inputs(kind, SEED, train_mom, val_mom, test)
        b = run_inputs(kind, 1, train_mom, val_mom, test)
        out[label] = [a, b]
        if log:
            log(f"{label:30s}{a['rms']:7.2f}{b['rms']:6.2f}{a['s68']:8.2f}{b['s68']:6.2f}"
                f"{100 * a['p_s68']:9.1f}%{100 * b['p_s68']:5.1f}%")
    return out


# ---------- E6 有沒有修正方向 ----------

def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """兩個向量的夾角 θ = arccos(a·b / (|a||b|))，單位 rad；a、b 形狀 (N, 3)。"""
    c = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.arccos(np.clip(c, -1, 1))


def direction_report(e6: TrainedModel, masses: dict[str, np.ndarray], test: Momenta) -> dict:
    """E6 的網路把 τ 的方向轉了多少？把方向改回 REC、只留 E6 修的大小，M(ττ) 會不會變？

    另外把 test 分成「方向量錯」（有一顆 REC τ 和 GEN 差超過 0.1 rad）和其餘事件，分開看 E5 和 E6（masses 裡有的）。
    """
    pc1, pc2 = e6.correct(test.r1, test.rm1, test.r2, test.rm2)
    turn = np.concatenate([angle(test.r1, pc1), angle(test.r2, pc2)])  # 網路把 τ 轉了多少
    off_rec = np.concatenate([angle(test.r1, test.g1), angle(test.r2, test.g2)])  # REC 和 GEN 的夾角
    off_e6 = np.concatenate([angle(pc1, test.g1), angle(pc2, test.g2)])
    # 方向改回 REC，大小用 E6 修過的
    rec1 = test.r1 * (np.linalg.norm(pc1, axis=1) / np.linalg.norm(test.r1, axis=1))[:, None]
    rec2 = test.r2 * (np.linalg.norm(pc2, axis=1) / np.linalg.norm(test.r2, axis=1))[:, None]
    m_rec_dir = tau_pair_mass(rec1, rec2)
    bad = (angle(test.r1, test.g1) > 0.1) | (angle(test.r2, test.g2) > 0.1)  # 方向量錯的事件
    report = dict(turn_median=float(np.median(turn)), rec_gen_median=float(np.median(off_rec)),
                  closer=float(np.mean(off_e6 < off_rec)), rec_direction=summarize(m_rec_dir),
                  n_bad=int(bad.sum()), bad_fraction=float(bad.mean()), by_event={})
    by_short = {short_name(n): n for n in masses}
    for k in ("E5", "E6"):
        if k not in by_short:
            continue
        m = masses[by_short[k]]
        report["by_event"][k] = dict(all_rms=float(m.std()), good_rms=float(m[~bad].std()),
                                     good_s68=summarize(m[~bad])["s68"], bad_rms=float(m[bad].std()),
                                     n_above_200=int(np.sum(m > 200)), n_above_200_bad=int(np.sum((m > 200) & bad)))
    return report


# ---------- 換 random seed 再訓練 ----------

def rerun(name: str, seed: int, train_mom: Momenta, val_mom: Momenta, test: Momenta) -> dict:
    """和主要那次（seed 是 SEED，2026）一樣的設定，只換 torch 的 seed，訓練一次，回傳 test 的 mean、rms、σ68。不存網路。"""
    trained, _ = train_experiment(EXPERIMENTS[name], train_mom, val_mom, seed)
    s = summarize(trained.mass(test.r1, test.rm1, test.r2, test.rm2))
    return dict(seed=seed, mean=s["mean"], rms=s["rms"], s68=s["s68"])


def seed_test(train_mom: Momenta, val_mom: Momenta, test: Momenta, log=None) -> tuple[list[dict], dict]:
    """E0 用 seed 0–7，E1–E6 用 seed 0 和 1，各訓練一次。回傳 (e0_seeds, seed_runs)。

    解答 notebook 裡 E0 是先做資料再設 seed，E1–E6 是先設 seed 再做資料；這裡都先設 seed。
    做資料不用亂數，所以兩種順序的結果一樣。
    """
    names = list(EXPERIMENTS)
    e0_name = names[0]
    others = names[1:]  # E1–E6
    e0_seeds = []
    for seed in range(8):
        r = rerun(e0_name, seed, train_mom, val_mom, test)
        e0_seeds.append(r)
        if log:
            log(f"seed {seed}: mean {r['mean']:6.2f}  rms {r['rms']:5.2f}  σ68 {r['s68']:5.2f}")
    seed_runs = {}
    for name in others:
        seed_runs[name] = []
        for seed in (0, 1):
            t0 = time.time()
            r = rerun(name, seed, train_mom, val_mom, test)
            seed_runs[name].append(r)
            if log:
                log(f"{short_name(name)} seed {seed}: mean {r['mean']:6.2f}  rms {r['rms']:5.2f}  σ68 {r['s68']:5.2f}  "
                    f"[{time.time() - t0:.0f} s]")
    return e0_seeds, seed_runs
