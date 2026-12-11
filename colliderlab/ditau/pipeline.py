"""Task 2 的完整流程：讀資料 → 訓練 E0–E6 → 分析 → 畫圖 → 存結果。

CLI（cli.py）只負責解析參數，真正的工作在這裡。步驟依序是：

    讀資料、切分            data.split_events
    對照組                  experiments.baseline_results
    跑實驗                  experiments.run_experiments（每個實驗跑完存訓練記錄和網路）
    完美回歸                analysis.perfect_regression
    bootstrap               analysis.bootstrap_widths
    輸入的比較              analysis.input_test（只有跑全部實驗時才做）
    E6 的方向               analysis.direction_report（要有 E6 才做）
    換 seed 再訓練          analysis.seed_test（跑全部實驗、沒有 --skip-seeds 時才做，約 15 分鐘）
    三張圖                  plots
    存結果                  results/task2_results.json
"""
from __future__ import annotations

from typing import Callable

from colliderlab.ditau import analysis, plots
from colliderlab.ditau.data import DitauData, load_columns, split_events, split_momenta
from colliderlab.ditau.experiments import log_line, run_experiments
from colliderlab.ditau.metrics import summarize
from colliderlab.ditau.trained import save_trained
from colliderlab.paths import partial_results, results_dir, save_json
from colliderlab.style import save_figure

LOG_NAME = "task2_training_log.txt"


def results_table(results: dict[str, dict]) -> list[str]:
    """各方法的結果表（test set；最後一欄是 validation 的 rms）。"""
    lines = [f"{'method':32s}{'mean':>8s}{'rms':>8s}{'rms/mean':>10s}{'σ68':>8s}{'τ-p rms':>9s}{'τ-p σ68':>9s}"
             f"{'val rms':>9s}"]
    for name, r in results.items():
        lines.append(f"{name:32s}{r['mean']:8.2f}{r['rms']:8.2f}{r['rel']:10.3f}{r['s68']:8.2f}"
                     f"{100 * r['p_rms']:8.1f}%{100 * r['p_s68']:8.1f}%{r['val_rms']:9.2f}")
    return lines


def bootstrap_table(masses: dict, width_ci: dict) -> list[str]:
    """bootstrap 的表：每個方法的 rms、σ68 和它們的 95% 區間。"""
    lines = [f"{'method':32s}{'rms':>7s}{'95% interval':>17s}{'σ68':>8s}{'95% interval':>17s}"]
    for name, m in masses.items():
        ci = width_ci[name]
        lines.append(f"{name:32s}{m.std():7.2f}{ci['rms'][0]:9.2f} – {ci['rms'][1]:<6.2f}"
                     f"{summarize(m)['s68']:8.2f}{ci['s68'][0]:9.2f} – {ci['s68'][1]:<6.2f}")
    return lines


def make_figures(outcome) -> list[str]:
    """畫三張圖並存檔，回傳檔名。"""
    import matplotlib.pyplot as plt

    figures = {}
    figures["task2_mass_comparison.png"] = plots.plot_mass_comparison(outcome.results, outcome.masses,
                                                                       outcome.fixed_scale[0])
    figures["task2_rms_bars.png"] = plots.plot_rms_bars(outcome.results)
    figures["task2_loss_curves.png"] = plots.plot_loss_curves(outcome.hists)
    for filename, fig in figures.items():
        save_figure(fig, filename)
        plt.close(fig)
    return list(figures)


def run_task2(experiments: list[str] | None = None, log: Callable[[str], None] = print,
              skip_seeds: bool = False) -> dict:
    """跑完整流程。experiments 是要跑的實驗代號（例如 ["E0", "E3"]），None 代表全部。

    只跑一部分實驗時，用到沒跑的實驗的分析會略過（輸入的比較、換 seed 再訓練；沒跑 E6 時還有 E6 的方向），
    所有輸出（JSON、圖、訓練記錄、cache）都寫進 results/partial/，檔名和完整執行一樣，
    不會動到 results/ 裡完整執行的檔案。
    skip_seeds=True 不做換 seed 再訓練，也算部分執行，一樣寫進 results/partial/。
    回傳存進 JSON 的那個 dict。
    """
    is_partial = bool(experiments) or skip_seeds
    with partial_results(is_partial):  # 在這個區塊裡 results_dir() 指到 results/ 或 results/partial/
        data = split_events(load_columns())
        parts = {part: split_momenta(data, part) for part in ("train", "val", "test")}
        sizes = {part: len(idx) for part, idx in data.index.items()}
        n_multi = int((data.group_size > 1).sum())
        log(f"{sizes} | {len(data.group_size):,} groups, {n_multi} with more than one event")

        log_path = results_dir() / LOG_NAME
        log_path.write_text("", encoding="utf-8")

        def on_done(name, result, trained):
            line = log_line(name, result)
            log(line)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            save_trained(name, trained)  # 存檔不用亂數，所以不會影響後面實驗的結果

        outcome = run_experiments(data, experiments, on_done)
        summary = analyse(data, parts, outcome, full=not experiments, log=log, seeds=not skip_seeds)
        for line in results_table(outcome.results):
            log(line)
        log("figures: " + ", ".join(make_figures(outcome)))
        log(f"saved {save_json('task2_results.json', summary)}")
        return summary


def analyse(data: DitauData, parts: dict, outcome, full: bool, log: Callable[[str], None],
            seeds: bool = True) -> dict:
    """實驗跑完之後的分析（完美回歸到換 seed 再訓練），回傳要存進 JSON 的 dict（鍵的順序和解答 notebook 一樣）。"""
    test = parts["test"]
    ceiling, ceiling_masses = analysis.perfect_regression(test)
    prior_only = analysis.no_network_prior(test)
    log(f"exact target, magnitude (E0-E5): rms {ceiling['ratio']['rms']:.2f}, σ68 {ceiling['ratio']['s68']:.2f} GeV")
    log(f"exact target, 3 directions (E6): rms {ceiling['local3d']['rms']:.2f}, σ68 {ceiling['local3d']['s68']:.2f} GeV")
    log(f"no network, x 125/M_vis:         rms {prior_only['rms']:.2f} GeV")
    analysis.add_ceiling(outcome.results, ceiling)

    boot_masses = dict(outcome.masses)  # 各方法的 M(ττ)，再加上兩種完美回歸
    boot_masses[analysis.EXACT_MAGNITUDE] = ceiling_masses["ratio"]
    boot_masses[analysis.EXACT_3DIR] = ceiling_masses["local3d"]
    boot = analysis.bootstrap_widths(boot_masses)
    width_ci = analysis.width_intervals(boot)
    for name, r in outcome.results.items():
        r["rms_ci"] = width_ci[name]["rms"]
        r["s68_ci"] = width_ci[name]["s68"]
    for line in bootstrap_table(boot_masses, width_ci):
        log(line)
    pairs = analysis.comparison_pairs(list(outcome.hists))
    paired = analysis.paired_differences(boot, boot_masses, pairs)

    inputs = {}
    if full:
        inputs = analysis.input_test(parts["train"], parts["val"], test, log)
    direction = {}
    for name in outcome.trained:
        if name.startswith("E6"):
            direction = analysis.direction_report(outcome.trained[name], outcome.masses, test)
    e0_seeds, seed_runs = [], {}
    if full and seeds:
        e0_seeds, seed_runs = analysis.seed_test(parts["train"], parts["val"], test, log)
    return dict(results=outcome.results, ceiling=ceiling, prior_only=prior_only, width_ci=width_ci,
                paired_diff=paired, n_boot=analysis.N_BOOT, input_test=inputs, e6_direction=direction,
                e0_seeds=e0_seeds, seed_runs=seed_runs,
                split={part: len(idx) for part, idx in data.index.items()},
                fixed_scale=list(outcome.fixed_scale),
                gen_groups=dict(n=int(len(data.group_size)), multi=int((data.group_size > 1).sum())))

