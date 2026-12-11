"""`python -m colliderlab dimuon [--region …]`：Task 1 的命令列入口。

不加 --region（或 all）：做全部的 fit，存 7 張圖和 results/task1_results.json。
指定一個區間：只做那個 fit，存它的圖，並印出參數表；圖存到 results/partial/，不動 results/ 裡的完整結果。

這個檔案最上面只 import argparse 和 typing：numpy、matplotlib、iminuit 等比較慢的套件
放在函數裡面才 import，這樣 `python -m colliderlab --help` 不用等它們載入。
"""
from __future__ import annotations

import argparse
from typing import Any

REGIONS = ["omega_phi", "charmonium", "upsilon", "z", "all"]


def register(subparsers) -> None:
    """把 dimuon 子命令加進 colliderlab 的命令列。"""
    parser = subparsers.add_parser(
        "dimuon", help="Task 1：dimuon 質量譜、各峰的 fit、和 PDG 比較（約 20 秒）",
        description="Task 1：每個區間做 binned Poisson fit，存 7 張圖和 results/task1_results.json，"
                    "印出結果表。全部做完約 20 秒。")
    parser.add_argument("--region", choices=REGIONS, default="all",
                        help="只做一個區間（omega_phi、charmonium、upsilon、z，約 7 秒），圖存到 results/partial/；"
                             "預設 all 是全部")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    """子命令的主函數：讀資料和 PDG 值，然後做全部的 fit 或只做一個區間。"""
    from colliderlab.dimuon.data import load_dimuon
    from colliderlab.dimuon.pdg import load_reference
    from colliderlab.paths import partial_results

    # 只做一個區間時，with 裡面存的檔案都會跑到 results/partial/
    with partial_results(args.region != "all"):
        data = load_dimuon()
        reference, source = load_reference()
        print(f"muon pairs: {data.n_pairs}, all opposite-sign: {data.all_opposite_sign}")
        print(f"mass range: {data.mass.min():.3f} - {data.mass.max():.1f} GeV")
        print(source)
        if args.region == "all":
            _run_all(data.mass, reference, source)
        else:
            _run_region(args.region, data.mass, reference)
    return 0


def _save(figures: list[tuple[str, Any]]) -> None:
    """存圖並關掉（命令列不需要留著）。"""
    import matplotlib.pyplot as plt

    from colliderlab.style import save_figure

    for filename, fig in figures:
        print("saved", save_figure(fig, filename))
        plt.close(fig)


def _run_all(masses, reference: dict, source: str) -> None:
    """做全部的 fit，印出結果表，存 7 張圖和 task1_results.json。"""
    from colliderlab.dimuon import figures, summary
    from colliderlab.dimuon.pipeline import run_analysis

    analysis = run_analysis(masses, reference, source)
    for name, fit in analysis.fits.items():
        print(f"\n{name}: D/ndf = {fit.minuit.fval:.1f}/{fit.ndf}")
    print()
    print("\n".join(summary.table_lines(analysis.rows)))
    print()
    print("\n".join(summary.z_comparison_lines(analysis.rows, analysis.z_syst)))
    rel = summary.relative_to_pdg(analysis.rows, analysis.z_syst)
    to_save = figures.fit_figures(analysis.fits, analysis.single_cb)
    to_save.append(("task1_mass_offsets.png", figures.plot_mass_offsets(analysis.rows, rel)))
    to_save.append(("task1_spectrum.png", figures.plot_spectrum(masses, reference)))
    _save(to_save)
    print("saved", summary.save_results(analysis.results()))


def _run_region(region: str, masses, reference: dict) -> None:
    """只做一個區間的 fit，印出參數表，存那張圖。"""
    from colliderlab.dimuon import figures, resonances

    if region == "omega_phi":
        fit = resonances.omega_phi(masses, reference)
    elif region == "charmonium":
        fit = resonances.charmonium(masses)
    elif region == "upsilon":
        fit = resonances.upsilon(masses)
    else:
        fit = resonances.z(masses, reference)
    print(fit.minuit.params)
    print(f"D/ndf = {fit.minuit.fval:.1f}/{fit.ndf}")
    title, filename, labels, options = figures.FIT_PLOTS[region]
    _save([(filename, fit.plot(title, labels, **options))])
