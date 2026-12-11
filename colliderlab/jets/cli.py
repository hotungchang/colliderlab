"""命令列：`python -m colliderlab jets [--models M0 M2 ...] [--retrain]`。

預設跑全部模型：有 cache（results/task3_cache/）就直接讀（約 1 分鐘），沒有就訓練（全部重訓約 50 分鐘）；
再畫全部的圖、存 results/task3_results.json 和 results/task3_training_log.txt。

加了 --models（只跑一部分）時，所有輸出（圖、JSON、訓練記錄、cache）都寫到 results/partial/，
不動 results/ 裡完整執行的檔案；要用的模型如果在 results/task3_cache/ 已有 cache，會先複製過去再讀。
"""
from __future__ import annotations

import argparse
from typing import Any

MODEL_KEYS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M0L", "M1L"]


def register(subparsers: Any) -> None:
    """把 `jets` 子命令加進主程式。"""
    parser = subparsers.add_parser(
        "jets", help="Task 3：H→bb fat jet 和輕夸克 jet 的分類（讀 cache 約 1 分鐘；--retrain 約 50 分鐘）",
        description="Task 3：訓練（或讀 cache）CNN、MLP、Particle Flow Network，存 5 張圖和 "
                    "results/task3_results.json。讀 cache 約 1 分鐘；--retrain 全部重訓約 50 分鐘。")
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, metavar="M",
                        help=f"只跑這幾個模型（預設全部）：{' '.join(MODEL_KEYS)}；所有輸出寫到 results/partial/，"
                             "不動 results/ 裡完整執行的檔案")
    parser.add_argument("--retrain", action="store_true",
                        help="不讀 cache，從頭重新訓練，並覆蓋 results/task3_cache/ 裡的 cache（全部重訓約 50 分鐘）；"
                             "和 --models 一起用時，只覆蓋 results/partial/task3_cache/ 裡那幾個模型的 cache")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    """執行分析並存圖和結果。"""
    from colliderlab.jets import pipeline
    from colliderlab.paths import partial_results

    with partial_results(args.models is not None) as full_dir:
        if args.models is not None and not args.retrain:
            pipeline.copy_cache(full_dir, args.models)  # 完整的 cache 只讀，副本放進 partial/
        _run_and_save(args)
    return 0


def _run_and_save(args: argparse.Namespace) -> None:
    """跑分析、畫圖、存檔（results_dir() 已經指到正確的資料夾）。"""
    import matplotlib.pyplot as plt

    from colliderlab.jets import pipeline, plots
    from colliderlab.paths import save_json
    from colliderlab.style import save_figure

    analysis = pipeline.run(args.models, args.retrain)
    prep = analysis.prepared
    labels = prep.data.labels
    split = prep.split
    figures = {}  # 檔名 -> 圖
    figures["task3_global_features.png"] = plots.plot_global_features(prep.features, labels, split.train)
    figures["task3_average_images.png"] = plots.plot_average_images(prep.inputs.img1, prep.inputs.img5, labels,
                                                                    split.train)
    if "M0L" in analysis.longer and "M1L" in analysis.longer:  # 兩個「訓練更久」的模型都有跑才畫
        figures["task3_longer_training.png"] = plots.plot_longer_training(analysis.longer["M0L"]["hist"],
                                                                         analysis.longer["M1L"]["hist"])
    figures["task3_roc.png"] = plots.plot_roc(labels[split.test], analysis.scores, analysis.results)
    if analysis.hist:
        figures["task3_loss_curves.png"] = plots.plot_loss_curves(analysis.hist)
    for filename, fig in figures.items():
        save_figure(fig, filename)
        plt.close(fig)
    save_json("task3_results.json", pipeline.results_dict(analysis))
    print("\n".join(pipeline.summary_lines(analysis)))
    print("saved task3_results.json and", ", ".join(figures))
