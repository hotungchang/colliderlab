"""`python -m colliderlab ditau` 子命令：訓練 E0–E6、分析、畫圖、存結果。

    python -m colliderlab ditau                       跑全部（含換 seed，約 25–35 分鐘），存三張圖、results/task2_results.json 和訓練記錄
    python -m colliderlab ditau --experiments E0 E3   只跑指定的實驗（所有輸出改存到 results/partial/）
    python -m colliderlab ditau --skip-seeds          不做換 seed 再訓練（省約 15 分鐘，輸出也存到 results/partial/）
"""
from __future__ import annotations

import argparse


def register(subparsers) -> None:
    """在 colliderlab 的命令列加上 ditau 子命令。"""
    parser = subparsers.add_parser("ditau", help="H→ττ 質量回歸：訓練 E0–E6、bootstrap、圖和結果")
    parser.add_argument("--experiments", nargs="+", metavar="E", default=None,
                        help="只跑這些實驗，例如 E0 E3；圖、JSON、訓練記錄、cache 都寫到 results/partial/，"
                             "不動 results/ 裡完整執行的檔案（預設：E0–E6 全部，並做完整分析）")
    parser.add_argument("--skip-seeds", action="store_true",
                        help="不做第 12 節的換 seed 再訓練（E0 八次、E1–E6 各兩次）；輸出一樣寫到 results/partial/")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from colliderlab.ditau.pipeline import run_task2  # 放在函數裡：--help 不用等 torch 載入

    run_task2(args.experiments, log=lambda line: print(line, flush=True), skip_seeds=args.skip_seeds)
    return 0
