"""`python -m colliderlab ditau` 子命令：訓練 E0–E6、分析、畫圖、存結果。

    python -m colliderlab ditau                       跑全部（含換 seed，約 25–35 分鐘），存三張圖、results/task2_results.json 和訓練記錄
    python -m colliderlab ditau --experiments E0 E3   只跑指定的實驗（所有輸出改存到 results/partial/）
    python -m colliderlab ditau --skip-seeds          不做換 seed 再訓練（約 10–13 分鐘，輸出也存到 results/partial/）
"""
from __future__ import annotations

import argparse
import sys


def register(subparsers) -> None:
    """在 colliderlab 的命令列加上 ditau 子命令。"""
    parser = subparsers.add_parser(
        "ditau", help="Task 2：H→ττ 質量回歸，訓練 E0–E6、bootstrap、圖和結果（全跑約 25 到 35 分鐘）",
        description="Task 2：訓練 E0–E6 七個回歸網路、做分析（包括換 random seed 再訓練），"
                    "存 3 張圖、results/task2_results.json 和訓練記錄。"
                    "全跑約 25 到 35 分鐘；加 --skip-seeds 約 10 到 13 分鐘。")
    parser.add_argument("--experiments", nargs="+", metavar="E", default=None,
                        help="只跑這些實驗（E0 到 E6），例如 E0 E3（這兩個約 1 分鐘）；圖、JSON、訓練記錄、cache "
                             "都寫到 results/partial/，不動 results/ 裡完整執行的檔案（預設：E0–E6 全部，並做完整分析）")
    parser.add_argument("--skip-seeds", action="store_true",
                        help="不做換 seed 再訓練（E0 八次、E1–E6 各兩次）；跑全部實驗時約 10 到 13 分鐘。"
                             "輸出一樣寫到 results/partial/")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    """子命令的主函數：先檢查實驗名稱，再跑 run_task2。"""
    if args.experiments:
        # 名稱打錯（例如 e0、E9）時，在讀資料、清空訓練記錄之前就停下。
        # 用 resolve_names 檢查，可用的名稱只寫在 experiments.EXPERIMENTS 一個地方。
        from colliderlab.ditau.experiments import resolve_names

        try:
            resolve_names(args.experiments)
        except ValueError as err:
            print(f"python -m colliderlab ditau: error: {err}", file=sys.stderr)
            return 2  # 和 argparse 參數錯誤時的結束碼一樣
    from colliderlab.ditau.pipeline import run_task2  # 放在函數裡：--help 不用等 torch 載入

    run_task2(args.experiments, log=lambda line: print(line, flush=True), skip_seeds=args.skip_seeds)
    return 0
