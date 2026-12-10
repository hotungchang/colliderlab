"""命令列入口：`python -m colliderlab <子命令> [選項]`。

四個子命令（dimuon、ditau、jets、app）各自在子套件的 cli.py 裡用 register(subparsers) 加進來，
這裡把它們集合起來、解析參數、呼叫對應的函數。
"""
from __future__ import annotations

import argparse
import sys

from colliderlab.dimuon import cli as dimuon_cli
from colliderlab.ditau import cli as ditau_cli
from colliderlab.jets import cli as jets_cli
from colliderlab.app import cli as app_cli  # 這裡還不需要 streamlit，執行 app 子命令時才會用到


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m colliderlab",
        description="colliderlab：對撞機資料分析（dimuon 質量譜、H→ττ 質量回歸、H→bb jet 分類）")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="<子命令>")
    dimuon_cli.register(subparsers)
    ditau_cli.register(subparsers)
    jets_cli.register(subparsers)
    app_cli.register(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    # 中文 Windows 把輸出導到檔案或管線時（例如 > log.txt），stdout 是 cp950，
    # 印到 − 這種 cp950 沒有的字會直接當掉。改成印不出來的字用 ? 代替。
    # 在終端機直接執行時 stdout 是 UTF-8，什麼字都印得出來，所以沒有差別。
    if hasattr(sys.stdout, "reconfigure"):  # 在 Jupyter 裡 stdout 是另一種物件，沒有這個方法
        sys.stdout.reconfigure(errors="replace")

    import matplotlib

    matplotlib.use("Agg")  # 命令列只存圖檔，不開視窗
    args = build_parser().parse_args(argv)
    result = args.func(args)
    return int(result or 0)
