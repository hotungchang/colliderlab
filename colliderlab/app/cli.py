"""`python -m colliderlab app`：啟動互動網頁 app（Streamlit）。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def register(subparsers) -> None:
    """把 `app` 子命令加進 colliderlab 的命令列。"""
    parser = subparsers.add_parser("app", help="啟動互動網頁 app（Streamlit）",
                                   formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port", type=int, default=8501, help="網頁用的 port（預設 8501）")
    parser.add_argument("--headless", action="store_true", help="不要自動開瀏覽器（測試或遠端用）")
    parser.set_defaults(func=run)


def run(args) -> int:
    """用 `python -m streamlit run main.py` 開網頁，直到使用者按 Ctrl+C 結束。"""
    main_file = Path(__file__).resolve().parent / "main.py"
    command = [sys.executable, "-m", "streamlit", "run", str(main_file), "--server.port", str(args.port),
               "--server.showEmailPrompt", "false", "--browser.gatherUsageStats", "false",  # 第一次啟動不問 email
               "--client.toolbarMode", "minimal"]  # 收起右上角的 Deploy 按鈕
    if args.headless:
        command += ["--server.headless", "true"]
    # 從 repo 最上層開，這樣 import colliderlab 一定找得到
    try:
        return subprocess.call(command, cwd=main_file.parents[2])
    except KeyboardInterrupt:
        return 0
