"""讓 `python -m colliderlab ...` 可以執行。"""
import sys

from colliderlab.cli import main

if __name__ == "__main__":
    sys.exit(main())
