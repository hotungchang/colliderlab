"""資料檔和結果檔的位置，以及讀寫它們的小函數。

資料夾的預設位置（都在 repo 最上層）：

    data/      四個 ROOT 資料檔
    results/   程式產生的圖（.png）和數字（.json）

想換位置時設定環境變數 COLLIDERLAB_DATA 或 COLLIDERLAB_RESULTS。

只跑一部分的指令（ditau --experiments、jets --models、dimuon --region）一律把所有輸出（圖、JSON、
訓練記錄、cache）寫到 results/partial/，不會動到完整執行留下的檔案（見 partial_results）。
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# 資料集名稱 → (檔名, ROOT 檔裡 TTree 的名字)
DATA_FILES = {
    "dimuon": ("task1_dimuon.root", "dimuon"),
    "ditau": ("task2_higgs_ditau.root", "ditau"),
    "fatjet_hbb": ("task3_fatjet_hbb.root", "fatjet_hbb"),
    "fatjet_q": ("task3_fatjet_q.root", "fatjet_q"),
}


def data_dir() -> Path:
    """資料檔所在的資料夾。"""
    return Path(os.environ.get("COLLIDERLAB_DATA", REPO_ROOT / "data"))


def results_dir() -> Path:
    """結果檔所在的資料夾；不存在就建立。"""
    path = Path(os.environ.get("COLLIDERLAB_RESULTS", REPO_ROOT / "results"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def partial_results(active: bool = True):
    """在這個 with 區塊裡，results_dir() 指向「結果資料夾/partial」，離開後換回來。

    只跑一部分的指令用它：所有輸出（圖、JSON、訓練記錄、cache）都寫進 partial/，
    完整執行寫的檔案完全不會被碰到。active = False 時什麼都不做。
    with 的值是原本（完整）的結果資料夾，需要時可以從那裡「讀」東西。
    """
    full = results_dir()
    if not active:
        yield full
        return
    old = os.environ.get("COLLIDERLAB_RESULTS")
    os.environ["COLLIDERLAB_RESULTS"] = str(full / "partial")
    try:
        yield full
    finally:
        if old is None:
            del os.environ["COLLIDERLAB_RESULTS"]
        else:
            os.environ["COLLIDERLAB_RESULTS"] = old


def data_file(name: str) -> Path:
    """回傳資料集 `name` 的檔案路徑；檔案不存在時說明該放在哪裡。"""
    filename, _ = DATA_FILES[name]
    path = data_dir() / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到資料檔 {filename}，請放在 {data_dir()} 資料夾")
    return path


def read_tree(name: str) -> dict[str, np.ndarray]:
    """讀資料集 `name` 的 TTree，回傳 {欄位名稱: NumPy array}。

    ROOT 檔是高能物理常用的格式；uproot 可以不裝 ROOT 就把它讀成 NumPy array。
    """
    import uproot  # 放在函數裡：不讀資料的指令（例如 --help）就不用等 uproot 載入

    _, tree = DATA_FILES[name]
    with uproot.open(data_file(name)) as file:
        return file[tree].arrays(library="np")


def save_json(filename: str, obj) -> Path:
    """把 `obj` 存成 results 資料夾裡的 JSON 檔，回傳路徑。"""
    path = results_dir() / filename
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    return path


def load_json(filename: str):
    """讀 results 資料夾裡的 JSON 檔。"""
    with open(results_dir() / filename, encoding="utf-8") as fh:
        return json.load(fh)
