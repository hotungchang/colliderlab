"""總覽頁：這個套件做什麼，以及三個分析各一個代表性的結果（數字讀自 results/task*_results.json）。"""
import sys
from pathlib import Path

# 單獨用 streamlit run 打開這一頁時，讓它找得到 colliderlab 套件：parents[3] 是 repo 最上層
# （pages/ → app/ → colliderlab/ → repo）。從 main.py 啟動時 main.py 已經加過，這行沒有作用。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st  # noqa: E402

from colliderlab.app import helpers  # noqa: E402

st.title("colliderlab：對撞機資料分析")
st.write(
    "這個套件用三組對撞機資料做三個分析：μ子對的 invariant mass 譜和峰的 fit（Task 1，CMS 實驗公開的真實資料）、"
    "用小型 neural network 修正 H→ττ 的質量重建（Task 2，模擬資料）、用 CNN 和 Particle Flow Network "
    "分辨 H→bb 和輕夸克的 jet（Task 3，模擬資料）。"
    "左邊的頁面可以自己改參數重跑，下面是三個分析的主要結果。")
st.caption("下面的數字都是直接讀 results/ 資料夾裡的 JSON 結果檔，不是寫死在程式裡。")


def show_missing(task: int, command: str) -> None:
    """結果檔不存在時，告訴使用者用哪個指令產生它。"""
    st.warning(f"找不到 results/task{task}_results.json。請在 repo 最上層執行：`{command}`")


st.subheader("Task 1：dimuon 質量譜")
results, command = helpers.read_results(1)
if results is None:
    show_missing(1, command)
else:
    rows = helpers.headline_dimuon(results)
    columns = st.columns(len(rows))
    for column, row in zip(columns, rows):
        column.metric(f"{row['label']} 的 fit 質量 [GeV]", f"{row['fit_mass']:.4f} ± {row['fit_mass_err']:.4f}")
        column.caption(f"PDG：{row['pdg_mass']:.4f} GeV；pull = {row['pull']:+.1f}")

st.subheader("Task 2：H→ττ 質量回歸")
results, command = helpers.read_results(2)
if results is None:
    show_missing(2, command)
else:
    head = helpers.headline_ditau(results)
    left, right = st.columns(2)
    left.metric("M(ττ) 的 rms：不修正 [GeV]", f"{head['rec_rms']:.1f}")
    right.metric(f"M(ττ) 的 rms：{head['best_name']} [GeV]", f"{head['best_rms']:.1f}")
    st.caption("rms 越小，重建出來的 Higgs 質量分佈越窄、越好。")

st.subheader("Task 3：H→bb jet 分類")
results, command = helpers.read_results(3)
if results is None:
    show_missing(3, command)
else:
    head = helpers.headline_jets(results)
    left, right = st.columns(2)
    left.metric(f"AUC：{head['first_name']}", f"{head['first_auc']:.4f}")
    right.metric(f"AUC：{head['best_name']}", f"{head['best_auc']:.4f}")
    st.caption("AUC = 隨機挑一個 H→bb 和一個輕夸克 jet，H→bb 的分數比較高的機率；1 是完美，0.5 是亂猜。")
