"""H→ττ 質量回歸頁：比較各方法的 M(ττ) 分佈，和看單一事件。網路是存好的，這一頁不訓練。"""
import sys
from pathlib import Path

# 單獨用 streamlit run 打開這一頁時，讓它找得到 colliderlab 套件：parents[3] 是 repo 最上層
# （pages/ → app/ → colliderlab/ → repo）。從 main.py 啟動時 main.py 已經加過，這行沒有作用。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from colliderlab.app import cache, helpers  # noqa: E402
from colliderlab.ditau.experiments import NO_CORRECTION  # noqa: E402

st.title("H→ττ 質量回歸")
st.write("Higgs 衰變成兩個 τ，τ 又帶走微中子，偵測器重建的 τ 動量（REC）偏小，算出來的 M(ττ) 就偏離 125 GeV。"
         "回歸要從 REC 預測 GEN（模擬的真值），讓 M(ττ) 的分佈越窄越好。")

setup = cache.ditau_setup()
names = helpers.method_names(setup)
n_test = len(setup.test.r1)

st.header("M(ττ) 分佈")
default_methods = names[:2]  # 不修正、固定縮放
if len(names) > 2:
    default_methods.append(names[-1])  # 再加上最後一個網路實驗
chosen = st.multiselect("要疊在一起比較的方法", names, default=default_methods)
if chosen:
    figure = helpers.mass_figure(setup, chosen)
    st.pyplot(figure)
    plt.close(figure)
    table = pd.DataFrame(helpers.mass_table(setup, chosen)).rename(columns={
        "method": "方法", "mean": "平均 [GeV]", "rms": "rms [GeV]", "s68": "σ68 [GeV]"})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"test set 的 {n_test:,} 個事件。rms = 標準差（粒子物理習慣把對平均值的均方根偏差叫 rms）；"
               "σ68 = (84% 分位數 − 16% 分位數)/2，只看中間 68% 的事件。")
else:
    st.info("請至少選一個方法。")

st.header("一次看一個事件")
if "event" not in st.session_state:
    st.session_state["event"] = 0


def pick_random_event() -> None:
    st.session_state["event"] = int(np.random.default_rng().integers(n_test))


left, right = st.columns(2)
method = left.selectbox("方法", names, index=len(names) - 1)
right.button("隨機挑一個事件", on_click=pick_random_event)
position = right.number_input(f"事件編號（test set 的第幾個，0 到 {n_test - 1}）", 0, n_test - 1, key="event")

info = helpers.event_info(setup, method, int(position))
table = pd.DataFrame(info["rows"]).rename(columns={
    "tau": "τ", "kind": "動量", "px": "px [GeV]", "py": "py [GeV]", "pz": "pz [GeV]", "p": "|p| [GeV]"})
st.dataframe(table, hide_index=True, width="stretch")
a, b, c = st.columns(3)
a.metric("M(ττ)：REC [GeV]", f"{info['masses']['REC']:.1f}")
suffix = "" if method == NO_CORRECTION else " 修正後"  # 選「不修正」時沒有修正可言
b.metric(f"M(ττ)：{helpers.short_label(method)}{suffix} [GeV]", f"{info['masses']['corrected']:.1f}")
c.metric("M(ττ)：GEN [GeV]", f"{info['masses']['GEN']:.1f}")
st.caption("corrected = 所選方法修正後的 τ 動量。GEN 是模擬的真值，M(ττ) 應該接近 125 GeV。")
