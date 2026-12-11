"""H→bb jet 分類頁：看單一噴流和每個模型給它的分數，以及 ROC 和 threshold（working point）。"""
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

st.title("H→bb jet 分類")
st.write("每個 jet 是一堆粒子。模型看 jet 的影像（Δη、Δφ 平面上的 pT 分佈）或粒子表，給出分數 p(H→bb)：越接近 1 越像 H→bb。"
         "這一頁用存好的模型，不重新訓練。")

prep = cache.jets()
keys = helpers.cached_model_keys()
labels = helpers.test_labels(prep)
n_test = len(labels)
if not keys:
    st.error("results/task3_cache/ 裡沒有模型。請先執行 `python -m colliderlab jets`。")
    st.stop()

st.header("一次看一個 jet")
if "jet" not in st.session_state:
    st.session_state["jet"] = 0


def pick_random_jet(label: int) -> None:
    st.session_state["jet"] = helpers.random_test_position(labels, label, np.random.default_rng())


a, b, c = st.columns(3)
a.button("隨機 H→bb", on_click=pick_random_jet, args=(1,))
b.button("隨機 light-quark", on_click=pick_random_jet, args=(0,))
position = c.number_input(f"jet 編號（test set 的第幾個，0 到 {n_test - 1}）", 0, n_test - 1, key="jet")
jet_id = int(prep.split.test[int(position)])
truth = "H→bb" if labels[int(position)] == 1 else "light quark"
st.write(f"真實標籤：**{truth}**（所有 80,000 個 jet 裡的編號 {jet_id}）")

left, right = st.columns(2)
# 沒有列 charged multiplicity：那個 channel 的像素值是粒子個數（1、2、…），
# 而 plot_jet 的色階是 pT 比例（1e-5 到 0.3），畫出來每個有粒子的像素都會超過色階的上限。
channel = left.selectbox("影像的 channel", ["all", "charged hadrons", "photons", "neutral hadrons", "leptons"])
figure = helpers.jet_figure(prep, jet_id, channel, f"{truth}, channel: {channel}")
left.pyplot(figure)
plt.close(figure)
particles = pd.DataFrame(helpers.jet_particle_rows(prep, jet_id)).rename(columns={
    "type": "種類", "z": "pT 比例", "deta": "Δη", "dphi": "Δφ", "charge": "電荷"})
right.write(f"粒子表（{len(particles)} 個粒子，pT 由大到小）")
right.dataframe(particles, hide_index=True, width="stretch", height=380)

scores = helpers.jet_scores_all(prep, keys, jet_id)
score_table = pd.DataFrame({"模型": [helpers.model_title(k) for k in scores], "分數 p(H→bb)": list(scores.values())})
st.dataframe(score_table, hide_index=True, width="stretch")

st.header("ROC 與 threshold")
default_models = [k for k in keys if k in ("M0", "M2", "M4", "M6")]
if not default_models:  # 這四個都沒有 cache 時，預設選第一個有的
    default_models = keys[:1]
chosen = st.multiselect("要比較的模型", keys, default=default_models)
if chosen:
    model = st.selectbox("看 working point 的模型", chosen, index=len(chosen) - 1)
    threshold = st.slider("threshold（分數大於它就判成 H→bb）", 0.0, 1.0, 0.5, 0.01)
    all_scores = {k: helpers.cached_test_scores(k) for k in chosen}
    figure = helpers.roc_figure(labels, all_scores, mark=(model, threshold))
    st.pyplot(figure)
    plt.close(figure)
    wp = helpers.threshold_summary(labels, all_scores[model], threshold)
    x, y, z = st.columns(3)
    x.metric("signal efficiency ε_s", f"{wp['signal_efficiency']:.4f}")
    y.metric("background efficiency ε_q", f"{wp['background_efficiency']:.4f}")
    if wp["background_rejection"] == float("inf"):
        rejection_text = "∞"  # 沒有任何背景通過 threshold
    else:
        rejection_text = f"{wp['background_rejection']:.1f}"
    z.metric("background rejection 1/ε_q", rejection_text)
    figure = helpers.score_figure(labels, all_scores[model], threshold, helpers.model_title(model))
    st.pyplot(figure)
    plt.close(figure)
else:
    st.info("請至少選一個模型。")
