"""Dimuon 質量譜頁：整個質量譜、標準分析（四個區間）、自訂單峰 fit。"""
import sys
from pathlib import Path

# 單獨用 streamlit run 打開這一頁時，讓它找得到 colliderlab 套件：parents[3] 是 repo 最上層
# （pages/ → app/ → colliderlab/ → repo）。從 main.py 啟動時 main.py 已經加過，這行沒有作用。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from colliderlab.app import cache, helpers  # noqa: E402

st.title("Dimuon 質量譜")
st.write("100,000 對電荷相反的 μ子，每一對算 invariant mass M = √((E₁+E₂)² − |p₁+p₂|²)。"
         "母粒子（ω、φ、J/ψ、ψ(2S)、Υ、Z）的質量會在譜上形成一個個峰，用 binned Poisson likelihood fit 量它們的位置。")

masses = cache.masses()
reference, source = cache.pdg()
st.caption(f"PDG 參考值來源：{source}")

mode = st.radio("分析方式", ["標準分析", "自訂單峰擬合"], horizontal=True)


def show_fit(fit, figure, mass_rows) -> None:
    """畫 fit 圖、Poisson χ²/ndf，和（有的話）峰位的表格。"""
    left, right = st.columns([3, 2])
    left.pyplot(figure)
    plt.close(figure)
    quality = helpers.fit_summary(fit)
    right.metric("Poisson χ²/ndf", f"{quality['deviance']:.1f} / {quality['ndf']}",
                 f"χ²/ndf = {quality['per_ndf']:.2f}", delta_color="off")
    if mass_rows is not None:
        table = pd.DataFrame(mass_rows).rename(columns={
            "label": "粒子", "fit_mass": "fit 質量 [GeV]", "fit_err": "誤差 [GeV]", "pdg_mass": "PDG 質量 [GeV]",
            "diff": "差 [GeV]", "pull": "pull"})
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("差 = fit 質量 − PDG 質量；pull = 差 / fit 誤差，絕對值小於 2 左右就算和 PDG 一致。")


if mode == "標準分析":
    region = st.selectbox("區間", list(helpers.REGIONS), format_func=lambda key: helpers.REGIONS[key][0])
    _, default_lo, default_hi, default_bins, min_lo, max_hi = helpers.REGIONS[region]
    step = (max_hi - min_lo) / 400
    lo, hi = st.slider("fit 範圍 [GeV]", min_lo, max_hi, (default_lo, default_hi), step=step, format="%.3f",
                       key=f"range_{region}")
    nbins = st.slider("格數", 20, 300, default_bins, key=f"bins_{region}")
    st.caption(f"預設值（分析用的）：範圍 {default_lo}–{default_hi} GeV、{default_bins} 格。")
    figure = helpers.spectrum_figure(masses, reference, lo, hi)
    st.pyplot(figure)
    plt.close(figure)
    fit, error = cache.region_fit(region, lo, hi, nbins)
    if error:
        st.error(error)
    else:
        show_fit(fit, helpers.region_figure(fit, region), helpers.region_peak_rows(fit, region, reference))
else:
    left, right = st.columns(2)
    lo, hi = left.slider("質量範圍 [GeV]", 0.4, 120.0, (80.0, 102.0), step=0.1, key="custom_range")
    nbins = left.slider("格數", 10, 300, 44, key="custom_bins")
    shape = right.selectbox("峰的形狀", list(helpers.SHAPE_LABELS), index=1, format_func=helpers.SHAPE_LABELS.get)
    bkg_order = right.selectbox("背景的階數（exp 裡的多項式）", [0, 1, 2, 3], index=1)
    figure = helpers.spectrum_figure(masses, reference, lo, hi)
    st.pyplot(figure)
    plt.close(figure)
    fit, error = cache.custom_fit(lo, hi, nbins, shape, bkg_order)
    if error:
        st.error(error)
    else:
        show_fit(fit, helpers.custom_figure(fit, shape), None)
        signal = helpers.signal_events(fit)
        if signal is not None:
            st.write(f"峰在 fit 範圍內的事件數：{signal[0]:.0f} ± {signal[1]:.0f}")
        parameters = pd.DataFrame(helpers.parameter_rows(fit)).rename(columns={
            "name": "參數", "value": "值", "error": "誤差", "fixed": "固定在限制上"})
        st.dataframe(parameters, hide_index=True, width="stretch")
        st.caption("固定在限制上的參數（例如資料沒有自然寬度時的 Voigt width = 0）誤差顯示 0。")
