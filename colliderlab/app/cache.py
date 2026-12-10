"""Streamlit 的快取：把讀資料、載入模型、跑 fit 這些慢的事包起來，同樣的輸入只做一次。

    st.cache_data      結果是 array 或 dict（每次拿到一份複本）：質量、PDG 值
    st.cache_resource  結果是大物件，不複製：fit、載入好的網路、80,000 個噴流的資料

真正做事的函數都在 helpers.py；這裡只加上快取。每個頁面都會先 import 這個檔案，所以順便在這裡
把 matplotlib 設成不開視窗的 Agg（網頁只需要把圖變成圖片）。
"""
import matplotlib

matplotlib.use("Agg")

import streamlit as st  # noqa: E402  (要在 matplotlib.use 之後)

from colliderlab.app import helpers  # noqa: E402


@st.cache_data(show_spinner="讀取 100,000 對 μ子的資料…")
def masses():
    return helpers.load_masses()


@st.cache_data(show_spinner="讀取 PDG 參考值…")
def pdg():
    return helpers.load_pdg()


@st.cache_resource(show_spinner="fit 中…")
def region_fit(region, lo, hi, nbins):
    reference, _source = pdg()
    return helpers.fit_region(masses(), reference, region, lo, hi, nbins)


@st.cache_resource(show_spinner="fit 中…")
def custom_fit(lo, hi, nbins, shape, bkg_order):
    return helpers.fit_custom_peak(masses(), lo, hi, nbins, shape, bkg_order)


@st.cache_resource(show_spinner="讀取 H→ττ 資料並載入存好的網路…")
def ditau_setup():
    return helpers.load_ditau_setup()


@st.cache_resource(show_spinner="讀取 80,000 個噴流並建立影像（第一次約 20 秒）…")
def jets():
    return helpers.load_jets()
