"""互動 app 的入口。啟動方式（在 repo 最上層）：

    python -m colliderlab app
    streamlit run colliderlab/app/main.py

這裡只做一件事：用 st.navigation 列出四個頁面，頁面的內容在 pages/ 資料夾，一個頁面一個檔案。
"""
import sys
from pathlib import Path

# 讓 `streamlit run colliderlab/app/main.py` 也找得到 colliderlab 套件。
# parents[0] 是 app/、parents[1] 是 colliderlab/、parents[2] 是 repo 最上層。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="colliderlab", layout="wide")

pages = [
    st.Page("pages/overview.py", title="總覽", default=True),
    st.Page("pages/dimuon_page.py", title="Dimuon 質量譜"),
    st.Page("pages/ditau_page.py", title="H→ττ 質量回歸"),
    st.Page("pages/jets_page.py", title="H→bb jet 分類"),
]
st.navigation(pages).run()
