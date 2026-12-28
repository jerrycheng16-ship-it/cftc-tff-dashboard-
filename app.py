from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="CFTC TFF 避險基金部位儀表板",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 隱藏多餘的頂部空白，讓儀表板滿版顯示
st.markdown(
    """
    <style>
        .block-container { padding: 0.5rem 1rem 1rem 1rem; max-width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)

html_path = Path(__file__).parent / "cftc_tff_terminal.html"
html_content = html_path.read_text(encoding="utf-8")

components.html(html_content, height=1100, scrolling=True)
