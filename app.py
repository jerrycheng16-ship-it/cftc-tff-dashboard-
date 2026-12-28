import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="CFTC TFF 避險基金部位與市場訊號終端",
    layout="wide",
)

# 市場設定：同時支援真實期貨價格與對應現貨／殖利率
MARKETS = {
    "美國 10 年期公債 - 殖利率 (%)": {
        "cftc_code": "043602",
        "yf_ticker": "^TNX",
        "price_label": "10Y 美債殖利率 (%)",
        "is_yield_10x": True,
        "note": "注意：美債期貨上的槓桿基金天量空單常包含「基差套利（Basis Trade）」，殖利率與期貨價格方向相反。",
    },
    "美國 10 年期公債 - 期貨價格 (ZN)": {
        "cftc_code": "043602",
        "yf_ticker": "ZN=F",
        "price_label": "10Y 公債期貨價格 (ZN)",
        "is_yield_10x": False,
        "note": "注意：ZN 期貨價格與 CFTC 043602 合約直接對應；空單可能含現貨買進、期貨放空的基差交易。",
    },
    "標普 500 期貨 (ES)": {
        "cftc_code": "13874A",
        "yf_ticker": "ES=F",
        "price_label": "標普 500 期貨價格 (ES)",
        "is_yield_10x": False,
        "note": "",
    },
    "那斯達克 100 期貨 (NQ)": {
        "cftc_code": "209742",
        "yf_ticker": "NQ=F",
        "price_label": "那斯達克 100 期貨價格 (NQ)",
        "is_yield_10x": False,
        "note": "",
    },
    "日圓期貨 (6J)": {
        "cftc_code": "097741",
        "yf_ticker": "6J=F",
        "price_label": "日圓期貨價格 (6J)",
        "is_yield_10x": False,
        "note": "",
    },
    "美元指數 (DX)": {
        "cftc_code": "098662",
        "yf_ticker": "DX-Y.NYB",
        "price_label": "美元指數 (DXY)",
        "is_yield_10x": False,
        "note": "",
    },
}


@st.cache_data(ttl=3600 * 6, show_spinner="正在從 CFTC 官方 API 取得 TFF 報告...")
def fetch_cftc_tff(contract_code: str, limit: int = 260) -> pd.DataFrame:
    url = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
    params = {
        "cftc_contract_market_code": contract_code,
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": limit,
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.tz_localize(None)

    num_cols = [
        "open_interest_all",
        "lev_money_positions_long",
        "lev_money_positions_short",
        "asset_mgr_positions_long",
        "asset_mgr_positions_short",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    df["lev_net"] = df["lev_money_positions_long"] - df["lev_money_positions_short"]
    df["am_net"] = df["asset_mgr_positions_long"] - df["asset_mgr_positions_short"]
    df["lev_gross_ratio"] = (
        (df["lev_money_positions_long"] + df["lev_money_positions_short"])
        / df["open_interest_all"].replace(0, np.nan)
        * 100
    )
    df["d_net"] = df["lev_net"].diff()
    df["d_long"] = df["lev_money_positions_long"].diff()
    df["d_short"] = df["lev_money_positions_short"].diff()

    # 計算 3 年 (156 週) 滾動 Z-Score 與歷史分位數 (PR%)
    win = 156
    roll_mean = df["lev_net"].rolling(win, min_periods=26).mean()
    roll_std = df["lev_net"].rolling(win, min_periods=26).std()
    df["z_score_3y"] = (df["lev_net"] - roll_mean) / roll_std.replace(0, np.nan)
    df["pr_3y"] = (
        df["lev_net"]
        .rolling(win, min_periods=26)
        .apply(lambda s: pd.Series(s).rank(pct=True).iloc[-1] * 100, raw=False)
    )
    return df


@st.cache_data(ttl=3600 * 6, show_spinner="正在從 Yahoo Finance 取得真實歷史價格...")
def fetch_price(ticker: str, start_date: str, is_yield_10x: bool = False) -> pd.DataFrame:
    px = yf.download(ticker, start=start_date, auto_adjust=False, progress=False)
    if px.empty:
        return pd.DataFrame()
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    px = px[["Close"]].reset_index().rename(columns={"Date": "date", "Close": "price"})
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None)
    px["price"] = pd.to_numeric(px["price"], errors="coerce")
    px = px.dropna(subset=["price"])
    if is_yield_10x:
        if px["price"].median() > 15:
            px["price"] = px["price"] / 10.0
    return px.sort_values("date").reset_index(drop=True)


def classify_flow(row):
    dl, ds = row["d_long"], row["d_short"]
    if pd.isna(dl) or pd.isna(ds):
        return "—"
    if dl >= 0 and ds <= 0:
        return "新增多單 + 回補空單 (強偏多)"
    if dl >= 0 and ds > 0:
        return "多空雙增 (擴槓桿)"
    if dl < 0 and ds <= 0:
        return "多空雙減 (去槓桿 De-grossing)"
    return "減碼多單 + 新增空單 (強偏空)"


# --- 側邊欄控制 ---
st.sidebar.header("參數設定")
sel_market = st.sidebar.selectbox("選擇觀察標的", list(MARKETS.keys()))
cfg = MARKETS[sel_market]

metric_mode = st.sidebar.radio(
    "主圖對照指標（槓桿基金）",
    ["淨部位 (口數)", "歷史分位數 (PR%)", "3Y Z-Score", "資管機構淨部位 (口數)"],
    index=0,
)
z_thresh = st.sidebar.slider("極端訊號門檻 |Z-Score|", 1.0, 2.5, 1.8, 0.1)

if st.sidebar.button("清除快取並重新抓取最新資料"):
    st.cache_data.clear()
    st.rerun()

# --- 主畫面 ---
