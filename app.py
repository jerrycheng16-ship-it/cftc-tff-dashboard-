import io
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

# ==========================================
# 1. 頁面基本設定
# ==========================================
st.set_page_config(
    page_title="CFTC TFF 槓桿基金部位與擁擠度監控",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 觀察標的對應設定 (CFTC 合約代碼與 yfinance 代碼)
ASSETS = {
    "標普 500 期貨 (ES)": {"cftc_code": "13874A", "yf_ticker": "ES=F"},
    "那斯達克 100 期貨 (NQ)": {"cftc_code": "209742", "yf_ticker": "NQ=F"},
    "美國 10 年期公債期貨 (ZN)": {"cftc_code": "043602", "yf_ticker": "ZN=F"},
    "美國 2 年期公債期貨 (ZT)": {"cftc_code": "042601", "yf_ticker": "ZT=F"},
    "美元指數期貨 (DX)": {"cftc_code": "098662", "yf_ticker": "DX-Y.NYB"},
    "日圓期貨 (6J)": {"cftc_code": "097741", "yf_ticker": "6J=F"},
    "歐元期貨 (6E)": {"cftc_code": "099741", "yf_ticker": "6E=F"},
}


# ==========================================
# 2. 資料抓取與快取函式（含錯誤診斷）
# ==========================================
@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_cftc_tff_cached(start_year: int):
    current_year = datetime.now().year
    years = range(start_year, current_year + 1)
    dfs = []
    errors = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        )
    }

    for yr in years:
        url = f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{yr}.zip"
        try:
            resp = requests.get(url, headers=headers, timeout=25)
            if resp.status_code != 200:
                errors.append(f"CFTC {yr}: HTTP {resp.status_code}")
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                txt_files = [f for f in z.namelist() if f.endswith(".txt") or f.endswith(".csv")]
                if not txt_files:
                    errors.append(f"CFTC {yr}: 壓縮檔內無 txt/csv")
                    continue
                with z.open(txt_files[0]) as f:
                    df_yr = pd.read_csv(f, low_memory=False)
                    df_yr.columns = [c.strip() for c in df_yr.columns]
                    dfs.append(df_yr)
        except Exception as e:
            errors.append(f"CFTC {yr}: {e}")

    if not dfs:
        return pd.DataFrame(), errors

    full_df = pd.concat(dfs, ignore_index=True)
    date_col = "Report_Date_as_YYYY-MM-DD"
    if date_col not in full_df.columns:
        errors.append(f"CFTC 缺少日期欄位，現有欄位: {list(full_df.columns[:5])}")
        return pd.DataFrame(), errors

    full_df["date"] = pd.to_datetime(full_df[date_col], errors="coerce")
    full_df["CFTC_Contract_Market_Code"] = (
        full_df["CFTC_Contract_Market_Code"].astype(str).str.strip().str.zfill(6)
    )
    full_df = full_df.dropna(subset=["date"]).sort_values("date")
    return full_df, errors


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_price_cached(yf_ticker: str, start_year: int):
    start_str = f"{start_year}-01-01"
    try:
        raw = yf.download(yf_ticker, start=start_str, progress=False, auto_adjust=False)
        if raw is None or raw.empty:
            return pd.DataFrame(), f"yfinance ({yf_ticker}) 回傳空資料"
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [col[0] for col in raw.columns]
        price_df = raw[["Close"]].reset_index()
        price_df.columns = ["date", "price"]
        price_df["date"] = pd.to_datetime(price_df["date"]).dt.tz_localize(None)
        price_df["price"] = pd.to_numeric(price_df["price"], errors="coerce")
        price_df = price_df.dropna(subset=["date", "price"]).sort_values("date")
        return price_df, None
    except Exception as e:
        return pd.DataFrame(), f"yfinance ({yf_ticker}) 錯誤: {e}"


def classify_flow(row):
    dl = row["d_long"]
    ds = row["d_short"]
    if pd.isna(dl) or pd.isna(ds):
        return "-"
    if dl > 0 and ds < 0:
        return "軋空/回補偏多"
    elif dl > 0 and ds >= 0:
        return "多空雙增" if ds > 0 else "新增多單"
    elif dl <= 0 and ds > 0:
        return "新增空單"
    else:
        return "多空雙減"


def build_merged_dataset(
    cftc_raw: pd.DataFrame, cftc_code: str, price_df: pd.DataFrame
) -> pd.DataFrame:
    sub = cftc_raw[cftc_raw["CFTC_Contract_Market_Code"] == cftc_code].copy()
    if sub.empty or price_df.empty:
        return pd.DataFrame()

    num_cols = [
        "Lev_Money_Positions_Long_All",
        "Lev_Money_Positions_Short_All",
        "Asset_Mgr_Positions_Long_All",
        "Asset_Mgr_Positions_Short_All",
        "Open_Interest_All",
    ]
    for col in num_cols:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce").fillna(0)
        else:
            sub[col] = 0

    sub["lev_long"] = sub["Lev_Money_Positions_Long_All"]
    sub["lev_short"] = sub["Lev_Money_Positions_Short_All"]
    sub["lev_net"] = sub["lev_long"] - sub["lev_short"]
    sub["am_net"] = sub["Asset_Mgr_Positions_Long_All"] - sub["Asset_Mgr_Positions_Short_All"]
    sub["oi"] = sub["Open_Interest_All"].replace(0, np.nan)
    sub["lev_gross_ratio"] = ((sub["lev_long"] + sub["lev_short"]) / (2 * sub["oi"]) * 100).round(4)

    sub = sub.drop_duplicates(subset=["date"], keep="last").sort_values("date")

    merged = pd.merge_asof(
        sub[["date", "lev_long", "lev_short", "lev_net", "am_net", "lev_gross_ratio"]],
        price_df[["date", "price"]],
        on="date",
        direction="backward",
    )

    merged["d_net"] = merged["lev_net"].diff()
    merged["d_long"] = merged["lev_long"].diff()
    merged["d_short"] = merged["lev_short"].diff()
    merged["flow_type"] = merged.apply(classify_flow, axis=1)

    window = 156
    rolling_mean = merged["lev_net"].rolling(window=window, min_periods=window).mean()
    rolling_std = merged["lev_net"].rolling(window=window, min_periods=window).std()
    merged["z_score_3y"] = ((merged["lev_net"] - rolling_mean) / rolling_std).round(4)

    merged["pr_3y"] = (
        merged["lev_net"]
        .rolling(window=window, min_periods=window)
        .apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100, raw=False)
        .round(4)
    )

    merged["fwd_4w"] = (merged["price"].shift(-4) / merged["price"] - 1) * 100
    merged["fwd_12w"] = (merged["price"].shift(-12) / merged["price"] - 1) * 100

    return merged


# ==========================================
# 3. 側邊欄參數設定
# ==========================================
st.sidebar.header("參數設定")

asset_name = st.sidebar.selectbox("選擇觀察標的", list(ASSETS.keys()), index=0)
selected_asset = ASSETS[asset_name]

start_year = st.sidebar.selectbox(
    "資料起始年份 (含 3 年 Z-Score 暖機期)",
    options=[2006, 2010, 2012, 2015, 2018, 2020],
    index=1,
)

metric_choice = st.sidebar.radio(
    "主圖對照指標 (槓桿基金)",
    options=["淨部位 (口數)", "歷史分位數 (PR%)", "3Y Z-Score
