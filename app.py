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
st.title("CFTC TFF 避險基金部位與真實市場價格對照")
if cfg["note"]:
    st.info(cfg["note"])

df_cot = fetch_cftc_tff(cfg["cftc_code"])
if df_cot.empty:
    st.error("無法取得 CFTC 資料，請稍後再試。")
    st.stop()

start_str = (df_cot["date"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
df_px = fetch_price(cfg["yf_ticker"], start_str, cfg["is_yield_10x"])
if df_px.empty:
    st.error(f"無法從 Yahoo Finance 取得 {cfg['yf_ticker']} 價格資料。")
    st.stop()

# 統一兩邊的日期型態與精度，並移除空值（修正 MergeError）
df_cot["date"] = pd.to_datetime(df_cot["date"]).astype("datetime64[ns]")
df_px["date"] = pd.to_datetime(df_px["date"]).astype("datetime64[ns]")
df_cot = df_cot.dropna(subset=["date"]).sort_values("date")
df_px = df_px.dropna(subset=["date"]).sort_values("date")

df = pd.merge_asof(
    df_cot,
    df_px,
    on="date",
    direction="backward",
).dropna(subset=["price"])

df["flow_type"] = df.apply(classify_flow, axis=1)

# 計算未來 4 週 / 12 週報酬率（供回測統計）
df["fwd_4w_chg"] = df["price"].shift(-4) - df["price"]
df["fwd_12w_chg"] = df["price"].shift(-12) - df["price"]
if not cfg["is_yield_10x"]:
    df["fwd_4w_ret"] = df["price"].pct_change(4).shift(-4) * 100
    df["fwd_12w_ret"] = df["price"].pct_change(12).shift(-12) * 100
else:
    df["fwd_4w_ret"] = df["fwd_4w_chg"] * 100
    df["fwd_12w_ret"] = df["fwd_12w_chg"] * 100

latest = df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("最新 CFTC 報告日", latest["date"].strftime("%Y-%m-%d"))
c2.metric(
    cfg["price_label"],
    f"{latest['price']:.2f}" + ("%" if cfg["is_yield_10x"] else ""),
)
c3.metric(
    "槓桿基金淨部位 (口)",
    f"{latest['lev_net']:,.0f}",
    f"{latest['d_net']:+,.0f} / 週",
)
c4.metric(
    "3Y Z-Score / 分位數",
    f"{latest['z_score_3y']:.2f}" if pd.notna(latest["z_score_3y"]) else "—",
    f"PR {latest['pr_3y']:.1f}%" if pd.notna(latest["pr_3y"]) else "—",
)

# --- 雙軸對照主圖 + 單週流量副圖 ---
col_map = {
    "淨部位 (口數)": ("lev_net", "槓桿基金淨部位 (口)"),
    "歷史分位數 (PR%)": ("pr_3y", "3Y 歷史分位數 (PR%)"),
    "3Y Z-Score": ("z_score_3y", "3Y Z-Score"),
    "資管機構淨部位 (口數)": ("am_net", "資管機構淨部位 (口)"),
}
y_col, y_name = col_map[metric_mode]

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.66, 0.34],
    specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
)

fig.add_trace(
    go.Scatter(
        x=df["date"],
        y=df["price"],
        name=cfg["price_label"],
        line=dict(color="#e5e7eb", width=2),
    ),
    row=1,
    col=1,
    secondary_y=True,
)
fig.add_trace(
    go.Scatter(
        x=df["date"],
        y=df[y_col],
        name=y_name,
        line=dict(color="#10b981", width=1.8),
    ),
    row=1,
    col=1,
    secondary_y=False,
)

ext_hi = df[df["z_score_3y"] >= z_thresh]
ext_lo = df[df["z_score_3y"] <= -z_thresh]
for d in ext_hi["date"]:
    fig.add_vline(x=d, line_width=1, line_dash="dot", line_color="rgba(239,68,68,0.35)", row=1, col=1)
for d in ext_lo["date"]:
    fig.add_vline(x=d, line_width=1, line_dash="dot", line_color="rgba(16,185,129,0.35)", row=1, col=1)

fig.add_trace(
    go.Bar(x=df["date"], y=df["d_long"], name="ΔLong (多單增減)", marker_color="#10b981"),
    row=2,
    col=1,
)
fig.add_trace(
    go.Bar(x=df["date"], y=-df["d_short"], name="-ΔShort (回補為正)", marker_color="#ef4444"),
    row=2,
    col=1,
)

fig.update_layout(
    height=680,
    template="plotly_dark",
    barmode="group",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=40, r=40, t=50, b=40),
)
fig.update_yaxes(title_text=y_name, row=1, col=1, secondary_y=False)
fig.update_yaxes(title_text=cfg["price_label"], row=1, col=1, secondary_y=True)
fig.update_yaxes(title_text="單週合約流量", row=2, col=1)
st.plotly_chart(fig, use_container_width=True)

# --- 極端訊號統計 ---
st.subheader(f"極端擁擠訊號後續表現（|Z-Score| >= {z_thresh:.1f}）")
unit_lbl = "bps" if cfg["is_yield_10x"] else "%"
stats_rows = []
for label, sub in [
    (f"極端偏多 (Z >= +{z_thresh:.1f})", ext_hi),
    (f"極端偏空 (Z <= -{z_thresh:.1f})", ext_lo),
]:
    s4 = sub["fwd_4w_ret"].dropna()
    s12 = sub["fwd_12w_ret"].dropna()
    stats_rows.append(
        {
            "訊號類型": label,
            "觸發週數": len(sub),
            f"未來 4 週平均變動 ({unit_lbl})": f"{s4.mean():+.2f}" if len(s4) else "—",
            "未來 4 週上漲勝率": f"{(s4 > 0).mean()*100:.1f}%" if len(s4) else "—",
            f"未來 12 週平均變動 ({unit_lbl})": f"{s12.mean():+.2f}" if len(s12) else "—",
            "未來 12 週上漲勝率": f"{(s12 > 0).mean()*100:.1f}%" if len(s12) else "—",
        }
    )
st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

# --- 明細表與 CSV 下載 ---
with st.expander("查看每週原始數據明細表 & 匯出 CSV"):
    disp_cols = [
        "date",
        "price",
        "lev_net",
        "d_net",
        "d_long",
        "d_short",
        "am_net",
        "lev_gross_ratio",
        "z_score_3y",
        "pr_3y",
        "flow_type",
    ]
    out_df = df[disp_cols].sort_values("date", ascending=False).copy()
    out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(out_df, use_container_width=True, hide_index=True)
    st.download_button(
        "下載 CSV 報表",
        data=out_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"cftc_tff_{cfg['cftc_code']}.csv",
        mime="text/csv",
    )
