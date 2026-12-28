# ==========================================
# 2. 資料抓取與快取函式（含錯誤診斷，且不快取空結果）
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
