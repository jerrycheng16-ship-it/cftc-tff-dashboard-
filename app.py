# 統一兩邊的日期型態與精度，並移除可能的空值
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
