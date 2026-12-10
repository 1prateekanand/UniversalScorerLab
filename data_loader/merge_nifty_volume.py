import polars as pl
import glob
import os

# Current NIFTY 50 constituent symbols (filters out Next-50 files in hf_nifty_data)
NIFTY_50_SYMBOLS = {
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "BPCL", "BRITANNIA", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK",
    "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK",
    "INDUSINDBK", "INFY", "ITC", "JIOFIN", "JSWSTEEL",
    "KOTAKBANK", "LT", "M&M", "MARUTI", "NESTLEIND",
    "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE",
    "SBIN", "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TATAMOTORS",
    "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO"
}

# 1. Collect matching NIFTY 50 CSV files from D:\Project\hf_nifty_data
all_csvs = glob.glob(r"D:\Project\hf_nifty_data\*_minute.csv")
nifty50_csvs = [
    f for f in all_csvs
    if os.path.basename(f).replace("_minute.csv", "").upper() in NIFTY_50_SYMBOLS
]
# Fallback to all CSVs if symbol names differ
target_files = nifty50_csvs if len(nifty50_csvs) >= 40 else all_csvs
if not target_files:
    raise FileNotFoundError(r"No *_minute.csv files found in D:\Project\hf_nifty_data")

print(f"Merging 1-min volume across {len(target_files)} stock files...")

# Inspect first file to detect timestamp column name ('date' or 'timestamp')
sample_cols = [c.lower().strip() for c in pl.read_csv(target_files[0], n_rows=1).columns]
ts_col = "date" if "date" in sample_cols else ("timestamp" if "timestamp" in sample_cols else sample_cols[0])

# 2. Stream and sum 1-minute volume by timestamp across all files
lazy_frames = []
for path in target_files:
    lf = (
        pl.scan_csv(path, ignore_errors=True)
        .rename(lambda c: c.lower().strip())
        .select([
            pl.col(ts_col).str.slice(0, 19).str.to_datetime(strict=False).cast(pl.Datetime("us")).alias("ts"),
            pl.col("volume").cast(pl.Float64, strict=False).fill_null(0.0)
        ])
    )
    lazy_frames.append(lf)

merged_volume = (
    pl.concat(lazy_frames)
    .drop_nulls(subset=["ts"])
    .group_by("ts")
    .agg(pl.col("volume").sum().alias("merged_nifty_volume"))
    .sort("ts")
    .collect()
)

print(f"Merged volume rows: {len(merged_volume):,} | Date range: {merged_volume['ts'].min()} to {merged_volume['ts'].max()}")

# 3. Read all extracted NIFTY 1-min price CSVs from D:\Project\UniversalScorerLab\data\1min
price_csvs = sorted(glob.glob(r"D:\Project\UniversalScorerLab\data\1min\**\*.csv", recursive=True))
if not price_csvs:
    raise FileNotFoundError(r"No extracted CSV files found inside D:\Project\UniversalScorerLab\data\1min")

print(f"Loading {len(price_csvs)} extracted NIFTY 1-min price CSV file(s)...")
price_frames = []
for p_file in price_csvs:
    df_part = pl.read_csv(p_file, ignore_errors=True).rename(lambda c: c.lower().strip())
    price_frames.append(df_part)

price_df = pl.concat(price_frames, how="diagonal_relaxed")
p_ts_col = "ts" if "ts" in price_df.columns else ("date" if "date" in price_df.columns else "timestamp")

price_df = price_df.with_columns(
    pl.col(p_ts_col).cast(pl.Utf8).str.slice(0, 19).str.to_datetime(strict=False).cast(pl.Datetime("us")).alias("ts")
)

# 4. Merge NIFTY price + summed constituent volume and write Parquet
final_ohlcv = (
    price_df.join(merged_volume, on="ts", how="left")
    .with_columns(pl.col("merged_nifty_volume").fill_null(0.0).alias("volume"))
    .select(["ts", "open", "high", "low", "close", "volume"])
    .drop_nulls(subset=["ts", "close"])
    .unique(subset=["ts"])
    .sort("ts")
)

output_file = r"D:\Project\UniversalScorerLab\data\nifty_1min_ohlcv_2015_2026.parquet"
final_ohlcv.write_parquet(output_file)
print(f"Saved final 1-min NIFTY OHLCV Parquet: {output_file} ({len(final_ohlcv):,} rows)")