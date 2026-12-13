from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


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
    "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
}


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Merge constituent volume into NIFTY 1-minute OHLCV")
    ap.add_argument("--hf-dir", type=Path, default=project.parent / "hf_nifty_data")
    ap.add_argument("--price-dir", type=Path, default=project / "data" / "1min")
    ap.add_argument("--out", type=Path, default=project / "data" / "nifty_1min_ohlcv_2015_2026.parquet")
    ap.add_argument("--allow-non-constituents", action="store_true",
                    help="allow fallback to non-NIFTY 50 CSV files")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    all_csvs = sorted(args.hf_dir.glob("*_minute.csv"))
    if not all_csvs:
        raise FileNotFoundError(f"No *_minute.csv files found in {args.hf_dir}")

    nifty50_csvs = [
        str(path) for path in all_csvs
        if path.name.replace("_minute.csv", "").upper() in NIFTY_50_SYMBOLS
    ]
    if len(nifty50_csvs) < 40:
        if not args.allow_non_constituents:
            raise ValueError(
                f"Only {len(nifty50_csvs)} NIFTY 50 constituent CSVs matched; "
                "use --allow-non-constituents to permit fallback"
            )
        target_files = [str(path) for path in all_csvs]
    else:
        target_files = nifty50_csvs

    sample_cols = [c.lower().strip() for c in pl.read_csv(target_files[0], n_rows=1).columns]
    ts_col = "date" if "date" in sample_cols else ("timestamp" if "timestamp" in sample_cols else sample_cols[0])
    lazy_frames = []
    for path in target_files:
        lazy_frames.append(
            pl.scan_csv(path, ignore_errors=True)
            .rename(lambda c: c.lower().strip())
            .select([
                pl.col(ts_col).str.slice(0, 19).str.to_datetime(strict=False).cast(pl.Datetime("us")).alias("ts"),
                pl.col("volume").cast(pl.Float64, strict=False),
            ])
        )
    merged_volume = (
        pl.concat(lazy_frames).drop_nulls(subset=["ts", "volume"])
        .group_by("ts").agg(pl.col("volume").sum().alias("merged_nifty_volume"))
        .sort("ts").collect()
    )

    price_csvs = sorted(args.price_dir.rglob("*.csv"))
    if not price_csvs:
        raise FileNotFoundError(f"No extracted CSV files found inside {args.price_dir}")
    price_frames = []
    for path in price_csvs:
        price_frames.append(pl.read_csv(path, ignore_errors=True).rename(lambda c: c.lower().strip()))
    price_df = pl.concat(price_frames, how="diagonal_relaxed")
    p_ts_col = "ts" if "ts" in price_df.columns else ("date" if "date" in price_df.columns else "timestamp")
    price_df = price_df.with_columns(
        pl.col(p_ts_col).cast(pl.Utf8).str.slice(0, 19).str.to_datetime(strict=False)
        .cast(pl.Datetime("us")).alias("ts")
    )
    final_ohlcv = (
        price_df.join(merged_volume, on="ts", how="left")
        .rename({"merged_nifty_volume": "volume"})
        .select(["ts", "open", "high", "low", "close", "volume"])
        .drop_nulls(subset=["ts", "close"])
        .unique(subset=["ts"], keep="first")
        .sort("ts")
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    final_ohlcv.write_parquet(args.out)
    print(f"Saved final 1-min NIFTY OHLCV Parquet: {args.out} ({len(final_ohlcv):,} rows)")


if __name__ == "__main__":
    main()
