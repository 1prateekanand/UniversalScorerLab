"""Assemble the three feeds into one aligned bar frame."""
import polars as pl
from .loader import load_bars, session_flags, resample_frame


def build_base_frame(
    adjusted_path: str, raw_path: str, options_path: str, every: str = "15m"
) -> tuple[pl.DataFrame, dict]:
    """Aligned frame on closed bars of `every` (spec: 15m scoring and execution)."""
    adj = load_bars(adjusted_path)
    raw = load_bars(raw_path).select(
        "ts", pl.col("open").alias("raw_open"), pl.col("high").alias("raw_high"),
        pl.col("low").alias("raw_low"), pl.col("close").alias("raw_close"),
    )
    opt = load_bars(options_path)
    df = adj.join(raw, on="ts", how="left").join(opt, on="ts", how="left")
    # Options feed is sparse on some bars: forward-fill only, never back-fill (no look-ahead).
    fill_cols = [c for c in opt.columns if c != "ts"]
    df = df.with_columns([pl.col(c).forward_fill() for c in fill_cols])
    out = session_flags(df) if every in ("1m", "1min") else resample_frame(df, every)
    report = {
        "source": f"adjusted={adjusted_path}; raw={raw_path}; options={options_path}",
        "rows": df.height,
        "first": str(df["ts"].min()),
        "last": str(df["ts"].max()),
    }
    if "volume" in df.columns:
        report["per_year_volume_coverage"] = (
            df.with_columns(pl.col("ts").dt.year().alias("yr"))
            .group_by("yr")
            .agg(
                pl.len().alias("bars"),
                (pl.col("volume").is_not_null() & (pl.col("volume") > 0))
                .mean().mul(100).alias("volume_pct"),
            )
            .sort("yr")
        )
    return out, report


OPTION_COLS = ["vix", "atm_straddle", "pcr", "max_pain", "basis", "adr"]


def build_from_nifty_1min(zip_path=None, every: str = "15m", source: str = "auto") -> tuple[pl.DataFrame, dict]:
    """Spot NIFTY 1-minute archive -> aligned frame on closed bars.

    ADJUSTED_FUTURES and RAW_PRICE are both spot here (no futures feed is available).
    Options columns are null, so every option-based rule reports as unresolved.
    """
    from .nifty_1min import load_nifty_1min, load_parquet, DATA_PARQUET, DATA_ZIP
    use_parquet = source == "parquet" or (source == "auto" and DATA_PARQUET.exists())
    if use_parquet:
        bars, report = load_parquet(DATA_PARQUET)
    else:
        bars, report = load_nifty_1min(zip_path or DATA_ZIP)
    df = bars.with_columns([
        pl.col("open").alias("raw_open"), pl.col("high").alias("raw_high"),
        pl.col("low").alias("raw_low"), pl.col("close").alias("raw_close"),
        *[pl.lit(None, dtype=pl.Float64).alias(c) for c in OPTION_COLS],
    ])
    out = session_flags(df) if every in ("1m", "1min") else resample_frame(df, every)
    return out, report
