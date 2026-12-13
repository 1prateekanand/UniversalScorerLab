"""Load the three mandatory feeds and enforce the timing rules."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import time
from pathlib import Path
import polars as pl

SESSION_START = time(9, 15)
NO_ENTRY_FROM = time(14, 45)
SQUARE_OFF = time(15, 15)


@dataclass
class Feeds:
    adjusted: pl.DataFrame   # ADJUSTED_FUTURES: ts, open, high, low, close, volume, oi
    raw: pl.DataFrame        # RAW_PRICE: ts, open, high, low, close
    options: pl.DataFrame    # OPTIONS_DERIVATIVES: ts, vix, atm_straddle, pcr, max_pain, basis, adr


def load_bars(path: str) -> pl.DataFrame:
    """Read a parquet/csv file and parse the timestamp column."""
    df = pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path, try_parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    return df.with_columns(pl.col("ts").cast(pl.Datetime)).sort("ts")


def load_extracted_csv_dir(directory: str | Path) -> pl.DataFrame:
    """Load extracted 1-minute CSVs as a fallback when a ZIP archive is unavailable."""
    directory = Path(directory)
    csv_files = sorted(directory.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No extracted CSV files found inside {directory}")
    frames = []
    for path in csv_files:
        df = pl.read_csv(path, ignore_errors=True).rename(lambda c: c.lower().strip())
        ts_col = "timestamp" if "timestamp" in df.columns else ("date" if "date" in df.columns else "ts")
        cols = [
            pl.col(ts_col).cast(pl.Utf8).str.slice(0, 19).str.to_datetime(strict=False).alias("ts"),
            pl.col("open").cast(pl.Float64, strict=False).alias("open"),
            pl.col("high").cast(pl.Float64, strict=False).alias("high"),
            pl.col("low").cast(pl.Float64, strict=False).alias("low"),
            pl.col("close").cast(pl.Float64, strict=False).alias("close"),
        ]
        cols.append(pl.col("volume").cast(pl.Float64, strict=False).alias("volume")
                    if "volume" in df.columns else pl.lit(None, dtype=pl.Float64).alias("volume"))
        frames.append(df.select(cols))
    return pl.concat(frames, how="diagonal_relaxed").drop_nulls(["ts"])


def resample_15m(bars_1m: pl.DataFrame, min_complete_minutes: int = 10) -> pl.DataFrame:
    """Resample 1-minute bars to closed 15-minute bars anchored on 09:15."""
    return (
        bars_1m.group_by_dynamic("ts", every="15m", offset="0m", closed="left", label="left")
        .agg(
            pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
            pl.col("close").last(), pl.col("volume").sum(), pl.len().alias("minute_count"),
        )
        .filter(pl.col("ts").dt.time().is_between(SESSION_START, time(15, 29)))
        .filter(pl.col("minute_count") >= min_complete_minutes)
    )


def shift_htf(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Higher-timeframe values are read from the previous completed bar only."""
    return df.with_columns([pl.col(c).shift(1).alias(f"{c}_htf") for c in cols])


def adjust_for_rollover(bars: pl.DataFrame, rollover_ts: list, gaps: list[float]) -> pl.DataFrame:
    """Difference-adjust a continuous futures series.

    At each rollover, the basis gap (new contract open minus old contract close)
    is subtracted from every prior bar so the series has no artificial jump.
    """
    out = bars
    for ts, gap in zip(rollover_ts, gaps):
        mask = pl.col("ts") < ts
        out = out.with_columns([
            pl.when(mask).then(pl.col(c) - gap).otherwise(pl.col(c)).alias(c)
            for c in ["open", "high", "low", "close"]
        ])
    return out


def session_flags(df: pl.DataFrame) -> pl.DataFrame:
    """Add session-level flags: entry-allowed, square-off, reference-only bar."""
    t = pl.col("ts").dt.time()
    return df.with_columns([
        pl.col("ts").dt.date().alias("session"),
        (t == SESSION_START).alias("is_reference_bar"),
        (t < NO_ENTRY_FROM).alias("entry_allowed_time"),
        (t >= SQUARE_OFF).alias("square_off_bar"),
    ])


def mark_no_trade_sessions(df: pl.DataFrame, daily: pl.DataFrame) -> pl.DataFrame:
    """Sessions whose prior-day range H-L is zero are marked NO_TRADE."""
    zero = daily.with_columns(
        (pl.col("high") - pl.col("low") == 0).shift(1).alias("no_trade")
    ).select(pl.col("date").alias("session"), "no_trade")
    return df.join(zero, on="session", how="left").with_columns(pl.col("no_trade").fill_null(False))


SESSION_COLS = ["session", "is_reference_bar", "entry_allowed_time", "square_off_bar"]


def resample_frame(df: pl.DataFrame, every: str = "15m", min_complete_minutes: int | None = None) -> pl.DataFrame:
    """Resample the whole aligned frame to closed bars.

    Column roles follow the suffix: *open -> first, *high -> max, *low -> min,
    *close -> last, *volume -> sum, everything else (options feed) -> last.
    Session flags are recomputed on the new bars. Overnight/empty windows dropped.
    """
    if min_complete_minutes is None:
        import re
        match = re.match(r"(\d+)", str(every))
        size = int(match.group(1)) if match else 15
        min_complete_minutes = max(1, round(size * 2 / 3))
    base = df.select([c for c in df.columns if c not in SESSION_COLS])
    aggs = []
    for c in base.columns:
        if c == "ts":
            continue
        if c.endswith("open"):
            e = pl.col(c).first()
        elif c.endswith("high"):
            e = pl.col(c).max()
        elif c.endswith("low"):
            e = pl.col(c).min()
        elif c.endswith("close"):
            e = pl.col(c).last()
        elif c.endswith("volume"):
            # sum only when the window has real volume; all-null windows stay null
            e = pl.when(pl.col(c).is_not_null().any()).then(pl.col(c).sum()).otherwise(None)
        else:
            e = pl.col(c).last()
        aggs.append(e.alias(c))
    out = (
        base.sort("ts")
        .group_by_dynamic("ts", every=every, closed="left", label="left")
        .agg([*aggs, pl.len().alias("minute_count")])
        .filter(pl.col("ts").dt.time().is_between(SESSION_START, time(15, 15)))
        .filter(pl.col("minute_count") >= min_complete_minutes)
        .drop_nulls(["open"])
    )
    return session_flags(out)
