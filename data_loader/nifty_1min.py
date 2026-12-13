"""Reads the NIFTY 1-minute archive directly from data/nifty_1min_2017_2026.zip.

Archive layout: 1min/<year>/NIFTY50_1min_<year>.csv for 2017-2025 and
1min/2026/NIFTY50_1min_2026-MM.csv for 2026. The archive also holds a root-level
copy of each 2017-2025 file. Those copies are byte-identical duplicates, so
only the per-year folders are read.

Data is SPOT index bars, not futures:
- No futures contracts, rollovers, open interest, options, VIX, or breadth.
- Volume is null for 2017-2025 and present only for 2026. The spec forbids using
  index spot volume, so volume-based indicators are NaN for 2017-2025 by design.
"""
from __future__ import annotations
import io
import re
import zipfile
from datetime import time
from pathlib import Path
import polars as pl

DATA_ZIP = Path(__file__).resolve().parents[1] / "data" / "nifty_1min_2017_2026.zip"
DATA_PARQUET = Path(__file__).resolve().parents[1] / "data" / "nifty_1min_ohlcv_2015_2026.parquet"


def load_parquet(path: Path | str = DATA_PARQUET) -> tuple[pl.DataFrame, dict]:
    """Standardized Parquet (ts, open, high, low, close, volume) from fetch_hf_nifty.py or a manual drop-in."""
    bars = pl.read_parquet(path).unique(subset=["ts"], keep="first").sort("ts")
    t = bars["ts"].dt.time()
    keep = (t >= SESSION_START) & (t <= SESSION_END)
    bars = bars.filter(keep)
    return bars, _report(bars, rows_read=bars.height, source=str(path))


def _report(bars: pl.DataFrame, rows_read: int, source: str) -> dict:
    """Volume coverage per calendar year, so the >= 80% guard can be checked and logged."""
    per_year = (
        bars.with_columns(pl.col("ts").dt.year().alias("yr"))
        .group_by("yr").agg(
            pl.len().alias("bars"),
            (pl.col("volume").is_not_null() & (pl.col("volume") > 0)).mean().mul(100).alias("volume_pct"),
        ).sort("yr")
    )
    return {"source": source, "rows": bars.height, "first": str(bars["ts"].min()),
            "last": str(bars["ts"].max()), "per_year_volume_coverage": per_year}
MEMBER_RE = re.compile(r"^1min/20\d\d/NIFTY50_1min_\d{4}(-\d{2})?\.csv$")
SESSION_START, SESSION_END = time(9, 15), time(15, 29)


def load_nifty_1min(zip_path: Path | str = DATA_ZIP) -> tuple[pl.DataFrame, dict]:
    """Returns (bars, report). bars: ts, open, high, low, close, volume (null where absent)."""
    zip_path = Path(zip_path)
    extracted_dir = zip_path.parent / "1min"
    if not zip_path.exists():
        from .loader import load_extracted_csv_dir
        csv_files = sorted(extracted_dir.rglob("*.csv"))
        raw = load_extracted_csv_dir(extracted_dir)
        rows_in = raw.height
        bars = raw.unique(subset=["ts"], keep="first", maintain_order=True).sort("ts")
        t = bars["ts"].dt.time()
        in_session = (t >= SESSION_START) & (t <= SESSION_END)
        bars = bars.filter(in_session).select("ts", "open", "high", "low", "close", "volume")
        full = _report(bars, rows_in, str(extracted_dir))
        report = {
            "files": len(csv_files),
            "rows_read": rows_in,
            "source": str(extracted_dir),
            "rows": bars.height,
            "first": str(bars["ts"].min()),
            "last": str(bars["ts"].last()),
            "per_year_volume_coverage": full["per_year_volume_coverage"],
        }
        return bars, report

    frames = []
    with zipfile.ZipFile(zip_path) as z:
        members = sorted(n for n in z.namelist() if MEMBER_RE.match(n))
        for name in members:
            d = pl.read_csv(
                io.BytesIO(z.read(name)),
                schema_overrides={"Open": pl.Float64, "High": pl.Float64, "Low": pl.Float64,
                                  "Close": pl.Float64, "Volume": pl.Float64},
            )
            if "Volume" not in d.columns:
                d = d.with_columns(pl.lit(None, dtype=pl.Float64).alias("Volume"))
            frames.append(d.select("Timestamp", "Open", "High", "Low", "Close", "Volume"))
    raw = pl.concat(frames).with_columns(
        pl.col("Timestamp").str.to_datetime("%Y-%m-%dT%H:%M:%S").alias("ts")
    )
    rows_in = raw.height
    bars = (
        raw.unique(subset=["ts"], keep="first", maintain_order=True)
        .sort("ts")
        .rename({"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    )
    t = bars["ts"].dt.time()
    in_session = (t >= SESSION_START) & (t <= SESSION_END)
    report = {
        "files": len(members),
        "rows_read": rows_in,
        "duplicate_ts_removed": rows_in - bars.height,
        "outside_session_dropped": int((~in_session).sum()),
        "volume_null_rows": int(bars["volume"].null_count()),
        "first": str(bars["ts"].min()),
        "last": str(bars["ts"].max()),
    }
    bars = bars.filter(in_session).select("ts", "open", "high", "low", "close", "volume")
    full = _report(bars, rows_in, str(zip_path))
    report.update(source=str(zip_path), rows=bars.height,
                  per_year_volume_coverage=full["per_year_volume_coverage"])
    return bars, report
