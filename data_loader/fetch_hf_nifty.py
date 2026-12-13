"""Download a NIFTY 50 1-minute OHLCV dataset from Hugging Face and store it as Parquet.

Output: data/nifty_1min_ohlcv_2015_2026.parquet (columns: ts, open, high, low, close, volume).

Usage:
    python -m data_loader.fetch_hf_nifty --repo <owner/dataset-name> [--file <path-in-repo>]

--repo is required. This script does not choose a dataset for you. Confirm the repo ID first.
Offline: place a file with the same columns at the output path and skip this step.
Needs: huggingface.co reachable from the machine running this.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from datetime import time
import polars as pl

OUT = Path(__file__).resolve().parents[1] / "data" / "nifty_1min_ohlcv_2015_2026.parquet"
TS_CANDIDATES = ["ts", "timestamp", "datetime", "date", "time"]


def standardize(df: pl.DataFrame, timezone: str = "Asia/Kolkata") -> pl.DataFrame:
    """Map common column names to ts/open/high/low/close/volume, convert to naive IST, dedupe."""
    cols = {c.lower(): c for c in df.columns}
    ts_col = next((cols[c] for c in TS_CANDIDATES if c in cols), None)
    if ts_col is None:
        raise ValueError(f"no timestamp column found in {df.columns}")
    need = {}
    for name in ("open", "high", "low", "close"):
        if name not in cols:
            raise ValueError(f"missing column '{name}' in {df.columns}")
        need[name] = cols[name]
    vol = cols.get("volume")
    ts_expr = pl.col(ts_col)
    ts_expr = ts_expr.cast(pl.Datetime) if df.schema[ts_col] == pl.Datetime else ts_expr.str.to_datetime()
    out = df.select(
        ts_expr.alias("ts"),
        pl.col(need["open"]).cast(pl.Float64).alias("open"),
        pl.col(need["high"]).cast(pl.Float64).alias("high"),
        pl.col(need["low"]).cast(pl.Float64).alias("low"),
        pl.col(need["close"]).cast(pl.Float64).alias("close"),
        (pl.col(vol).cast(pl.Float64) if vol else pl.lit(None, dtype=pl.Float64)).alias("volume"),
    )
    if out.schema["ts"].time_zone is not None:
        out = out.with_columns(pl.col("ts").dt.convert_time_zone(timezone).dt.replace_time_zone(None))
    out = out.unique(subset=["ts"], keep="first").sort("ts")
    times = out["ts"].dt.time()
    if ((times < time(9, 15)).any() or (times > time(15, 29)).any()):
        raise ValueError(f"source timestamps are misaligned outside 09:15-15:29 IST (timezone={timezone})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Hugging Face dataset repo id, e.g. owner/name")
    ap.add_argument("--file", default=None, help="CSV or Parquet path inside the repo")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--timezone", default="Asia/Kolkata",
                    help="Explicit source timezone; timestamps are normalized to naive IST")
    a = ap.parse_args()

    from huggingface_hub import hf_hub_download, list_repo_files
    files = [a.file] if a.file else [f for f in list_repo_files(a.repo, repo_type="dataset")
                                     if f.endswith((".parquet", ".csv"))]
    frames = []
    for f in files:
        local = hf_hub_download(a.repo, f, repo_type="dataset")
        frames.append(pl.read_parquet(local) if local.endswith(".parquet") else pl.read_csv(local, try_parse_dates=True))
    df = standardize(pl.concat(frames, how="vertical_relaxed"), timezone=a.timezone)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    print(f"wrote {df.height} bars to {out}")


if __name__ == "__main__":
    main()
