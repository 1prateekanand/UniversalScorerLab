"""Writes the two deliverables: master evaluation sheet and episode audit log."""
from __future__ import annotations
from pathlib import Path
import polars as pl

MASTER_COLUMNS = [
    "Sample", "Group", "Indicator", "Side", "Threshold Bucket", "Sizing", "Initial Balance (₹)",
    "Final Balance (₹)", "Net Return (%)", "Cumulative Net Points", "Max Drawdown (Pts)", "Total Episodes (>=30m)", "Avg Duration (Mins)",
    "Win Rate (%)", "Profit Factor",     "Expectancy (Pts/Trade)", "Trade t-stat", "Avg MFE (+60m Pts)",
    "MFE Capture Ratio (%)", "Saved Drawdown (Pts)", "Exit Breakdown (%)", "Max DD (%)",
    "Trade Count", "Unresolved Exit Flags", "Null-Fed Exit Flags", "Min Score Coverage (%)", "Rank in Group",
]
EPISODE_COLUMNS = [
    "Episode ID", "Date", "Start Time", "End Time", "Duration (Mins)", "Indicator", "Side",
    "Peak Score", "Avg Score", "Nifty Entry Price", "Nifty Exit Price", "Net Move (Pts)",
    "Post-30m Continuation (Pts)",
]


def write_master(rows: list[dict], out_dir: Path) -> Path:
    df = pl.DataFrame(rows)
    if "Profit Factor" in df.columns:
        df = df.with_columns(
            pl.col("Profit Factor").map_elements(
                lambda v: "inf" if v is not None and v == float("inf") else ("0" if v is None else str(v)),
                return_dtype=pl.String,
            )
            .alias("Profit Factor")
        )
    # rank within (group, side, threshold bucket) by net return
    df = df.with_columns(
        pl.col("Net Return (%)").rank("ordinal", descending=True).over(["Group", "Side", "Threshold Bucket"])
        .alias("Rank in Group")
    )
    df = df.select([c for c in MASTER_COLUMNS if c in df.columns])
    path = out_dir / "master_evaluation.csv"
    df.write_csv(path)
    return path


def write_episodes(episodes: list[dict], out_dir: Path) -> Path:
    rows = [{"Episode ID": f"EP{i:05d}", **e} for i, e in enumerate(episodes, 1)]
    df = pl.DataFrame(rows) if rows else pl.DataFrame({c: [] for c in EPISODE_COLUMNS})
    path = out_dir / "episode_audit_log.csv"
    df.select([c for c in EPISODE_COLUMNS if c in df.columns]).write_csv(path)
    return path


def write_excel(csv_paths: list[Path], out_dir: Path) -> Path:
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    for p in csv_paths:
        ws = wb.create_sheet(p.stem[:31])
        df = pl.read_csv(p)
        ws.append(df.columns)
        for row in df.iter_rows():
            ws.append(list(row))
    path = out_dir / "universalscorerlab_results.xlsx"
    wb.save(path)
    return path


ENSEMBLE_SUMMARY_COLUMNS = [
    "Sample", "Side", "Capital Allocation", "Winner Trend", "Winner Momentum", "Winner Volatility", "Winner Volume & Order Flow",
    "Winner Market Structure & Price Action", "Active Groups", "Trade Count", "Final Balance (₹)",
    "Net Return (%)", "Cumulative Net Points", "Max Drawdown (Pts)", "Win Rate (%)", "Profit Factor",
    "Expectancy (Pts/Trade)", "Trade t-stat", "Avg MFE (+60m Pts)", "MFE Capture Ratio (%)", "Saved Drawdown (Pts)",
    "Max DD (%)", "Exit Breakdown (%)", "Validation Status",
]
ENSEMBLE_TRADE_COLUMNS = [
    "Sample", "Trade ID", "Side", "Entry Time", "Entry Price", "Exit Reason", "Realized Points",
    "PnL (₹)", "MFE (Pts)", "MFE 60m (Pts)", "Saved (Pts)", "Events", "Status",
]


def write_ensemble(summary_rows: list[dict], trade_rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    s = pl.DataFrame(summary_rows) if summary_rows else pl.DataFrame({c: [] for c in ENSEMBLE_SUMMARY_COLUMNS})
    if "Profit Factor" in s.columns:
        s = s.with_columns(
            pl.col("Profit Factor").map_elements(
                lambda v: "inf" if v is not None and v == float("inf") else ("0" if v is None else str(v)),
                return_dtype=pl.String,
            ).alias("Profit Factor")
        )
    t = pl.DataFrame(trade_rows) if trade_rows else pl.DataFrame({c: [] for c in ENSEMBLE_TRADE_COLUMNS})
    sp = out_dir / "ensemble_500pt_summary.csv"
    tp = out_dir / "ensemble_trades.csv"
    s.select([c for c in ENSEMBLE_SUMMARY_COLUMNS if c in s.columns]).write_csv(sp)
    t.select([c for c in ENSEMBLE_TRADE_COLUMNS if c in t.columns]).write_csv(tp)
    return sp, tp
