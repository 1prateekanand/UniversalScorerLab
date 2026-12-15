"""UniversalScorerLab pipeline.

1. Build the primitive library on 15m closed bars (NIFTY 1-minute archive).
2. Tier 1: score and backtest every indicator, both sides, with its group's exit spec.
3. Strict check: every metric referenced by rules must exist as a column.
4. Tier 2: pick group winners, build the 500-point composite, and run long and short ensembles.
5. Export the master sheet, episode log, ensemble summary and trades, Excel, and leaderboard.

Usage:
    python main.py --nifty-zip data/nifty_1min_2017_2026.zip --out output
"""
from __future__ import annotations
import argparse
from pathlib import Path
from datetime import datetime
import polars as pl

from data_loader.feeds import build_from_nifty_1min
from indicators.registry import compute_all
from indicators.scorer import score_side
from indicators.exits import build_tier1_flags
from rules_config.loader import load_all
from backtester.engine import BacktestConfig, run_backtest, summarize, EXIT_LABELS
from backtester.episodes import extract_episodes, THRESHOLDS
from backtester.ensemble import select_winners, add_composite, tier2_run_shared, GROUPS
from reporting.writers import (
    write_master, write_episodes, write_excel, write_ensemble,
    write_oos_group_leaderboard, write_final_audit_signoff,
)
from dashboard.summary import render_leaderboard


def required_metrics(block: dict) -> set[str]:
    """Every column a side block reads (score rules, vetoes, exits, partial and tighten flags, gate)."""
    names: set[str] = set()
    for r in block.get("rules", []):
        for k in ("metric", "level"):
            if isinstance(r.get(k), str):
                names.add(r[k])
    for v in block.get("vetoes", []):
        names.add(v["metric"])
        if isinstance(v.get("rel_to"), str):
            names.add(v["rel_to"])
    if block.get("gate"):
        names.add(block["gate"]["metric"])
    for sect in ("exit", "partial", "tighten"):
        for f in block.get("exit_rules", {}).get(sect, {}).get("flags", []):
            names.add(f["metric"])
    return names


def strict_check(df: pl.DataFrame, rules: dict) -> dict[str, list[str]]:
    """Returns {indicator|side: [missing metrics]}. Missing columns are unresolved."""
    have = set(df.columns) | {"VWAP", "vwap_dist_pct", "close_vs_vwap"}
    missing: dict[str, list[str]] = {}
    for name, meta in rules.items():
        for side in ("bullish", "bearish"):
            need = required_metrics(meta[side])
            bad = sorted(n for n in need if n not in have)
            if bad:
                missing[f"{name}|{side}"] = bad
    return missing


def score_coverage(df: pl.DataFrame, block: dict) -> float:
    """Lowest non-null share (0-100) among the scoring metrics of one side block."""
    if df.height == 0:
        return 0.0
    cols = {r[k] for r in block.get("rules", []) for k in ("metric",) if isinstance(r.get(k), str)}
    shares = [100.0 * (1 - df[c].null_count() / df.height) for c in cols if c in df.columns]
    return round(min(shares), 2) if shares else 0.0


def bar_minutes_from_interval(every: str) -> int:
    value = every.strip().lower()
    if not value.endswith("m") or not value[:-1].isdigit() or int(value[:-1]) <= 0:
        raise ValueError(f"invalid --every interval: {every}")
    return int(value[:-1])


def make_backtest_config(every: str, mode: str = "tier1", exit_spec: dict | None = None,
                         **options) -> BacktestConfig:
    minutes = bar_minutes_from_interval(every)
    if exit_spec is not None:
        return BacktestConfig.from_exit_spec(
            exit_spec, mode=mode, bar_minutes=minutes, **options
        )
    return BacktestConfig(mode=mode, bar_minutes=minutes, **options)


def write_coverage(report: dict, out: Path) -> None:
    """Logs and saves per-year volume coverage (the spec's >= 80% guard for volume groups)."""
    cov = report["per_year_volume_coverage"]
    cov.write_csv(out / "data_coverage.csv")
    print(f"data source: {report['source']} ({report['rows']} bars, {report['first']} to {report['last']})")
    for row in cov.iter_rows(named=True):
        print(f"  {row['yr']}: volume non-null {row['volume_pct']:.1f}%")


def run(nifty_zip: str, out: Path, every: str = "15m", strict_mode: bool = True,
        source: str = "auto", split_date: str = "2023-01-01") -> None:
    out.mkdir(parents=True, exist_ok=True)
    bar_minutes = bar_minutes_from_interval(every)
    base, coverage = build_from_nifty_1min(nifty_zip, every=every, source=source)
    df = compute_all(base)
    write_coverage(coverage, out)
    rules = load_all()

    missing = strict_check(df, rules)
    if strict_mode and missing:
        detail = "; ".join(f"{k}: {v}" for k, v in missing.items())
        raise ValueError(f"strict_mode: unresolved exit/score metrics -> {detail}")

    split_active = split_date.strip().lower() not in ("none", "full")
    split_ts = None
    if split_active:
        split_ts = datetime.strptime(split_date.strip(), "%Y-%m-%d")

    tier1_frames = (
        [("IS", df.filter(pl.col("ts") < split_ts)), ("OOS", df.filter(pl.col("ts") >= split_ts))]
        if split_active else [("Full", df)]
    )
    master_rows, all_episodes = [], []
    for sample_name, tier1_df in tier1_frames:
        if tier1_df.height == 0:
            print(f"WARNING: {sample_name} split is empty for split date {split_date}; skipping Tier 1.")
            continue
        for name, meta in rules.items():
            for side, up in (("bullish", True), ("bearish", False)):
                sc = f"{name}|{side}"
                _, score, veto, _ = score_side(meta[side], up, sc)
                scored = tier1_df.with_columns([score, veto])
                flagged, report = build_tier1_flags(scored, {side: meta[side]["exit_rules"]}, side)
                cfg = make_backtest_config(
                    every, mode="tier1", exit_spec=meta[side]["exit_rules"],
                    stop_at_boundary=split_active,
                )
                coverage = score_coverage(tier1_df, meta[side])
                for th in THRESHOLDS:
                    episodes = extract_episodes(flagged, sc, name, side, th, bar_minutes=cfg.bar_minutes)
                    all_episodes.extend(episodes)
                    sig = flagged.with_columns((pl.col(sc) > th).alias("_sig"))
                    res = run_backtest(sig, "_sig", side, cfg, veto_col=f"{sc}__veto")
                    s = summarize(res, cfg)
                    master_rows.append({
                        "Sample": sample_name,
                        "Group": meta["group"], "Indicator": name, "Side": side.capitalize(),
                        "Threshold Bucket": f">{th}", "Total Episodes (>=30m)": len(episodes),
                        "Avg Duration (Mins)": round(sum(e["Duration (Mins)"] for e in episodes) / len(episodes), 1) if episodes else 0.0,
                        "Unresolved Exit Flags": len(report["unresolved"]),
                        "Null-Fed Exit Flags": len(report["null_fed"]),
                        "Min Score Coverage (%)": coverage,
                        **s,
                    })
    master_path = write_master(master_rows, out)
    ep_path = write_episodes(all_episodes, out)

    # ---- Tier 2: 500-point ensemble
    master_df = pl.read_csv(master_path)
    winners = select_winners(master_df)
    summary_rows, trade_rows = [], []
    sample_frames = []
    if split_active:
        sample_frames = [("IS", df.filter(pl.col("ts") < split_ts)),
                         ("OOS", df.filter(pl.col("ts") >= split_ts))]
    else:
        sample_frames = [("Full", df)]
    for sample_name, sample_df in sample_frames:
        comp_df, _ = add_composite(sample_df, winners, rules)
        tier2_cfg = make_backtest_config(
            every, mode="tier2",
            stagnation_bars=max(1, 60 // bar_minutes),
            stop_at_boundary=split_active,
        )
        res = tier2_run_shared(comp_df, winners, rules, tier2_cfg)
        summary_rows.append({
            "Sample": sample_name,
            "Side": "Shared",
            "Capital Allocation": "₹10,000 total shared book",
            **{f"Winner {g}": f"L:{winners.bullish.get(g) or 'NA'} / S:{winners.bearish.get(g) or 'NA'}"
               for g in GROUPS},
            "Active Groups": sum(
                1 for group in GROUPS
                if winners.bullish.get(group) or winners.bearish.get(group)
            ),
            **summarize(res, tier2_cfg),
            "Validation Status": "unvalidated_defaults",
        })
        for i, t in enumerate(res.trades, 1):
            trade_rows.append({
                "Sample": sample_name,
                "Trade ID": f"{sample_name[0]}{i:05d}",
                "Side": "Long" if t.side == "bullish" else "Short",
                "Entry Time": str(t.entry_ts),
                "Entry Price": round(t.entry, 2), "Exit Reason": t.exit_reason,
                "Realized Points": round(t.realized_pts, 2), "PnL (₹)": round(t.pnl, 2),
                "MFE (Pts)": round(t.mfe_pts, 2), "MFE 60m (Pts)": round(t.mfe60_pts, 2),
                "Saved (Pts)": round(t.saved_pts, 2),
                "Events": "; ".join(e[0] for e in t.events),
                "Status": t.status,
            })
    sum_path, trades_path = write_ensemble(summary_rows, trade_rows, out)
    write_oos_group_leaderboard(master_path, out)
    write_final_audit_signoff(sum_path, out)
    write_excel([master_path, ep_path, sum_path, trades_path], out)
    render_leaderboard(master_path, out / "leaderboard.html")
    print(f"Tier 1: {len(master_rows)} backtests. Tier 2 winners: "
          f"bull {sum(1 for v in winners.bullish.values() if v)}/5, bear {sum(1 for v in winners.bearish.values() if v)}/5")
    print(f"Wrote outputs to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifty-zip", default="data/nifty_1min_2017_2026.zip")
    ap.add_argument("--out", default="output")
    ap.add_argument("--every", default="15m")
    ap.add_argument("--no-strict", action="store_true", help="skip unresolved-metric errors")
    ap.add_argument("--source", default="auto", choices=["auto", "parquet", "zip"],
                    help="auto: Parquet if present, else the zip archive")
    ap.add_argument("--split-date", default="2023-01-01",
                    help="Walk-forward split date (YYYY-MM-DD), or 'none'/'full'")
    a = ap.parse_args()
    run(a.nifty_zip, Path(a.out), a.every, strict_mode=not a.no_strict,
        source=a.source, split_date=a.split_date)
