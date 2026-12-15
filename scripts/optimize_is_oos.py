from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import polars as pl

from backtester.engine import BacktestConfig, summarize
from backtester.ensemble import add_composite, select_winners
from data_loader.feeds import build_from_nifty_1min
from indicators.registry import compute_all
from rules_config.loader import load_all
from backtester.ensemble import tier2_run


IS_START = datetime(2017, 4, 3)
OOS_START = datetime(2023, 1, 1)
DATA = ROOT / "data" / "nifty_1min_ohlcv_2015_2026.parquet"

ENTRY_WINDOWS = {
    "full": "full",
    "no_opening": "no_opening",
    "prime": "prime",
    "no_midday": "no_midday",
}


def metric_row(res, cfg):
    s = summarize(res, cfg)
    pf = s["Profit Factor"]
    pf_value = pf if pf != float("inf") else 999999.0
    return {
        "Trades": s["Trade Count"],
        "Win Rate %": s["Win Rate (%)"],
        "Profit Factor": pf_value,
        "Profit Factor Display": "inf" if pf == float("inf") else f"{pf:.3f}",
        "Expectancy pts": s["Expectancy (Pts/Trade)"],
        "Max DD %": s["Max DD (%)"],
        "Net Return %": s["Net Return (%)"],
    }


def load_frames_and_winners():
    base, _ = build_from_nifty_1min(source="parquet", every="15m")
    df = compute_all(base)
    rules = load_all()

    master_path = Path(__file__).resolve().parents[1] / "output" / "master_evaluation.csv"
    if not master_path.exists():
        raise FileNotFoundError(f"{master_path} missing; run main.py --source parquet --split-date 2023-01-01 --out output first")
    master = pl.read_csv(master_path)
    winners = select_winners(master)
    return df, rules, winners


def sweep_side(df, rules, winners, side):
    """Sweep entry windows and stops; partial_atr is the engine's MFE-in-ATR trigger."""
    is_df = df.filter((pl.col("ts") >= IS_START) & (pl.col("ts") < OOS_START))
    oos_df = df.filter((pl.col("ts") >= OOS_START))
    comp_is, _ = add_composite(is_df, winners, rules)
    comp_oos, _ = add_composite(oos_df, winners, rules)

    baseline_cfg = BacktestConfig(mode="tier2", bar_minutes=15)
    baseline_is = tier2_run(comp_is, side, winners, rules, baseline_cfg)

    best = None
    for window_name, window in ENTRY_WINDOWS.items():
        for initial_stop, partial_atr, trail_mult in product([1.25, 1.5, 2.0],
                                                              [1.0, 1.5, 2.0],
                                                              [0.5, 0.75, 1.0]):
            cfg = BacktestConfig(
                mode="tier2",
                bar_minutes=15,
                entry_window=window,
                initial_stop_atr=initial_stop,
                partial_atr=partial_atr,
                trail_mult=trail_mult,
                runner_mult=trail_mult,
            )
            res = tier2_run(comp_is, side, winners, rules, cfg)
            row = metric_row(res, cfg)
            if row["Trades"] < 40:
                continue
            rank = (row["Profit Factor"], row["Expectancy pts"])
            candidate = (rank, window_name, initial_stop, partial_atr, trail_mult, row)
            if best is None or rank > best[0]:
                best = candidate

    if best is None:
        baseline_oos = tier2_run(comp_oos, side, winners, rules, baseline_cfg)
        return {
            "none": True,
            "baseline_is": baseline_is,
            "baseline_oos": baseline_oos,
            "baseline_cfg": baseline_cfg,
        }, baseline_is, comp_oos

    _, window_name, initial_stop, partial_atr, trail_mult, is_row = best
    optimized_cfg = BacktestConfig(
        mode="tier2",
        bar_minutes=15,
        entry_window=ENTRY_WINDOWS[window_name],
        initial_stop_atr=initial_stop,
        partial_atr=partial_atr,
        trail_mult=trail_mult,
        runner_mult=trail_mult,
    )
    return {
        "window": window_name,
        "initial_stop_atr": initial_stop,
        "partial_atr": partial_atr,
        "trail_mult": trail_mult,
        "is": is_row,
        "is_res": tier2_run(comp_is, side, winners, rules, optimized_cfg),
        "oos_res": tier2_run(comp_oos, side, winners, rules, optimized_cfg),
        "baseline_is": baseline_is,
        "baseline_oos": tier2_run(comp_oos, side, winners, rules, baseline_cfg),
        "baseline_cfg": baseline_cfg,
        "optimized_cfg": optimized_cfg,
    }, baseline_is, comp_oos


def print_table(side, result):
    label = "Long" if side == "bullish" else "Short"
    if result is None:
        print(f"{label}: No parameter set met IS Trades >= 40")
        return
    if result.get("none"):
        baseline_is = metric_row(result["baseline_is"], result["baseline_cfg"])
        baseline_oos = metric_row(result["baseline_oos"], result["baseline_cfg"])
        print(f"\n{label}: No optimized parameter set met IS Trades >= 40")
        print(f"{'Side':<8}{'Sample':<8}{'Config':<10}{'Trades':>8}{'Win %':>9}{'PF':>12}"
              f"{'Expectancy':>12}{'Max DD %':>10}{'Net Return %':>14}")
        for sample, row in (("IS", baseline_is), ("OOS", baseline_oos)):
            print(f"{label:<8}{sample:<8}{'Baseline':<10}{row['Trades']:>8}{row['Win Rate %']:>9.2f}"
                  f"{row['Profit Factor Display']:>12}{row['Expectancy pts']:>12.2f}"
                  f"{row['Max DD %']:>10.2f}{row['Net Return %']:>14.2f}")
        print(f"{label:<8}{'IS':<8}{'Optimized':<10}{'N/A':>8}{'N/A':>9}{'N/A':>12}"
              f"{'N/A':>12}{'N/A':>10}{'N/A':>14}")
        print(f"{label:<8}{'OOS':<8}{'Optimized':<10}{'N/A':>8}{'N/A':>9}{'N/A':>12}"
              f"{'N/A':>12}{'N/A':>10}{'N/A':>14}")
        return
    print(f"\n{label} selected IS parameters:")
    print(f"  entry_window={result['window']}, initial_stop_atr={result['initial_stop_atr']}, "
          f"partial_atr={result['partial_atr']}, trail_mult={result['trail_mult']}")

    baseline_is = metric_row(result["baseline_is"], result["baseline_cfg"])
    baseline_oos = metric_row(result["baseline_oos"], result["baseline_cfg"])
    optimized_is = metric_row(result["is_res"], result["optimized_cfg"])
    optimized_oos = metric_row(result["oos_res"], result["optimized_cfg"])

    print(f"{'Side':<8}{'Sample':<8}{'Config':<10}{'Trades':>8}{'Win %':>9}{'PF':>12}"
          f"{'Expectancy':>12}{'Max DD %':>10}{'Net Return %':>14}")
    for sample, config, row in (
        ("IS", "Baseline", baseline_is),
        ("IS", "Optimized", optimized_is),
        ("OOS", "Baseline", baseline_oos),
        ("OOS", "Optimized", optimized_oos),
    ):
        print(f"{label:<8}{sample:<8}{config:<10}{row['Trades']:>8}{row['Win Rate %']:>9.2f}"
              f"{row['Profit Factor Display']:>12}{row['Expectancy pts']:>12.2f}"
              f"{row['Max DD %']:>10.2f}{row['Net Return %']:>14.2f}")


def main():
    df, rules, winners = load_frames_and_winners()
    print("Universe: 5-group NIFTY ensemble (A-E), 15m bars")
    print("IS: 2017-04-03 to 2022-12-31 | OOS: 2023-01-01 to 2026-11-20")
    print("Selection rule: IS Profit Factor then Expectancy, IS Trades >= 40")
    for side in ("bullish", "bearish"):
        result, _, _ = sweep_side(df, rules, winners, side)
        print_table(side, result)


if __name__ == "__main__":
    main()
