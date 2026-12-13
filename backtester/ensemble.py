"""500-point ensemble: group winners, composite scores, entry filter, and Tier 2 runs.

Winner selection (Tier 1 master results, per group and side):
  filter Trade Count >= MIN_TRADES, then rank by (Profit Factor, Expectancy, Sharpe).

Composite: Bull% = sum(winner bullish scores) / (100 * number of active groups).
Entry at closed bar t, executed at t+1 open:
  long:  Bull% >= TL and Bull% - Bear% >= 0.25, no bullish veto, no structural exit at t.
  short: Bear% >= TS and Bear% - Bull% >= 0.25, no bearish veto, no structural exit at t.
Tier 2 exits: group D/E structural flips, decay Bull%/Bear% < 0.45, climax/target partial
from groups B/C/E, fractal trail from LAST_SWING_LOW/HIGH, stagnation, and 15:15 square-off.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import polars as pl

from indicators.scorer import score_side
from indicators.exits import build_tier1_flags
from backtester.engine import BacktestConfig, run_backtest, Result

GROUPS = ["Trend", "Momentum", "Volatility", "Volume & Order Flow", "Market Structure & Price Action"]
MIN_TRADES = 30
TL_LONG, TS_SHORT, SPREAD, DECAY = 0.75, 0.72, 0.25, 0.45


@dataclass
class Winners:
    bullish: dict[str, str | None] = field(default_factory=dict)   # group -> indicator
    bearish: dict[str, str | None] = field(default_factory=dict)


MIN_COVERAGE = 80.0


def select_winners(master: pl.DataFrame, min_trades: int = MIN_TRADES,
                   min_coverage: float = MIN_COVERAGE) -> Winners:
    """Top indicator per (group, side) by (Profit Factor, Expectancy, Sharpe).

    Eligibility: Trade Count >= min_trades AND Min Score Coverage >= min_coverage.
    Coverage stops indicators whose inputs exist only for a short window (for example,
    volume-based rules that are only populated in 2026) from winning on a thin sample.
    """
    w = Winners()
    if "Sample" in master.columns:
        master = master.filter(pl.col("Sample") == "IS") if "IS" in master["Sample"].to_list() else master
    for side, bucket in (("Bullish", w.bullish), ("Bearish", w.bearish)):
        for g in GROUPS:
            sub = master.filter((pl.col("Group") == g) & (pl.col("Side") == side)
                                & (pl.col("Trade Count") >= min_trades)
                                & (pl.col("Min Score Coverage (%)") >= min_coverage))
            if sub.height == 0:
                bucket[g] = None
                continue
            stat_col = "Trade t-stat" if "Trade t-stat" in sub.columns else "Sharpe"
            top = sub.sort(["Profit Factor", "Expectancy (Pts/Trade)", stat_col],
                           descending=True, nulls_last=True).row(0, named=True)
            bucket[g] = top["Indicator"]
    return w


def _flags(df: pl.DataFrame, name: str, side: str, rules: dict, group: str) -> pl.DataFrame:
    """Adds <prefix>x_full / x_partial with a per-winner prefix so the five groups can coexist."""
    out, _ = build_tier1_flags(df, {side: rules[name][side]["exit_rules"]}, side)
    pre = f"{side[:4]}_{group[:4]}_"
    return out.rename({"x_full": pre + "x_full", "x_partial": pre + "x_partial",
                       "x_tighten": pre + "x_tighten"})


def add_composite(df: pl.DataFrame, winners: Winners, rules: dict) -> tuple[pl.DataFrame, dict]:
    """Adds ENS_BULL_PCT, ENS_BEAR_PCT, veto columns, and per-side structural/partial flags."""
    info = {"bull_active": 0, "bear_active": 0}
    bull_cols, bear_cols, bull_veto, bear_veto = [], [], [], []
    partial_cols, struct_cols = {"bullish": [], "bearish": []}, {"bullish": [], "bearish": []}
    for side_name, cols, vetos, cols_sel in (("bullish", bull_cols, bull_veto, winners.bullish),
                                             ("bearish", bear_cols, bear_veto, winners.bearish)):
        for g in GROUPS:
            name = cols_sel.get(g)
            if not name:
                continue
            key = f"{name}|{side_name}"
            _, score, veto, _ = score_side(rules[name][side_name], side_name == "bullish", key)
            df = df.with_columns(score.alias(f"S_{side_name}_{g[:4]}"), veto.alias(f"V_{side_name}_{g[:4]}"))
            cols.append(f"S_{side_name}_{g[:4]}")
            vetos.append(f"V_{side_name}_{g[:4]}")
            df = _flags(df, name, side_name, rules, g)
            pre = f"{side_name[:4]}_{g[:4]}_"
            if g in ("Volume & Order Flow", "Market Structure & Price Action"):
                struct_cols[side_name].append(pre + "x_full")
            if g in ("Momentum", "Volatility", "Market Structure & Price Action"):
                partial_cols[side_name].append(pre + "x_partial")
    n_bull, n_bear = len(bull_cols), len(bear_cols)
    info.update(bull_active=n_bull, bear_active=n_bear)
    bull_raw = pl.sum_horizontal([pl.col(c) for c in bull_cols]) if bull_cols else pl.lit(0.0)
    bear_raw = pl.sum_horizontal([pl.col(c) for c in bear_cols]) if bear_cols else pl.lit(0.0)
    df = df.with_columns(
        (bull_raw / (100.0 * max(n_bull, 1))).alias("ENS_BULL_PCT"),
        (bear_raw / (100.0 * max(n_bear, 1))).alias("ENS_BEAR_PCT"),
        (pl.any_horizontal([pl.col(c) for c in bull_veto]) if bull_veto else pl.lit(False)).fill_null(False).alias("ENS_BULL_VETO"),
        (pl.any_horizontal([pl.col(c) for c in bear_veto]) if bear_veto else pl.lit(False)).fill_null(False).alias("ENS_BEAR_VETO"),
    )
    struct_l = pl.any_horizontal([pl.col(c) for c in struct_cols["bullish"]]) if struct_cols["bullish"] else pl.lit(False)
    struct_s = pl.any_horizontal([pl.col(c) for c in struct_cols["bearish"]]) if struct_cols["bearish"] else pl.lit(False)
    part_l = pl.any_horizontal([pl.col(c) for c in partial_cols["bullish"]]) if partial_cols["bullish"] else pl.lit(False)
    part_s = pl.any_horizontal([pl.col(c) for c in partial_cols["bearish"]]) if partial_cols["bearish"] else pl.lit(False)
    df = df.with_columns(
        (struct_l.fill_null(False) | (pl.col("ENS_BULL_PCT") < DECAY)).alias("ENS_EXIT_LONG"),
        (struct_s.fill_null(False) | (pl.col("ENS_BEAR_PCT") < DECAY)).alias("ENS_EXIT_SHORT"),
        part_l.fill_null(False).alias("ENS_PARTIAL_LONG"),
        part_s.fill_null(False).alias("ENS_PARTIAL_SHORT"),
    )
    return df, info


def tier2_run(df: pl.DataFrame, side: str, winners: Winners, rules: dict,
              cfg: BacktestConfig | None = None) -> Result:
    """Runs one Tier 2 side (long or short) on a frame that already has composite columns."""
    long = side == "bullish"
    thr = TL_LONG if long else TS_SHORT
    pct, opp = ("ENS_BULL_PCT", "ENS_BEAR_PCT") if long else ("ENS_BEAR_PCT", "ENS_BULL_PCT")
    veto = "ENS_BULL_VETO" if long else "ENS_BEAR_VETO"
    exit_col = "ENS_EXIT_LONG" if long else "ENS_EXIT_SHORT"
    part_col = "ENS_PARTIAL_LONG" if long else "ENS_PARTIAL_SHORT"
    sig = (
        (pl.col(pct) >= thr) & ((pl.col(pct) - pl.col(opp)) >= SPREAD)
        & (~pl.col(veto)) & (~pl.col(exit_col)).fill_null(True)
    )
    fr = "LAST_SWING_LOW" if long else "LAST_SWING_HIGH"
    run_df = df.with_columns(
        sig.fill_null(False).alias("_ens_sig"),
        pl.col(exit_col).alias("x_full"),
        pl.col(part_col).alias("x_partial"),
        pl.col(fr).alias("fractal_stop"),
    )
    cfg = cfg or BacktestConfig(mode="tier2")
    return run_backtest(run_df, "_ens_sig", side, cfg)
