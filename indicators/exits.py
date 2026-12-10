"""Tier 1 exit flags: builds per-bar boolean columns from rules_config exit specs.

Signals are evaluated on closed bar t. The engine executes them at bar t+1 open.
Unresolved metrics (not computed yet) are skipped and returned in `unresolved`.
"""
from __future__ import annotations
import polars as pl

from .scorer import _metric  # shared metric resolver

PARTIAL_COL = "x_partial"
FULL_COL = "x_full"
TIGHTEN_COL = "x_tighten"


def _flag_expr(f: dict, have: set[str]) -> pl.Expr | None:
    """None when the metric has no column (unresolved). Null-only columns still resolve."""
    if f["metric"] not in have and f["metric"] not in ("VWAP", "vwap_dist_pct", "close_vs_vwap"):
        return None
    m = _metric(f["metric"])
    v = float(f["value"])
    op = f["op"]
    cond = {"<": m < v, "<=": m <= v, ">": m > v, ">=": m >= v, "==": m == v}[op]
    return cond.fill_null(False)


def _or_block(df: pl.DataFrame, flags: list[dict], unresolved: list[str]) -> pl.Expr:
    have = set(df.columns)
    exprs = []
    for f in flags:
        e = _flag_expr(f, have)
        if e is None:
            unresolved.append(f["metric"])
        else:
            exprs.append(e)
    if not exprs:
        return pl.lit(False)
    return pl.any_horizontal(exprs)


def build_tier1_flags(df: pl.DataFrame, spec: dict, side: str) -> tuple[pl.DataFrame, dict]:
    """spec: a group's exit_rules dict. Returns df with x_full/x_partial/x_tighten and a report."""
    block = spec[side]
    unresolved: list[str] = []
    exprs = {
        FULL_COL: _or_block(df, block.get("exit", {}).get("flags", []), unresolved),
        PARTIAL_COL: _or_block(df, block.get("partial", {}).get("flags", []), unresolved),
        TIGHTEN_COL: _or_block(df, block.get("tighten", {}).get("flags", []), unresolved),
    }
    out = df.with_columns([e.alias(k) for k, e in exprs.items()])
    null_fed = sorted({f["metric"] for k in ("exit", "partial", "tighten")
                       for f in block.get(k, {}).get("flags", [])
                       if f["metric"] in df.columns and df[f["metric"]].null_count() == df.height})
    report = {"unresolved": sorted(set(unresolved)), "null_fed": null_fed, "trail": block.get("trail", {})}
    return out, report
