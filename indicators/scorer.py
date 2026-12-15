"""Scores one indicator side (bullish or bearish) from its YAML rule block.

Each rule returns a per-bar points expression. The indicator score is the sum,
clipped to 0-100. Vetoes and exits are separate boolean columns; they never
change the score itself.
"""
from __future__ import annotations
import polars as pl

from .registry import COMPUTED


def _metric(name: str) -> pl.Expr:
    """Metric columns are produced by indicators.registry.compute_all.

    VWAP distance helpers are built from VWAP columns when a name is not a plain column.
    """
    if name == "VWAP":
        return pl.col("VWAP (Session VWAP)")
    if name == "vwap_dist_pct":
        return (pl.col("close") - pl.col("VWAP (Session VWAP)")) / pl.col("VWAP (Session VWAP)") * 100
    if name == "close_vs_vwap":
        return pl.col("close") - pl.col("VWAP (Session VWAP)")
    return pl.col(name)


def _value(v) -> pl.Expr:
    # a value may reference a column (e.g. VWAP) or be a literal
    if isinstance(v, str):
        return _metric(v)
    return pl.lit(float(v))


def _tier_points(rule: dict, m: pl.Expr) -> pl.Expr:
    expr = pl.lit(0.0)
    # Tiers are checked in listed order; first match wins.
    for t in reversed(rule["tiers"]):
        cond = m >= t["min"] if "min" in t else m <= t["max"]
        expr = pl.when(cond).then(float(t["pts"])).otherwise(expr)
    return expr


def _rule_points(rule: dict, direction_up: bool) -> pl.Expr:
    kind = rule["type"]
    pts = float(rule.get("pts", 0))
    if kind == "tier":
        return _tier_points(rule, _metric(rule["metric"]))

    m = _metric(rule["metric"])
    level = _value(rule.get("level", 0.0))
    if kind == "fresh_cross":
        cross = _cross(m, level, direction_up)
        n = int(rule["within"])
        hit = cross.cast(pl.Int8).rolling_max(n)  # window t-(n-1)..t inclusive
        return pl.when(hit == 1).then(pts).otherwise(0.0)
    if kind == "holding_credit":
        cross = _cross(m, level, direction_up).cast(pl.Int8)
        n = int(rule.get("after_cross_bars", 8))
        recent = pl.lit(False)
        for i in range(1, n + 1):
            same_session = pl.col("session").eq(pl.col("session").shift(i)).fill_null(False)
            recent = recent | (cross.shift(i).fill_null(0).eq(1) & same_session)
        advancing = (m > m.shift(1)) if direction_up else (m < m.shift(1))
        ok = recent & advancing if rule.get("must_advance", True) else recent
        return pl.when(ok).then(pts).otherwise(0.0)
    if kind == "monotonic":
        b = int(rule.get("bars", 3))
        if direction_up:
            ok = m > m.shift(1)
            for i in range(2, b):
                ok = ok & (m.shift(i - 1) > m.shift(i))
        else:
            ok = m < m.shift(1)
            for i in range(2, b):
                ok = ok & (m.shift(i - 1) < m.shift(i))
        return pl.when(ok.fill_null(False)).then(pts).otherwise(0.0)
    raise ValueError(f"unknown rule type {kind}")


def _cross(m: pl.Expr, level: pl.Expr, up: bool) -> pl.Expr:
    if up:
        return (m.shift(1) <= level) & (m > level)
    return (m.shift(1) >= level) & (m < level)


def _flag(cond: dict) -> pl.Expr:
    m = _metric(cond["metric"])
    v = _value(cond["value"])
    if "rel_to" in cond:
        v = v * _metric(cond["rel_to"])
    op = cond["op"]
    return {"<": m < v, "<=": m <= v, ">": m > v, ">=": m >= v}[op].fill_null(False)


def score_side(block: dict, direction_up: bool, name: str) -> tuple[list[pl.Expr], pl.Expr, pl.Expr, pl.Expr]:
    """Stateless scoring; structural exit resets remain enforced by the backtester.
    Holding/fresh-cross windows are masked to the current trading session.
    """
    rules = block["rules"]
    total_pts = sum(r["pts"] for r in rules)
    if total_pts != 100:
        raise ValueError(f"{name}: sub-rule points sum to {total_pts}, must be 100")
    points = [_rule_points(r, direction_up).alias(f"{name}__{r['id']}") for r in rules]
    score = pl.sum_horizontal(points).clip(0, 100)
    if block.get("gate"):
        # Direction Gate (Group C): unscored; a failed gate zeroes the whole score.
        score = pl.when(_flag(block["gate"])).then(score).otherwise(0.0)
    score = score.alias(name)
    veto = pl.any_horizontal([_flag(v) for v in block.get("vetoes", [])]) if block.get("vetoes") else pl.lit(False)
    exit_ = _flag(block["exit"]) if block.get("exit") else pl.lit(False)
    return points, score, veto.alias(f"{name}__veto"), exit_.alias(f"{name}__exit")
