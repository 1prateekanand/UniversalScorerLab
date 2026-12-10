"""Builds every metric column used by rules_config. Rules only fire on metrics that exist here.

Stages: aliases and base indicators, then session levels (Group E), then trend,
momentum, volatility, and volume (which reads the levels). Options fields are
null-filled when the options feed is absent.
"""
import polars as pl
from . import primitives as p
from .library_levels import add_levels, add_derived
from .library_signals import add_signals

# Kept for backward compatibility with older callers and tests.
COMPUTED = {
    "ATR Percentage": lambda: p.atr(14) / pl.col("close") * 100,
    "Bollinger Bandwidth": lambda: p.bandwidth(),
    "Kaufman Efficiency Ratio (KER)": lambda: p.kaufman_er(),
    "RSI": lambda: p.rsi(),
    "MACD": lambda: p.macd_hist(),
    "ROC": lambda: p.roc_pct(),
    "EMA 20": lambda: p.ema("close", 20),
    "EMA 50": lambda: p.ema("close", 50),
    "CMF": lambda: p.cmf(),
    "VWAP (Session VWAP)": lambda: p.session_vwap(),
    "Donchian Breakout Confirmation": lambda: p.donchian_high(20),
}


def compute_all(df: pl.DataFrame) -> pl.DataFrame:
    """Full primitive library. Requires: ts, session, open/high/low/close, raw_*, volume."""
    if "atr14" not in df.columns:
        df = df.with_columns(p.atr(14).alias("atr14"))
    df = add_levels(df)
    df = add_signals(df)
    df = add_derived(df)
    return df


def available(df: pl.DataFrame) -> set[str]:
    return set(df.columns)
