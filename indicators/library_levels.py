"""Session, pivot, and structure primitives. Group E uses RAW_PRICE columns (raw_*).

Zero look-ahead rules used here:
- Prior-day / prior-week levels come only from completed earlier sessions/weeks.
- Opening Range (first 15m bar, 09:15) is readable from 09:30. Initial Balance
  (first four 15m bars) is readable from 10:15.
- Fractals at centre bar c are readable only from bar c+2.
- Donchian and fib ranges exclude bar t (t-20..t-1).
"""
from __future__ import annotations
from datetime import time
import numpy as np
import polars as pl


def _prior_session_levels(df: pl.DataFrame) -> pl.DataFrame:
    """PDH/PDL/PDC per session, plus PWH/PWL from the completed prior calendar week."""
    daily = (
        df.group_by("session", maintain_order=True)
        .agg(pl.col("raw_high").max().alias("d_high"), pl.col("raw_low").min().alias("d_low"),
             pl.col("raw_close").last().alias("d_close"), pl.col("raw_open").first().alias("d_open"))
        .sort("session")
    )
    daily = daily.with_columns(
        pl.col("session").cast(pl.Date).dt.week().alias("wk"),
        pl.col("session").cast(pl.Date).dt.iso_year().alias("yr"),
    )
    # prior-session values (shift by one completed session)
    daily = daily.with_columns(
        pl.col("d_high").shift(1).alias("PDH"), pl.col("d_low").shift(1).alias("PDL"),
        pl.col("d_close").shift(1).alias("PDC"), pl.col("d_high").shift(1).alias("_ph"),
    )
    weekly = (
        daily.group_by(["yr", "wk"], maintain_order=True)
        .agg(pl.col("d_high").max().alias("w_high"), pl.col("d_low").min().alias("w_low"))
        .sort(["yr", "wk"])
        .with_columns(pl.col("w_high").shift(1).alias("PWH"), pl.col("w_low").shift(1).alias("PWL"))
        .select("yr", "wk", "PWH", "PWL")
    )
    daily = daily.join(weekly, on=["yr", "wk"], how="left")
    # previous completed week for the first session of this week: use prior-week row
    return daily.select("session", "d_open", "PDH", "PDL", "PDC", "PWH", "PWL")


def _cpr_camarilla(levels: pl.DataFrame) -> pl.DataFrame:
    h, l, c = pl.col("PDH"), pl.col("PDL"), pl.col("PDC")
    r = h - l
    p = (h + l + c) / 3
    bc = (h + l) / 2
    tc = (p - bc) + p
    h5 = (h / l) * c
    new = ["cpr_pivot", "cpr_tc", "cpr_bc", "cpr_width_pct", "CAM_H3", "CAM_H4", "CAM_H5", "CAM_L3", "CAM_L4", "CAM_L5"]
    return levels.with_columns(
        p.alias("cpr_pivot"),
        pl.max_horizontal(tc, bc).alias("cpr_tc"), pl.min_horizontal(tc, bc).alias("cpr_bc"),
        ((pl.max_horizontal(tc, bc) - pl.min_horizontal(tc, bc)) / p * 100).alias("cpr_width_pct"),
        (c + r * 1.1 / 4).alias("CAM_H3"), (c + r * 1.1 / 2).alias("CAM_H4"), h5.alias("CAM_H5"),
        (c - r * 1.1 / 4).alias("CAM_L3"), (c - r * 1.1 / 2).alias("CAM_L4"),
        (c - (h5 - c)).alias("CAM_L5"),
    ).select("session", *new)


def _value_area(df: pl.DataFrame) -> pl.DataFrame:
    """Per-session POC / VAH / VAL from a 70% volume-at-price profile on 15m bars.

    Bins use typical price. Sessions with no volume (2017-2025 spot archive) get nulls.
    The profile is built per session, so these are same-day values. add_levels
    shifts them to the following session so they stay look-ahead free.
    """
    rows = []
    for (sess,), g in df.group_by("session", maintain_order=True):
        v = g["volume"].fill_null(0.0).to_numpy()
        if v.sum() <= 0:
            rows.append((sess, None, None, None))
            continue
        tp = ((g["raw_high"] + g["raw_low"] + g["raw_close"]) / 3).to_numpy()
        uniq, inv = np.unique(np.round(tp), return_inverse=True)
        prof = np.bincount(inv, weights=v)
        poc = int(prof.argmax())
        sel, cum = [], 0.0
        for i in np.argsort(-prof):
            sel.append(i)
            cum += prof[i]
            if cum >= 0.7 * v.sum():
                break
        rows.append((sess, float(uniq[poc]), float(uniq[max(sel)]), float(uniq[min(sel)])))
    return pl.DataFrame(rows, schema={"session": pl.Date, "POC": pl.Float64, "VAH": pl.Float64, "VAL": pl.Float64}, orient="row")


def add_levels(df: pl.DataFrame) -> pl.DataFrame:
    df = df.join(_prior_session_levels(df), on="session", how="left")
    df = df.join(_cpr_camarilla(df.select("session", "PDH", "PDL", "PDC").unique("session")),
                 on="session", how="left")
    va = _value_area(df).sort("session").with_columns(
        pl.col("POC").shift(1), pl.col("VAH").shift(1), pl.col("VAL").shift(1))  # prior session only
    df = df.join(va, on="session", how="left")
    prev_close = pl.col("PDC")
    df = df.with_columns(
        pl.col("d_open").first().over("session").alias("_sess_open"),
        ((pl.col("d_open") - prev_close) / prev_close * 100).alias("GAP_PCT"),
    ).with_columns(
        ((pl.col("_sess_open") + prev_close) / 2).alias("GAP_MID"),
    )
    # Opening Range and Initial Balance, locked after their windows close
    t = pl.col("ts").dt.time()
    first_bar_hi = pl.col("raw_high").filter(t == time(9, 15)).first().over("session")
    first_bar_lo = pl.col("raw_low").filter(t == time(9, 15)).first().over("session")
    ib_hi = pl.col("raw_high").filter(t <= time(10, 0)).max().over("session")
    ib_lo = pl.col("raw_low").filter(t <= time(10, 0)).min().over("session")
    df = df.with_columns(
        pl.when(t >= time(9, 30)).then(first_bar_hi).otherwise(None).alias("ORH"),
        pl.when(t >= time(9, 30)).then(first_bar_lo).otherwise(None).alias("ORL"),
        pl.when(t >= time(10, 15)).then(ib_hi).otherwise(None).alias("IBH"),
        pl.when(t >= time(10, 15)).then(ib_lo).otherwise(None).alias("IBL"),
    ).drop("_sess_open")
    # Donchian and swing range exclude bar t
    df = df.with_columns(
        pl.col("raw_high").shift(1).rolling_max(20).alias("DON_HIGH"),
        pl.col("raw_low").shift(1).rolling_min(20).alias("DON_LOW"),
    ).with_columns(
        ((pl.col("DON_HIGH") + pl.col("DON_LOW")) / 2).alias("DON_MID"),
        ((pl.col("raw_close") - pl.col("DON_LOW")) / (pl.col("DON_HIGH") - pl.col("DON_LOW"))).alias("DON_POSITION"),
        (pl.col("DON_HIGH") - 0.618 * (pl.col("DON_HIGH") - pl.col("DON_LOW"))).alias("FIB_618"),
        (pl.col("DON_HIGH") - 0.786 * (pl.col("DON_HIGH") - pl.col("DON_LOW"))).alias("FIB_786"),
        (pl.col("DON_HIGH") - 0.214 * (pl.col("DON_HIGH") - pl.col("DON_LOW"))).alias("FIB_214"),
        ((pl.col("DON_HIGH") - pl.col("raw_close")) / (pl.col("DON_HIGH") - pl.col("DON_LOW")) * 100).alias("FIB_RETRACE_PCT"),
    )
    return add_fractals(df)


def add_fractals(df: pl.DataFrame) -> pl.DataFrame:
    """5-bar Williams fractals, readable only from bar c+2 (shift of 2 on the centre bar)."""
    lo, hi = pl.col("raw_low"), pl.col("raw_high")
    # centre c is 2 rows back at decision bar t = c + 2
    c_lo = lo.shift(2)
    c_hi = hi.shift(2)
    is_low = (c_lo < lo.shift(3)) & (c_lo < lo.shift(4)) & (c_lo < lo.shift(1)) & (c_lo < lo)
    is_high = (c_hi > hi.shift(3)) & (c_hi > hi.shift(4)) & (c_hi > hi.shift(1)) & (c_hi > hi)
    df = df.with_columns(is_low.fill_null(False).alias("_fr_low"), is_high.fill_null(False).alias("_fr_high"),
                         c_lo.alias("_fr_low_px"), c_hi.alias("_fr_high_px"))
    # Track last and previous confirmed fractals row by row (state only moves forward)
    fl, fh = df["_fr_low"].to_list(), df["_fr_high"].to_list()
    pl_, ph_ = df["_fr_low_px"].to_list(), df["_fr_high_px"].to_list()
    n = df.height
    last_l = prev_l = last_h = prev_h = None
    out = {k: [None] * n for k in ("LAST_SWING_LOW", "LAST_SWING_HIGH", "HL_HOLD_FLAG", "LH_HOLD_FLAG")}
    for i in range(n):
        if fl[i] and pl_[i] is not None:
            prev_l, last_l = last_l, pl_[i]
        if fh[i] and ph_[i] is not None:
            prev_h, last_h = last_h, ph_[i]
        out["LAST_SWING_LOW"][i] = last_l
        out["LAST_SWING_HIGH"][i] = last_h
        out["HL_HOLD_FLAG"][i] = 1 if (last_l is not None and prev_l is not None and last_l > prev_l) else 0
        out["LH_HOLD_FLAG"][i] = 1 if (last_h is not None and prev_h is not None and last_h < prev_h) else 0
    return df.with_columns([pl.Series(k, v, dtype=pl.Float64 if "FLAG" not in k else pl.Int8) for k, v in out.items()]).drop(
        "_fr_low", "_fr_high", "_fr_low_px", "_fr_high_px")


# Level columns that rules compare the close against. Each gets
# CLOSE_MINUS_<L>, CLOSE_MINUS_<L>_PCT, and CLOSE_GE_<L> / CLOSE_LE_<L> as needed.
LEVELS = ["CAM_H3", "CAM_H4", "CAM_H5", "CAM_L3", "CAM_L4", "CAM_L5", "CPR_PIVOT", "CPR_TC", "CPR_BC",
          "DON_HIGH", "DON_LOW", "FIB_618", "GAP_MID", "IBH", "IBL", "LAST_SWING_HIGH", "LAST_SWING_LOW",
          "ORH", "ORL", "PDH", "PDL", "PWH", "PWL", "POC", "VAH", "VAL", "MAX_PAIN", "AVWAP"]


def add_derived(df: pl.DataFrame) -> pl.DataFrame:
    """Close-versus-level forms, aliases, and extension/position metrics."""
    df = df.with_columns(
        pl.col("cpr_pivot").alias("CPR_PIVOT"),
        pl.col("cpr_tc").alias("CPR_TC"),
        pl.col("cpr_bc").alias("CPR_BC"),
        pl.col("VWAP (Session VWAP)").alias("VWAP"),
        pl.col("close").rolling_mean(20).alias("MB"),
    )
    c = pl.col("close")
    exprs = []
    for L in LEVELS:
        if L not in df.columns:
            continue
        lv = pl.col(L)
        exprs.append((c - lv).alias(f"CLOSE_MINUS_{L}"))
        exprs.append(((c - lv) / lv * 100).alias(f"CLOSE_MINUS_{L}_PCT"))
        exprs.append((c >= lv).cast(pl.Float64).alias(f"CLOSE_GE_{L}"))
        exprs.append((c <= lv).cast(pl.Float64).alias(f"CLOSE_LE_{L}"))
    df = df.with_columns(exprs)
    # VWAP and other non-level comparisons used by rules
    df = df.with_columns(
        (c - pl.col("MB")).alias("CLOSE_MINUS_MB"),
        pl.when(c >= pl.col("IBH")).then((c - pl.col("IBH")) / pl.col("IBH") * 100)
          .when(c <= pl.col("IBL")).then((c - pl.col("IBL")) / pl.col("IBL") * 100).otherwise(0.0).alias("IB_EXT_PCT"),
        pl.when(c >= pl.col("VAH")).then((c - pl.col("VAH")) / pl.col("VAH") * 100)
          .when(c <= pl.col("VAL")).then((c - pl.col("VAL")) / pl.col("VAL") * 100).otherwise(0.0).alias("VA_EXT_PCT"),
        ((c - pl.col("ORL")) / (pl.col("ORH") - pl.col("ORL"))).alias("OR_POSITION"),
    )
    return df
