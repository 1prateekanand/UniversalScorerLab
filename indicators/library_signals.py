"""Trend, momentum, volatility, and volume primitives on ADJUSTED_FUTURES (spot proxy here).

Options-feed fields (VIX, straddle, PCR, basis, ADR, OI) are null in this build,
so they are registered with nulls. Rules that use them never fire.
Every rolling window excludes bar t unless noted.
"""
from __future__ import annotations
import numpy as np
import polars as pl
from .primitives import atr as atr_expr, ema, rsi, macd_hist, bandwidth, kaufman_er, cmf, session_vwap


def _loop_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, a: np.ndarray, mult: float = 3.0):
    """Returns (direction, band). direction +1 bullish, -1 bearish. Uses bar t values only."""
    n = len(c)
    up = (h + l) / 2 + mult * a
    dn = (h + l) / 2 - mult * a
    valid = np.flatnonzero(~np.isnan(a))
    seed = int(valid[0]) if valid.size else n
    direc = np.full(n, np.nan)
    if seed >= n:
        return direc, np.full(n, np.nan)
    direc[:seed] = np.nan
    direc[seed] = 1
    final_up, final_dn = up.copy(), dn.copy()
    for i in range(seed + 1, n):
        if np.isnan(a[i]):
            direc[i] = direc[i - 1]
            continue
        final_up[i] = up[i] if (up[i] < final_up[i - 1] or c[i - 1] > final_up[i - 1]) else final_up[i - 1]
        final_dn[i] = dn[i] if (dn[i] > final_dn[i - 1] or c[i - 1] < final_dn[i - 1]) else final_dn[i - 1]
        if direc[i - 1] == 1 and c[i] < final_dn[i]:
            direc[i] = -1
        elif direc[i - 1] == -1 and c[i] > final_up[i]:
            direc[i] = 1
        else:
            direc[i] = direc[i - 1]
    band = np.where(direc == 1, final_dn, final_up)
    return direc, band


def _supertrend_cols(df: pl.DataFrame, suffix: str, group_col: str | None = None) -> pl.DataFrame:
    h, l, c, a = (df[k].to_numpy().astype(float) for k in ("high", "low", "close", "atr14"))
    d, b = _loop_supertrend(h, l, c, a)
    return df.with_columns(pl.Series(f"ST_DIR{suffix}", d, dtype=pl.Float64),
                           pl.Series(f"_ST_BAND{suffix}", b, dtype=pl.Float64))


def _linreg(y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling OLS over the previous n bars ending at t (window t-n+1..t). Returns (slope, r2)."""
    slope = np.full(len(y), np.nan)
    r2 = np.full(len(y), np.nan)
    if len(y) < n:
        return slope, r2
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(y, n)
    x = np.arange(n, dtype=float)
    xm = x.mean()
    ym = w.mean(axis=1)
    cov = ((x - xm) * (w - ym[:, None])).sum(axis=1)
    varx = ((x - xm) ** 2).sum()
    s = cov / varx
    fit = ym[:, None] + s[:, None] * (x - xm)
    ss_res = ((w - fit) ** 2).sum(axis=1)
    ss_tot = ((w - ym[:, None]) ** 2).sum(axis=1)
    r = 1 - np.where(ss_tot > 0, ss_res / ss_tot, 0)
    slope[n - 1:] = s
    r2[n - 1:] = r
    return slope, r2


def _percentile_rank(x: np.ndarray, n: int) -> np.ndarray:
    """Share of the prior n values (t-n..t-1) strictly below x_t, in 0..100."""
    out = np.full(len(x), np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    if len(x) <= n:
        return out
    w = sliding_window_view(x, n)[:-1]          # windows ending at t-1 for t = n..len-1
    cur = x[n:]
    out[n:] = (w < cur[:, None]).mean(axis=1) * 100
    return out


def _heikin_ashi(o, h, l, c):
    hc = (o + h + l + c) / 4
    ho = np.empty_like(hc)
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, len(hc)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    hh = np.maximum.reduce([h, ho, hc])
    ll = np.minimum.reduce([l, ho, hc])
    return ho, hc, hh, ll


def add_signals(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        pl.when(pl.col("volume").is_not_null() & (pl.col("volume") > 0))
        .then(pl.col("volume"))
        .otherwise(None)
        .alias("volume")
    )
    if "atr14" not in df.columns:
        df = df.with_columns(atr_expr(14).alias("atr14"))
    c = pl.col("close")
    df = df.with_columns(
        # ---- aliases used by rule YAML
        pl.col("raw_close").alias("CLOSE_RAW"),
        pl.col("close").alias("CLOSE"),
        pl.col("atr14").alias("ATR14"),
        (pl.col("atr14") / c * 100).alias("ATR_PCT"),
        ema("close", 20).alias("EMA20"), ema("close", 50).alias("EMA50"),
        (c - ema("close", 20)).alias("CLOSE_MINUS_EMA20"),
        (c - ema("close", 50)).alias("CLOSE_MINUS_EMA50"),
        ((c - ema("close", 20)) / ema("close", 20) * 100).alias("EMA20_DIST_PCT"),
        ((c - ema("close", 50)) / ema("close", 50) * 100).alias("EMA50_DIST_PCT"),
        ((ema("close", 9) - ema("close", 21)) / c * 100).alias("EMA9_21_SPREAD_PCT"),
        rsi("close", 14).alias("RSI"),
        macd_hist("close").alias("MACD_HIST"),
        pl.col("close").pct_change().mul(100).alias("CLOSE_CHG_PCT"),
    )
    # MACD shrink/rise flags (2 consecutive bars)
    h0, h1, h2 = pl.col("MACD_HIST"), pl.col("MACD_HIST").shift(1), pl.col("MACD_HIST").shift(2)
    df = df.with_columns(
        ((h0 < h1) & (h1 < h2)).cast(pl.Float64).fill_null(0).alias("MACD_HIST_SHRINK_2"),
        ((h0 > h1) & (h1 > h2)).cast(pl.Float64).fill_null(0).alias("MACD_HIST_RISE_2"),
        ((c / c.shift(12) - 1) * 100).alias("ROC"),
    )
    # Elder impulse: EMA13 slope and MACD hist slope
    e13 = ema("close", 13)
    e13_up = e13 > e13.shift(1)
    e13_dn = e13 < e13.shift(1)
    m_up = pl.col("MACD_HIST") > pl.col("MACD_HIST").shift(1)
    m_dn = pl.col("MACD_HIST") < pl.col("MACD_HIST").shift(1)
    df = df.with_columns(
        pl.when(e13_up & m_up).then(1.0).when(e13_dn & m_dn).then(-1.0).otherwise(0.0).alias("ELDER_STATE")
    )
    # Stochastic RSI (14, smoothed K 3)
    rmin = pl.col("RSI").rolling_min(14)
    rmax = pl.col("RSI").rolling_max(14)
    stoch = ((pl.col("RSI") - rmin) / (rmax - rmin) * 100).rolling_mean(3)
    df = df.with_columns(stoch.alias("STOCH_RSI_K"))
    k = pl.col("STOCH_RSI_K")
    df = df.with_columns(
        ((k.shift(1) > 80) & (k < k.shift(1))).cast(pl.Float64).fill_null(0).alias("STOCH_RSI_HOOK_DOWN_FROM_80"),
        ((k.shift(1) < 20) & (k > k.shift(1))).cast(pl.Float64).fill_null(0).alias("STOCH_RSI_HOOK_UP_FROM_20"),
    )
    # ---- Trend: DI / ADX (Wilder, alpha 1/14)
    up_move = pl.col("high") - pl.col("high").shift(1)
    dn_move = pl.col("low").shift(1) - pl.col("low")
    plus_dm = pl.when((up_move > dn_move) & (up_move > 0)).then(up_move).otherwise(0.0)
    minus_dm = pl.when((dn_move > up_move) & (dn_move > 0)).then(dn_move).otherwise(0.0)
    atr_w = pl.col("atr14")
    df = df.with_columns(
        (plus_dm.ewm_mean(alpha=1 / 14, adjust=False) / atr_w * 100).alias("PLUS_DI"),
        (minus_dm.ewm_mean(alpha=1 / 14, adjust=False) / atr_w * 100).alias("MINUS_DI"),
    )
    df = df.with_columns((pl.col("PLUS_DI") - pl.col("MINUS_DI")).alias("DI_DIFF"))
    dx = ((pl.col("PLUS_DI") - pl.col("MINUS_DI")).abs() / (pl.col("PLUS_DI") + pl.col("MINUS_DI")) * 100)
    df = df.with_columns(dx.ewm_mean(alpha=1 / 14, adjust=False).alias("ADX"))
    df = df.with_columns((pl.col("ADX") - pl.col("ADX").shift(3)).alias("ADX_ACCEL"))
    # ---- Supertrend (10, 3) and Chandelier (22, 3 ATR)
    df = _supertrend_cols(df, "")
    df = df.with_columns(
        ((pl.col("close") - pl.col("_ST_BAND")) / pl.col("close") * 100).alias("ST_DIST_PCT")
    ).drop("_ST_BAND")
    df = df.with_columns(
        (pl.col("raw_high").rolling_max(22) - 3 * pl.col("atr14")).alias("CHAND_LONG"),
        (pl.col("raw_low").rolling_min(22) + 3 * pl.col("atr14")).alias("CHAND_SHORT"),
    ).with_columns(
        ((pl.col("close") - pl.col("CHAND_LONG")) / pl.col("close") * 100).alias("CHAND_LONG_DIST_PCT"),
        ((pl.col("close") - pl.col("CHAND_SHORT")) / pl.col("close") * 100).alias("CHAND_SHORT_DIST_PCT"),
        (pl.col("close") - pl.col("CHAND_LONG")).alias("CLOSE_MINUS_CHAND_LONG"),
        (pl.col("close") - pl.col("CHAND_SHORT")).alias("CLOSE_MINUS_CHAND_SHORT"),
    )
    # 1H and daily supertrend read the completed higher-timeframe bar (shift 1)
    df = _add_mtf_trend(df)
    # ---- Linear regression over 20 bars (excluding nothing: window ends at t)
    close = df["close"].to_numpy().astype(float)
    slope, r2 = _linreg(close, 20)
    df = df.with_columns(
        pl.Series("LINREG_SLOPE_PCT", np.where(np.isnan(slope), np.nan, slope / close * 100)),
        pl.Series("LINREG_R2", r2),
    ).with_columns(
        pl.col("LINREG_SLOPE_PCT").sign().alias("LINREG_SLOPE_SIGN"),
    )
    # ---- Heikin-Ashi
    ho, hc, hh, ll = _heikin_ashi(*(df[k].to_numpy().astype(float) for k in ("open", "high", "low", "close")))
    body = (hc - ho) / hc * 100
    upper = (hh - np.maximum(ho, hc)) / hc * 100
    lower = (np.minimum(ho, hc) - ll) / hc * 100
    df = df.with_columns(
        pl.Series("HA_BODY_PCT", body), pl.Series("HA_UPPER_WICK_PCT", upper), pl.Series("HA_LOWER_WICK_PCT", lower),
    )
    return add_volatility_volume(df)


def _add_mtf_trend(df: pl.DataFrame) -> pl.DataFrame:
    """ST direction on 1H and daily bars, shifted one completed bar; MTF score in [-1, 1]."""
    base = df.select("ts", "open", "high", "low", "close", "atr14")
    hour = (base.group_by_dynamic("ts", every="1h", closed="left", label="left")
            .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
                 pl.col("close").last(), pl.col("atr14").last()).drop_nulls())
    hour = _supertrend_cols(hour, "_1H").with_columns(pl.col("ST_DIR_1H").shift(1))
    day = (base.group_by_dynamic("ts", every="1d", closed="left", label="left")
           .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
                pl.col("close").last(), pl.col("atr14").last()).drop_nulls())
    day = _supertrend_cols(day, "_1D").with_columns(pl.col("ST_DIR_1D").shift(1))
    df = df.with_columns(pl.col("ts").dt.truncate("1h").alias("_h"), pl.col("ts").dt.truncate("1d").alias("_d"))
    hour = hour.select(pl.col("ts").alias("_h"), "ST_DIR_1H")
    day = day.select(pl.col("ts").alias("_d"), "ST_DIR_1D")
    df = df.join(hour, on="_h", how="left").join(day, on="_d", how="left").drop("_h", "_d")
    df = df.with_columns(
        pl.col("ST_DIR_1H").fill_null(0.0), pl.col("ST_DIR_1D").fill_null(0.0),
        pl.col("ST_DIR").alias("ST_DIR_15M"),
    ).with_columns(
        (pl.col("ST_DIR_15M") + pl.col("ST_DIR_1H") + pl.col("ST_DIR_1D")).alias("MTF_TREND_SCORE"),
    ).with_columns((pl.col("MTF_TREND_SCORE") / 3).alias("ST_DIR_MTF_SCORE"))
    return df


def add_volatility_volume(df: pl.DataFrame) -> pl.DataFrame:
    c = pl.col("close")
    bw = bandwidth("close", 20, 2.0)
    df = df.with_columns(bw.alias("BANDWIDTH"), kaufman_er("close", 10).alias("KER"),
                         session_vwap().alias("VWAP (Session VWAP)"))
    df = df.with_columns(
        pl.col("BANDWIDTH").alias("BW"),
        pl.col("BANDWIDTH").shift(1).rolling_max(20).alias("BW_HIGH_20"),
        (pl.col("BANDWIDTH") - pl.col("BANDWIDTH").shift(1).rolling_mean(10)).alias("BW_MINUS_SMA10"),
    ).with_columns(
        (pl.col("BANDWIDTH") - pl.col("BANDWIDTH").shift(1).rolling_mean(10)).alias("BANDWIDTH_MINUS_SMA10"),
        (pl.col("BANDWIDTH") > 1.25 * pl.col("BW_HIGH_20")).cast(pl.Float64).fill_null(0).alias("BW_BLOWOFF"),
        pl.Series("BW_PERCENTILE_20", _percentile_rank(df["BANDWIDTH"].to_numpy().astype(float), 20)),
    )
    # CHOP(14) and KER(10) are standard
    hh14, ll14 = pl.col("raw_high").rolling_max(14), pl.col("raw_low").rolling_min(14)
    df = df.with_columns(
        (100 * (pl.col("atr14").rolling_sum(14) / (hh14 - ll14)).log10() / np.log10(14)).alias("CHOP"),
    )
    # TTM squeeze: Keltner(20, 1.5 ATR10) vs Bollinger(20, 2)
    mid = c.rolling_mean(20)
    sd = c.rolling_std(20)
    kc_mid = ema("close", 20)
    kc_w = 1.5 * pl.col("atr14")
    on = ((mid + 2 * sd) < (kc_mid + kc_w)) & ((mid - 2 * sd) > (kc_mid - kc_w))
    df = df.with_columns(on.fill_null(False).alias("_sq_on"))
    df = df.with_columns(
        (pl.col("_sq_on").shift(1).fill_null(False) & (~pl.col("_sq_on"))).cast(pl.Float64).alias("SQUEEZE_RELEASE_SCORE"),
        (c - ((pl.col("raw_high").rolling_max(20) + pl.col("raw_low").rolling_min(20)) / 2 + mid) / 2).alias("TTM_MOM"),
    ).drop("_sq_on")
    # ---- Volume (futures volume only; null in 2017-2025 archive)
    v = pl.col("volume")
    vwap = pl.col("VWAP (Session VWAP)")
    tp = (pl.col("high") + pl.col("low") + pl.col("close")) / 3
    df = df.with_columns(
        (c - vwap).alias("CLOSE_MINUS_VWAP"),
        (
            pl.when(vwap.is_not_null() & (vwap.abs() > 0))
            .then((c - vwap) / vwap * 100)
            .otherwise(None)
            .fill_nan(None)
        ).alias("vwap_dist_pct"),
        (c - vwap).alias("close_vs_vwap"),
        (
            pl.when(vwap.is_not_null() & (vwap.abs() > 0))
            .then((c - vwap) / vwap * 100)
            .otherwise(None)
            .fill_nan(None)
        ).alias("VWAP_DIST_PCT"),
        (pl.col("close") - pl.col("VWAP (Session VWAP)")).alias("_vwap_diff"),
    ).drop("_vwap_diff")
    cum_volume = v.cum_sum().over("session")
    sd_vwap = (
        pl.when(cum_volume.is_not_null() & (cum_volume > 0))
        .then(((tp - vwap) ** 2 * v).cum_sum().over("session") / cum_volume)
        .otherwise(None)
        .fill_nan(None)
    )
    df = df.with_columns(
        (sd_vwap.clip(lower_bound=0).sqrt()).alias("_vwap_sd"),
    ).with_columns(
        (
            pl.when(pl.col("_vwap_sd").is_not_null() & (pl.col("_vwap_sd") > 0))
            .then((c - vwap) / pl.col("_vwap_sd"))
            .otherwise(None)
            .fill_nan(None)
        ).alias("VWAP_SD_Z"),
        cmf(20).alias("CMF"),
        (v.ewm_mean(span=5, adjust=False) - v.ewm_mean(span=20, adjust=False)).alias("_vo"),
        v.rolling_mean(20).shift(1).alias("_vavg"),
    ).with_columns(
        (
            pl.when(
                pl.col("_vo").is_not_null()
                & v.ewm_mean(span=20, adjust=False).is_not_null()
                & (v.ewm_mean(span=20, adjust=False) > 0)
            )
            .then(pl.col("_vo") / v.ewm_mean(span=20, adjust=False) * 100)
            .otherwise(None)
            .fill_nan(None)
        ).alias("VOL_OSC"),
        (
            pl.when(pl.col("_vavg").is_not_null() & (pl.col("_vavg") > 0))
            .then(v / pl.col("_vavg"))
            .otherwise(None)
            .fill_nan(None)
        ).alias("RVOL"),
    ).drop("_vo", "_vavg", "_vwap_sd")
    clv = ((c - pl.col("low")) - (pl.col("high") - c)) / (pl.col("high") - pl.col("low"))
    delta = (clv.fill_nan(0.0) * v)
    df = df.with_columns(
        delta.cum_sum().over("session").alias("_cumdelta"),
    ).with_columns(
        (pl.col("_cumdelta").diff()).alias("CUM_DELTA_SLOPE"),
        (
            pl.when(pl.col("_cumdelta").rolling_std(20).is_not_null()
                    & (pl.col("_cumdelta").rolling_std(20) > 0))
            .then((pl.col("_cumdelta") - pl.col("_cumdelta").rolling_mean(20))
                  / pl.col("_cumdelta").rolling_std(20))
            .otherwise(None)
            .fill_nan(None)
        ).alias("CUM_DELTA_Z"),
        (delta.rolling_sum(3) < 0).cast(pl.Float64).fill_null(0).alias("CUM_DELTA_3BAR_NEG"),
        (delta.rolling_sum(3) > 0).cast(pl.Float64).fill_null(0).alias("CUM_DELTA_3BAR_POS"),
    ).drop("_cumdelta")
    tpd = (pl.col("high") + pl.col("low") + pl.col("close")) / 3
    mf = tpd * v
    pos = pl.when(tpd > tpd.shift(1)).then(mf).otherwise(0.0)
    neg = pl.when(tpd < tpd.shift(1)).then(mf).otherwise(0.0)
    pos_sum, neg_sum = pos.rolling_sum(14), neg.rolling_sum(14)
    mfr = (
        pl.when(neg_sum.is_not_null() & (neg_sum > 0))
        .then(pos_sum / neg_sum)
        .otherwise(None)
        .fill_nan(None)
    )
    df = df.with_columns(
        pl.when(mfr.is_not_null())
        .then(100 - 100 / (1 + mfr))
        .otherwise(None)
        .fill_nan(None)
        .alias("MFI")
    )
    obv = (pl.when(c > c.shift(1)).then(v).when(c < c.shift(1)).then(-v).otherwise(0.0)).cum_sum()
    df = df.with_columns(obv.alias("OBV")).with_columns(
        (pl.col("OBV") - pl.col("OBV").rolling_mean(20)).alias("OBV_MINUS_SMA20"),
    )
    # ---- Anchored VWAP: anchored to first session of the calendar week
    iso_key = (pl.col("session").cast(pl.Date).dt.iso_year() * 100 +
               pl.col("session").cast(pl.Date).dt.week())
    df = df.with_columns(iso_key.alias("_wk")).with_columns(
        (
            pl.when(v.cum_sum().over("_wk").is_not_null() & (v.cum_sum().over("_wk") > 0))
            .then(((tp * v).cum_sum().over("_wk")) / v.cum_sum().over("_wk"))
            .otherwise(None)
            .fill_nan(None)
        ).alias("AVWAP"),
    ).with_columns(
        ((c - pl.col("AVWAP")) / pl.col("AVWAP") * 100).alias("avwap_dist_pct"),
        (c - pl.col("AVWAP")).alias("close_vs_avwap"),
    ).drop("_wk")
    return add_options_feed(df)


def add_options_feed(df: pl.DataFrame) -> pl.DataFrame:
    """Options and breadth metrics. They are null in this build, so rules never fire."""
    z = pl.lit(None, dtype=pl.Float64)
    df = df.with_columns(
        *[z.alias(n) for n in (
            "VIX", "VIX_PCT_CHG_5", "VIX_CHG_FROM_OPEN_PCT", "STRADDLE_CHG_5", "STRADDLE_PCT_CHG_5",
            "STRADDLE_INTRADAY_PCT", "PCR", "BASIS_PCT", "ADR", "OI_CHG_PCT", "OI_DROP_STALL",
            "OI_RISE_STALL", "LONG_BUILDUP_SCORE", "SHORT_BUILDUP_SCORE", "MAX_PAIN", "MAX_PAIN_DIST_PCT",
            "CLOSE_MINUS_MAX_PAIN",
        )],
    )
    return df
