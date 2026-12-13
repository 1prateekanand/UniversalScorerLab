"""Vectorised indicator primitives (Polars expressions).

All rolling windows exclude bar t where the spec requires it (see `shift(1)`).
"""
import polars as pl


def ema(col: str, n: int) -> pl.Expr:
    value = pl.col(col).ewm_mean(span=n, adjust=False)
    return pl.when(pl.int_range(0, pl.len()) >= n - 1).then(value).otherwise(None)


def atr(n: int = 14) -> pl.Expr:
    prev_close = pl.col("close").shift(1)
    tr = pl.max_horizontal(
        pl.col("high") - pl.col("low"),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )
    value = tr.ewm_mean(alpha=1 / n, adjust=False)
    return pl.when(pl.int_range(0, pl.len()) >= n - 1).then(value).otherwise(None)


def rsi(col: str = "close", n: int = 14) -> pl.Expr:
    d = pl.col(col).diff()
    up = pl.when(d > 0).then(d).otherwise(0.0).ewm_mean(alpha=1 / n, adjust=False)
    dn = pl.when(d < 0).then(-d).otherwise(0.0).ewm_mean(alpha=1 / n, adjust=False)
    value = 100 - 100 / (1 + up / dn)
    return pl.when(pl.int_range(0, pl.len()) >= n).then(value).otherwise(None)


def macd_hist(col: str = "close") -> pl.Expr:
    m = ema(col, 12) - ema(col, 26)
    return m - m.ewm_mean(span=9, adjust=False)


def roc_pct(col: str = "close", n: int = 12) -> pl.Expr:
    value = (pl.col(col) / pl.col(col).shift(n) - 1) * 100
    return pl.when(pl.int_range(0, pl.len()) >= n).then(value).otherwise(None)


def bandwidth(col: str = "close", n: int = 20, k: float = 2.0) -> pl.Expr:
    mid = pl.col(col).rolling_mean(n)
    sd = pl.col(col).rolling_std(n)
    return (2 * k * sd) / mid * 100


def kaufman_er(col: str = "close", n: int = 10) -> pl.Expr:
    change = (pl.col(col) - pl.col(col).shift(n)).abs()
    path = pl.col(col).diff().abs().rolling_sum(n)
    return change / path


def donchian_high(n: int = 20) -> pl.Expr:
    # excludes bar t, per the rolling-lookback rule
    return pl.col("high").shift(1).rolling_max(n)


def donchian_low(n: int = 20) -> pl.Expr:
    return pl.col("low").shift(1).rolling_min(n)


def cmf(n: int = 20) -> pl.Expr:
    mfm = ((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close"))) / (
        pl.col("high") - pl.col("low")
    )
    mfv = mfm.fill_nan(0.0) * pl.col("volume")
    denom = pl.col("volume").rolling_sum(n)
    return (
        pl.when(denom.is_not_null() & (denom > 0))
        .then(mfv.rolling_sum(n) / denom)
        .otherwise(None)
        .fill_nan(None)
    )


def session_vwap() -> pl.Expr:
    tp = (pl.col("high") + pl.col("low") + pl.col("close")) / 3
    pv = tp * pl.col("volume")
    cum_volume = pl.col("volume").cum_sum().over("session")
    return (
        pl.when(cum_volume.is_not_null() & (cum_volume > 0))
        .then(pv.cum_sum().over("session") / cum_volume)
        .otherwise(None)
        .fill_nan(None)
    )


def cpr(prev_high: str = "pdh", prev_low: str = "pdl", prev_close: str = "pdc") -> dict[str, pl.Expr]:
    pivot = (pl.col(prev_high) + pl.col(prev_low) + pl.col(prev_close)) / 3
    bc = (pl.col(prev_high) + pl.col(prev_low)) / 2
    tc = pivot - bc + pivot
    return {"cpr_pivot": pivot, "cpr_bc": pl.min_horizontal(bc, tc), "cpr_tc": pl.max_horizontal(bc, tc)}
