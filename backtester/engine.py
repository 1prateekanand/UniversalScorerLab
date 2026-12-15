"""Event backtester with the Two-Tier exit architecture.

Timing (zero look-ahead):
- Signals and exit flags are read from CLOSED bar t and executed at bar t+1 open.
- Stops and trails are intrabar stop-market orders. A stop set from bar t data is
  active from bar t+1 onward.
- Trail/ATR levels use ATR(14) from closed bar t only.

Tier 1 (isolated indicator): initial ATR stop + group's own exit spec (break-even,
ratchet trail, group partial/tighten/exit flags) + 15:15 square-off.
Tier 2 (5-group ensemble): adds partial booking, runner trail at 0.75 ATR,
fractal trail (tighter of Chandelier and fractal), 6-bar stagnation stop, and
structural exits. Ensemble flags are supplied as x_full / x_partial columns.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import time
import math
import polars as pl


@dataclass
class BacktestConfig:
    initial_balance: float = 10_000.0
    lot_size: int = 75
    slippage_pts: float = 0.5
    cost_per_unit: float = 0.0            # per-unit/per-lot round-trip cost
    cost_per_trade: float | None = None   # deprecated: flat fallback only when explicitly passed
    min_atr: float = 0.5
    max_qty: int | None = None
    stop_at_boundary: bool = False
    square_off: time = time(15, 15)
    no_entry_from: time = time(14, 45)
    entry_window: str = "full"
    initial_stop_atr: float = 1.0
    partial_atr: float = 1.5
    cooldown_bars: int = 2
    mode: str = "tier1"                   # "tier1" | "tier2"
    be_after_atr: float = 1.0
    trail_mult: float = 1.5
    tight_mult: float = 0.6
    runner_mult: float = 0.75             # tier2, after partial
    partial_pct: float = 0.5
    sizing: str = "risk_pct"              # "risk_pct" (default) | "fixed_lot"
    risk_per_trade_pct: float = 0.02      # risk_pct: qty = equity * pct / ATR(14)
    lots: int = 1                         # fixed_lot: lots per trade
    stagnation_bars: int = 6              # tier2 only
    stagnation_mfe_atr: float = 0.5       # tier2 only
    max_hold_bars: int | None = None      # off by default (spec: Tier 1 has no fixed-bar exit)
    bar_minutes: int = 15
    mfe_window_minutes: int = 60
    fractal_buffer_atr: float = 0.2

    @classmethod
    def from_exit_spec(cls, spec: dict, mode: str = "tier1", **kw) -> "BacktestConfig":
        trail = spec.get("trail", {})
        return cls(
            mode=mode,
            be_after_atr=trail.get("be_after_atr", 1.0),
            trail_mult=trail.get("mult", 1.5),
            tight_mult=trail.get("tight_mult", 0.6),
            partial_pct=spec.get("partial_pct", 0.5),
            fractal_buffer_atr=trail.get("fractal_buffer_atr", 0.2),
            **kw,
        )


@dataclass
class _Pos:
    i: int
    side: str
    ts: object
    entry: float
    atr: float
    stop: float
    stop_kind: str = "initial"            # initial | breakeven | trail | fractal
    remaining: float = 1.0
    partial_done: bool = False
    armed: bool = False
    hi: float = 0.0
    lo: float = 0.0
    mfe: float = 0.0
    mfe60: float = 0.0
    atr_now: float = 0.0
    initial_stop: float = 0.0
    qty: int = 0                          # units for this trade (fixed for its life)
    ratchet_armed: bool = False           # stop moved in the trade's favour (BE, trail, fractal, fallback)
    tight_fallback: bool = False          # 1-lot partial fallback: 0.5 ATR trail for full position
    events: list = field(default_factory=list)
    legs: list = field(default_factory=list)


@dataclass
class Trade:
    side: str
    entry_ts: object
    entry: float
    exit_reason: str
    realized_pts: float
    pnl: float
    mfe_pts: float
    mfe60_pts: float
    saved_pts: float
    events: list
    legs: list
    qty: int = 0
    status: str = "closed"


@dataclass
class Result:
    trades: list[Trade] = field(default_factory=list)
    equity: list[float] = field(default_factory=list)
    final_balance: float = 0.0


def run_backtest(df: pl.DataFrame, signal_col: str, side: str, cfg: BacktestConfig,
                 veto_col: str | None = None) -> Result:
    return _run_backtest(df, {side: signal_col}, cfg, {side: veto_col})


def run_shared_backtest(
    df: pl.DataFrame,
    long_signal_col: str,
    short_signal_col: str,
    cfg: BacktestConfig,
    long_veto_col: str | None = None,
    short_veto_col: str | None = None,
) -> Result:
    """Run both directions chronologically with one position and one capital book."""
    return _run_backtest(
        df,
        {"bullish": long_signal_col, "bearish": short_signal_col},
        cfg,
        {"bullish": long_veto_col, "bearish": short_veto_col},
    )


def _run_backtest(
    df: pl.DataFrame,
    signal_cols: dict[str, str],
    cfg: BacktestConfig,
    veto_cols: dict[str, str | None],
) -> Result:
    """Run one or both directions through a shared chronological position book."""
    n = df.height
    slip = cfg.slippage_pts

    def col(name, default):
        return df[name].to_list() if name in df.columns else [default] * n

    ts = df["ts"].to_list()
    o, h, l, c = (df[k].to_list() for k in ("open", "high", "low", "close"))
    atr = col("atr14", None)
    signals = {s: [bool(x) for x in col(name, False)] for s, name in signal_cols.items()}
    vetoes = {
        s: df[name].fill_null(False).to_list() if name else [False] * n
        for s, name in veto_cols.items()
    }

    def side_values(name: str, side: str, default):
        column = f"{name}_{side}"
        return col(column, default) if column in df.columns else col(name, default)

    xf = {s: [bool(x) for x in side_values("x_full", s, False)] for s in signal_cols}
    xp = {s: [bool(x) for x in side_values("x_partial", s, False)] for s in signal_cols}
    xt = {s: [bool(x) for x in side_values("x_tighten", s, False)] for s in signal_cols}
    fs = {s: side_values("fractal_stop", s, None) for s in signal_cols}
    times = [t.time() for t in ts]
    sq = [t >= cfg.square_off for t in times]
    def entry_allowed(k: int) -> bool:
        t = times[k]
        if t >= cfg.no_entry_from:
            return False
        if cfg.entry_window == "no_opening":
            return t >= time(9, 30)
        if cfg.entry_window == "prime":
            return time(9, 30) <= t < time(14, 30)
        if cfg.entry_window == "no_midday":
            return (time(9, 30) <= t < time(11, 45)) or (time(13, 0) <= t < time(14, 30))
        return t >= time(9, 15)
    win = max(1, cfg.mfe_window_minutes // cfg.bar_minutes)
    tier2 = cfg.mode == "tier2"

    def trade_cost(qty: int, frac: float) -> float:
        if cfg.cost_per_unit != 0.0:
            return cfg.cost_per_unit * qty * frac
        if cfg.cost_per_trade is not None:
            return cfg.cost_per_trade * frac
        return 0.0

    bal = cfg.initial_balance
    res = Result()
    trades = res.trades
    pos: _Pos | None = None
    cool = -1  # entry on signal bar t allowed only when t > cool

    def leg(p: _Pos, price: float, when, reason: str, frac: float) -> None:
        nonlocal bal
        sign = 1 if p.side == "bullish" else -1
        pts = (price - p.entry) * sign
        pnl = pts * p.qty * frac - trade_cost(p.qty, frac)
        bal += pnl
        p.legs.append({"ts": when, "reason": reason, "price": price, "frac": frac, "pts": pts, "pnl": pnl})
        p.remaining -= frac
        if p.remaining <= 1e-9:
            trades.append(_finalize(p, cfg))

    def stop_check(p: _Pos, k: int) -> bool:
        sign = 1 if p.side == "bullish" else -1
        gap = (o[k] <= p.stop) if sign == 1 else (o[k] >= p.stop)
        touch = (l[k] <= p.stop) if sign == 1 else (h[k] >= p.stop)
        if not (gap or touch):
            return False
        fill = (o[k] if gap else p.stop) - sign * slip  # adverse slippage
        reason = "initial_stop" if p.stop_kind == "initial" else "trailing_stop"
        leg(p, fill, ts[k], reason, p.remaining)
        return True

    def update(p: _Pos, k: int) -> None:
        sign = 1 if p.side == "bullish" else -1
        fav = (h[k] - p.entry) if sign == 1 else (p.entry - l[k])
        p.mfe = max(p.mfe, fav)
        if k - p.i < win:
            p.mfe60 = max(p.mfe60, fav)
        p.hi = max(p.hi, h[k])
        p.lo = min(p.lo, l[k])
        if (l[k] <= p.initial_stop) if sign == 1 else (h[k] >= p.initial_stop):
            p.breached = True
        if not p.armed and p.mfe >= cfg.be_after_atr * p.atr:
            p.armed = True
        # break-even: move stop to entry once armed (ratchets toward profit only)
        if p.armed:
            be_new = max(p.stop, p.entry) if sign == 1 else min(p.stop, p.entry)
            if be_new != p.stop:
                p.stop, p.stop_kind, p.ratchet_armed = be_new, "breakeven", True
        # ATR trail from closed bar t's ATR (already known at bar k)
        a_t = p.atr_now
        if p.armed:
            if p.tight_fallback:
                mult = 0.5
            elif xt_now[0]:
                mult = cfg.tight_mult
            elif tier2 and p.partial_done:
                mult = cfg.runner_mult
            else:
                mult = cfg.trail_mult
            trail = (p.hi - mult * a_t) if sign == 1 else (p.lo + mult * a_t)
            new = max(p.stop, trail) if sign == 1 else min(p.stop, trail)
            if new != p.stop:
                p.stop, p.stop_kind, p.ratchet_armed = new, "trail", True
        # fractal trail from confirmed swing on bar t (buffer 0.2 ATR)
        f = fs_now[0]
        if p.armed and f is not None and not (isinstance(f, float) and math.isnan(f)):
            lvl = f - sign * cfg.fractal_buffer_atr * a_t
            new = max(p.stop, lvl) if sign == 1 else min(p.stop, lvl)
            if new != p.stop:
                p.stop, p.stop_kind, p.ratchet_armed = new, "fractal", True

    # per-bar scratch values for the bar being processed (set before update)
    xt_now = [False]
    fs_now = [None]

    for k in range(1, n):
        t = k - 1
        sign = 1 if pos is None or pos.side == "bullish" else -1
        a_t = atr[t]
        if a_t is not None and not math.isnan(a_t):
            a_t = max(float(a_t), cfg.min_atr)
        closed = False
        if pos is not None:
            pos.atr_now = a_t if a_t is not None else pos.atr
        session_boundary = (k == n - 1 and not cfg.stop_at_boundary) or ts[k].date() != ts[k - 1].date()
        if pos is not None and (sq[k] or session_boundary):
            if ts[k].date() != ts[k - 1].date():
                exit_reason = "session_end"
            elif k == n - 1:
                exit_reason = "end_of_data"
            else:
                exit_reason = "square_off"
            leg(pos, o[k] - sign * slip, ts[k], exit_reason, pos.remaining)
            pos, closed = None, True
        elif pos is not None:
            if stop_check(pos, k):
                pos, closed = None, True
                cool = k + cfg.cooldown_bars
            elif pos.i < k:
                reason = None
                stagnant = tier2 and (k - pos.i) >= cfg.stagnation_bars and pos.mfe < cfg.stagnation_mfe_atr * pos.atr
                if xf[pos.side][t]:
                    reason = "structural"
                elif stagnant:
                    reason = "stagnation"
                elif cfg.max_hold_bars and (k - pos.i) >= cfg.max_hold_bars:
                    reason = "max_hold"
                if reason:
                    leg(pos, o[k] - sign * slip, ts[k], reason, pos.remaining)
                    pos, closed = None, True
                    cool = k + cfg.cooldown_bars
                elif (xp[pos.side][t] or (tier2 and pos.mfe >= cfg.partial_atr * pos.atr)) and not pos.partial_done and cfg.partial_pct > 0:
                    pos.partial_done = True
                    if pos.qty < 2:
                        # 1-lot guard: cannot split. Move to break-even and tighten the trail to
                        # 0.5 ATR for the full position. Logged as an event, no partial leg.
                        pos.tight_fallback = True
                        pos.ratchet_armed = True
                        pos.events.append(("Climax/Target Tightened Trail (1-Lot)", ts[k]))
                    else:
                        leg(pos, o[k] - sign * slip, ts[k], "climax_partial",
                            pos.remaining * cfg.partial_pct)
                    be_new = max(pos.stop, pos.entry) if sign == 1 else min(pos.stop, pos.entry)
                    if be_new != pos.stop:
                        pos.stop, pos.stop_kind, pos.ratchet_armed = be_new, "breakeven", True
            if pos is not None:
                xt_now[0], fs_now[0] = xt[pos.side][t], fs[pos.side][t]
                update(pos, k)
        # A simultaneous long/short trigger is ambiguous; reject it instead of privileging iteration order.
        eligible = [
            s for s in signal_cols
            if signals[s][t] and not vetoes[s][t] and not sq[k] and entry_allowed(k)
            and t > cool and a_t is not None and not math.isnan(a_t) and bal > 0
            and ts[k].date() == ts[t].date()
        ]
        if pos is None and not closed and len(eligible) == 1:
            side = eligible[0]
            sign = 1 if side == "bullish" else -1
            if cfg.sizing == "fixed_lot":
                qty = cfg.lot_size * cfg.lots
            else:  # risk_pct: equity * risk / (1.0 * ATR), sized at bar t+1 from bar t data
                qty = math.floor(bal * cfg.risk_per_trade_pct / a_t) if a_t > 0 else 0
            if cfg.max_qty is not None:
                qty = min(qty, cfg.max_qty)
            entry = o[k] + sign * slip
            pos = _Pos(i=k, side=side, ts=ts[k], entry=entry, atr=a_t,
                       stop=entry - sign * cfg.initial_stop_atr * a_t, hi=entry, lo=entry,
                       initial_stop=entry - sign * cfg.initial_stop_atr * a_t, qty=qty)
            if qty < 1:
                pos = None  # too small to trade at this equity: skip the signal
            else:
                pos.atr_now = a_t
                if stop_check(pos, k):
                    pos = None
                    cool = k + cfg.cooldown_bars
                else:
                    xt_now[0], fs_now[0] = xt[side][t], None
                    update(pos, k)
        if pos is None and bal <= 0:
            closed = True
        res.equity.append(bal)

    if pos is not None:
        if cfg.stop_at_boundary:
            trades.append(Trade(
                side=pos.side, entry_ts=pos.ts, entry=pos.entry,
                exit_reason="open_at_boundary", realized_pts=0.0, pnl=0.0,
                mfe_pts=pos.mfe, mfe60_pts=pos.mfe60, saved_pts=0.0,
                events=list(pos.events), legs=list(pos.legs),
                qty=pos.qty, status="open_at_boundary",
            ))
        else:
            leg(pos, c[-1], ts[-1], "end_of_data", pos.remaining)
    res.final_balance = bal
    return res


def _finalize(p: _Pos, cfg: BacktestConfig) -> Trade:
    realized = sum(x["pts"] * x["frac"] for x in p.legs)
    pnl = sum(x["pnl"] for x in p.legs)
    final = p.legs[-1]["reason"]
    # Counterfactual stop savings: a ratcheted trade that exits better than the initial stop
    # (-1 entry ATR) saved the difference. saved = max(0, realized - (-1.0 * entry ATR)).
    exit_px = p.legs[-1]["price"]
    beyond_initial = (exit_px > p.initial_stop) if p.side == "bullish" else (exit_px < p.initial_stop)
    saved = max(0.0, realized + p.atr) if (p.ratchet_armed and beyond_initial) else 0.0
    return Trade(side=p.side, entry_ts=p.ts, entry=p.entry, exit_reason=final,
                 realized_pts=realized, pnl=pnl, mfe_pts=p.mfe, mfe60_pts=p.mfe60,
                 saved_pts=saved, events=list(p.events), legs=p.legs, qty=p.qty)


EXIT_LABELS = {
    "initial_stop": "Initial Stop", "trailing_stop": "Trailing Stop",
    "climax_partial": "Climax/Target Partial", "structural": "Structural Flip",
    "stagnation": "Stagnation", "max_hold": "Max Hold", "square_off": "15:15 Square-Off",
    "session_end": "Session End", "end_of_data": "End of Data",
    "climax_tightened_1lot": "Climax/Target Tightened Trail (1-Lot)",
}


def summarize(res: Result, cfg: BacktestConfig) -> dict:
    trades = res.trades
    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    gross_win = sum(wins)
    gross_loss = -sum(p for p in pnls if p <= 0)
    eq = res.equity or [cfg.initial_balance]
    peak, max_dd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v)
        if peak:
            max_dd = max(max_dd, (peak - v) / peak * 100)
    legs = [x for t in trades for x in t.legs]
    counts: dict[str, int] = {}
    for x in legs:
        counts[x["reason"]] = counts.get(x["reason"], 0) + 1
    total_legs = len(legs) or 1
    breakdown = " | ".join(
        f"{EXIT_LABELS[r]}: {counts[r] / total_legs * 100:.1f}%" for r in EXIT_LABELS if r in counts
    )
    n = len(trades)
    if n > 1:
        mu = sum(pnls) / n
        sd = (sum((p - mu) ** 2 for p in pnls) / (n - 1)) ** 0.5
        sharpe = round(mu / sd * (n ** 0.5), 3) if sd > 0 else 0.0
    else:
        sharpe = 0.0
    fallback_events = sum(len(t.events) for t in trades)
    avg_realized = sum(t.realized_pts for t in trades) / n if n else 0.0
    avg_mfe60 = sum(t.mfe60_pts for t in trades) / n if n else 0.0
    cum, peak_pts, max_dd_pts = 0.0, 0.0, 0.0
    for t in trades:
        cum += t.realized_pts
        peak_pts = max(peak_pts, cum)
        max_dd_pts = max(max_dd_pts, peak_pts - cum)
    return {
        "Sizing": cfg.sizing,
        "Initial Balance (₹)": cfg.initial_balance,
        "Cumulative Net Points": round(cum, 2),
        "Max Drawdown (Pts)": round(max_dd_pts, 2),
        "Initial Balance (₹10,000)": cfg.initial_balance,
        "Final Balance (₹)": round(res.final_balance, 2),
        "Net Return (%)": round((res.final_balance / cfg.initial_balance - 1) * 100, 2),
        "Win Rate (%)": round(len(wins) / len(pnls) * 100, 2) if pnls else 0.0,
        "Profit Factor": round(gross_win / gross_loss, 3) if gross_loss else (float("inf") if gross_win else 0.0),
        "Expectancy (Pts/Trade)": round(avg_realized, 2),
        "Avg MFE (+60m Pts)": round(avg_mfe60, 2),
        "MFE Capture Ratio (%)": round(avg_realized / avg_mfe60 * 100, 2) if avg_mfe60 > 0 else 0.0,
        "Saved Drawdown (Pts)": round(sum(t.saved_pts for t in trades), 2),
        "Trade t-stat": sharpe,
        "1-Lot Tighten Events": fallback_events,
        "Exit Breakdown (%)": breakdown,
        "Max DD (%)": round(max_dd, 2),
        "Trade Count": n,
    }
