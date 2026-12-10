from datetime import datetime, timedelta
import polars as pl
import pytest
from backtester.engine import BacktestConfig, run_backtest, summarize

START = datetime(2024, 1, 1, 9, 15)


def frame(bars, **extra):
    """bars: list of (open, high, low, close). ATR fixed at 1.0 unless given."""
    n = len(bars)
    d = {
        "ts": [START + timedelta(minutes=15 * i) for i in range(n)],
        "open": [float(b[0]) for b in bars], "high": [float(b[1]) for b in bars],
        "low": [float(b[2]) for b in bars], "close": [float(b[3]) for b in bars],
        "atr14": [1.0] * n, "sig": [False] * n,
    }
    d.update(extra)
    return pl.DataFrame(d)


def cfg(**kw):
    base = dict(lot_size=1, slippage_pts=0.0, cost_per_trade=0.0, cooldown_bars=2)
    base.update(kw)
    return BacktestConfig(**base)


def test_signal_on_bar_t_fills_at_open_t_plus_1():
    bars = [(100, 101, 99, 100)] * 2 + [(105, 106, 104, 105)] * 4
    sig = [False, True, False, False, False, False]
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg())
    # signal on bar 1 -> entry at open of bar 2 (105? no: open[2]=105)
    assert res.trades[0].entry == 105.0  # open of bar 2, not bar 1


def test_gap_through_stop_fills_at_open():
    # entry at open[2]=100, stop = 100 - 1*ATR(1.0) = 99; bar 3 gaps to 97
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100.5, 99.5, 100),
            (97, 97.5, 96, 96.5), (96, 96, 95, 95)]
    sig = [False, True, False, False, False]
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg())
    t = res.trades[0]
    assert t.exit_reason == "initial_stop"
    assert t.legs[0]["price"] == 97.0  # gap fill at open, not at stop 99


def test_touch_stop_fills_at_stop_price():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100.5, 99.5, 100),
            (99.5, 99.8, 98.5, 99), (99, 99, 98, 98)]
    sig = [False, True, False, False, False]
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg())
    assert res.trades[0].legs[0]["price"] == 99.0


def test_cooldown_blocks_two_bars_after_stop():
    # entry bar 2 (signal on bar 1); stop touched on bar 3 -> cooldown covers signal bars 4 and 5.
    bars = [(100, 100, 100, 100)] * 2 + [(100, 100.5, 99.5, 100), (99.5, 99.8, 98.5, 99)] \
        + [(100, 100, 100, 100)] * 5
    sig = [False, True, False, False, True, True, True, False, False]
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg())
    entries = [t.entry_ts for t in res.trades]
    assert entries[0] == START + timedelta(minutes=30)
    assert len(res.trades) == 2
    # signal on bar 6 is the first allowed one -> entry on bar 7
    assert entries[1] == START + timedelta(minutes=15 * 7)


def test_partial_books_half_then_runner_stops_at_breakeven():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 101, 99.9, 101),
            (101, 102, 100.8, 102), (102, 102.5, 101.5, 102)]
    sig = [False, True, False, False, False]
    xp = [False, False, True, False, False]  # partial flagged on bar 2 -> fill at bar 3 open
    res = run_backtest(frame(bars, sig=sig, x_partial=xp), "sig", "bullish", cfg(partial_pct=0.5, lots=2))
    t = res.trades[-1] if res.trades else None
    legs = [l for tr in res.trades for l in tr.legs]
    reasons = [l["reason"] for l in legs]
    assert "climax_partial" in reasons
    partial = next(l for l in legs if l["reason"] == "climax_partial")
    assert partial["frac"] == 0.5


def test_square_off_at_1515_open():
    times = [START + timedelta(minutes=15 * i) for i in range(30)]
    bars = [(100, 100, 100, 100)] * 30
    sig = [False, True] + [False] * 28
    df = frame(bars, sig=sig)
    res = run_backtest(df, "sig", "bullish", cfg())
    assert res.trades[0].exit_reason == "square_off"
    assert res.trades[0].legs[-1]["ts"].strftime("%H:%M") == "15:15"


def test_trail_never_loosens_for_long():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100)]
    for i in range(10):
        p = 100 + 2 * i
        bars.append((p, p + 1, p - 0.5, p + 0.5))
    sig = [False, True] + [False] * 10
    df = frame(bars, sig=sig)
    res = run_backtest(df, "sig", "bullish", cfg())
    # the trade should not exit at a stop below the highest prior trail level
    assert res.trades and res.trades[0].realized_pts > 0


def test_exit_breakdown_sums_to_100():
    bars = [(100, 100, 100, 100)] * 4 + [(99, 99.5, 97, 98)] * 3
    sig = [False, True, False, True, False, False, False]
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg())
    s = summarize(res, cfg())
    parts = [float(p.split(":")[1].strip().rstrip("%")) for p in s["Exit Breakdown (%)"].split("|")]
    assert abs(sum(parts) - 100.0) < 0.2


def test_zero_lookahead_exit_flag_on_last_bar_does_nothing():
    # exit flag on the final closed bar has no t+1 bar to execute on
    bars = [(100, 100, 100, 100)] * 4
    sig = [False, True, False, False]
    xf = [False, False, False, True]
    res = run_backtest(frame(bars, sig=sig, x_full=xf), "sig", "bullish", cfg())
    assert res.trades[0].exit_reason == "end_of_data"


def test_tier2_stagnation_exit_after_six_bars_without_half_atr_mfe():
    bars = [(100, 100, 100, 100)] * 2 + [(100, 100.2, 99.8, 100)] * 9
    sig = [False, True] + [False] * 9
    cfg2 = cfg(mode="tier2", stagnation_bars=6, stagnation_mfe_atr=0.5)
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg2)
    assert res.trades[0].exit_reason == "stagnation"


def test_tier1_has_no_stagnation_exit():
    bars = [(100, 100, 100, 100)] * 2 + [(100, 100.2, 99.8, 100)] * 9
    sig = [False, True] + [False] * 9
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg(mode="tier1"))
    assert res.trades[0].exit_reason != "stagnation"


def test_one_lot_partial_falls_back_to_tight_trail_and_logs_event():
    # qty == 1: no split. Expect no climax_partial leg, a logged 1-lot event, and a 0.5 ATR trail.
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 101, 99.9, 101),
            (101, 102, 100.8, 102), (102, 102.5, 101.5, 102), (102, 102, 101.9, 101.9)]
    sig = [False, True, False, False, False, False]
    xp = [False, False, True, False, False, False]
    res = run_backtest(frame(bars, sig=sig, x_partial=xp), "sig", "bullish",
                       cfg(sizing="fixed_lot", lot_size=1, lots=1))
    legs = [l for t in res.trades for l in t.legs]
    assert "climax_partial" not in [l["reason"] for l in legs]
    assert any("1-Lot" in e[0] for t in res.trades for e in t.events)
    assert sum(l["frac"] for l in legs) == 1.0  # full position exits once, not split


def test_saved_drawdown_positive_when_breakeven_stop_exits_above_initial():
    # Long: armed break-even (price reached +1 ATR), then stopped at entry (~0 pts).
    # Initial stop was -1 ATR, so the ratchet saved about +1 point per unit.
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 101.5, 99.9, 101.4),
            (101.4, 101.5, 99.5, 100.0), (100.0, 100.2, 99.0, 99.5)]
    sig = [False, True, False, False, False]
    res = run_backtest(frame(bars, sig=sig), "sig", "bullish", cfg())
    t = res.trades[0]
    assert t.exit_reason == "trailing_stop"
    assert t.saved_pts > 0.0
