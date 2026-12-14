from datetime import datetime, timedelta
from pathlib import Path
import polars as pl
import pytest

from indicators.library_levels import add_fractals
from rules_config.loader import load_all
from main import strict_check, run as run_main


@pytest.fixture(scope="module")
def real_frame():
    from data_loader.feeds import build_from_nifty_1min
    from indicators.registry import compute_all
    base, _ = build_from_nifty_1min(every="15m")
    return compute_all(base)


def test_all_51_indicators_have_zero_unresolved_metrics(real_frame):
    rules = load_all()
    assert len(rules) == 51
    assert strict_check(real_frame, rules) == {}


def test_fractal_is_not_readable_before_center_plus_two():
    # 5-bar fractal lows: centre at index 4 is the lowest low.
    lows = [10.0, 9.0, 8.0, 7.0, 5.0, 7.5, 8.2, 9.0, 9.5]
    highs = [l + 1 for l in lows]
    start = datetime(2024, 1, 1, 9, 15)
    df = pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(len(lows))],
        "raw_open": lows, "raw_high": highs, "raw_low": lows, "raw_close": lows,
    })
    out = add_fractals(df)
    lsl = out["LAST_SWING_LOW"].to_list()
    centre = 4
    # no confirmed value before the centre's right-hand bars have closed (c + 2)
    assert all(v is None for v in lsl[:centre + 2])
    assert lsl[centre + 2] == 5.0


def test_one_lot_fallback_uses_half_atr_and_breakeven():
    from backtester.engine import BacktestConfig, run_backtest
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 101, 99.9, 101),
            (101, 102, 100.8, 102), (102, 102.5, 101.5, 102), (102, 102, 101.9, 101.9)]
    start = datetime(2024, 1, 1, 9, 15)
    n = len(bars)
    df = pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(n)],
        "open": [float(b[0]) for b in bars], "high": [float(b[1]) for b in bars],
        "low": [float(b[2]) for b in bars], "close": [float(b[3]) for b in bars],
        "atr14": [1.0] * n, "sig": [False, True, False, False, False, False],
        "x_partial": [False, False, True, False, False, False],
    })
    res = run_backtest(df, "sig", "bullish",
                       BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0, cost_per_trade=0, lots=1))
    assert any("1-Lot" in e[0] for t in res.trades for e in t.events)
    assert all(l["reason"] != "climax_partial" for t in res.trades for l in t.legs)


def test_strict_check_reports_missing_metric():
    rules = {"Fake": {"group": "Trend", "bullish": {
        "rules": [{"id": "a", "type": "tier", "metric": "NOT_A_COLUMN", "pts": 100,
                   "tiers": [{"min": 1, "pts": 100}]}], "vetoes": [], "exit": {"metric": "CLOSE", "op": "<", "value": 0}},
        "bearish": {"rules": [{"id": "a", "type": "tier", "metric": "CLOSE", "pts": 100, "tiers": [{"min": 1, "pts": 100}]}],
                    "vetoes": [], "exit": {"metric": "CLOSE", "op": ">", "value": 0}}}}
    df = pl.DataFrame({"CLOSE": [1.0]})
    assert strict_check(df, rules) == {"Fake|bullish": ["NOT_A_COLUMN"]}


def test_end_to_end_writes_all_outputs(tmp_path: Path):
    run_main("data/nifty_1min_2017_2026.zip", tmp_path, "15m", strict_mode=True)
    for f in ("master_evaluation.csv", "episode_audit_log.csv", "ensemble_500pt_summary.csv",
              "ensemble_trades.csv", "universalscorerlab_results.xlsx", "leaderboard.html",
              "oos_group_leaderboard.csv", "FINAL_AUDIT_SIGNOFF.md"):
        assert (tmp_path / f).exists(), f
    m = pl.read_csv(tmp_path / "master_evaluation.csv")
    assert m.height == 612
    assert (m["Unresolved Exit Flags"] == 0).all()
    ensemble = pl.read_csv(tmp_path / "ensemble_500pt_summary.csv")
    assert ensemble.height == 2
    assert set(ensemble["Sample"].to_list()) == {"IS", "OOS"}
    assert set(ensemble["Side"].to_list()) == {"Shared"}


def _bars_frame(closes, atr=1.0):
    from datetime import datetime, timedelta
    start = datetime(2024, 1, 1, 9, 15)
    n = len(closes)
    return pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(n)],
        "open": [float(c) for c in closes], "high": [c + 0.2 for c in map(float, closes)],
        "low": [c - 0.2 for c in map(float, closes)], "close": [float(c) for c in closes],
        "atr14": [atr] * n,
    })


def test_risk_sizing_bounds_single_stop_loss_to_two_percent():
    from backtester.engine import BacktestConfig, run_backtest
    # Signal on bar 1, entry at bar 2 open 100, stop 99 (1 ATR), price gaps to 98 on bar 3.
    # Touch (not gap) through the 99.0 stop on bar 3: fill at the stop, so loss = 1 ATR per unit.
    df = _bars_frame([100.0] * 6).with_columns(
        pl.Series("sig", [False, True, False, False, False, False]),
        pl.Series("open", [100.0, 100.0, 100.0, 99.5, 99.5, 99.5]),
        pl.Series("low", [99.8, 99.8, 99.8, 98.0, 99.0, 99.0]),
    )
    cfg = BacktestConfig(initial_balance=10_000.0, sizing="risk_pct", risk_per_trade_pct=0.02,
                         slippage_pts=0.0, cost_per_trade=0.0)
    res = run_backtest(df, "sig", "bullish", cfg)
    t = res.trades[0]
    loss = -t.pnl
    assert 0.019 * 10_000 <= loss <= 0.021 * 10_000, loss   # about 2% of equity (touch fill)


def test_equity_never_goes_negative_under_risk_sizing():
    import random
    from backtester.engine import BacktestConfig, run_backtest
    random.seed(7)
    closes, p = [], 20000.0
    for _ in range(4000):
        p = max(100.0, p + random.gauss(0, 40))
        closes.append(p)
    sig = [random.random() < 0.05 for _ in closes]
    df = _bars_frame(closes, atr=40.0).with_columns(pl.Series("sig", sig))
    res = run_backtest(df, "sig", "bullish", BacktestConfig(initial_balance=10_000.0))
    assert min(res.equity) > 0
    assert res.final_balance > -10_000.0  # never below -100%


def test_group_d_winner_selected_when_volume_coverage_is_full():
    from pathlib import Path
    from data_loader.nifty_1min import DATA_PARQUET
    if not Path(DATA_PARQUET).exists():
        pytest.skip("data/nifty_1min_ohlcv_2015_2026.parquet not present: run fetch_hf_nifty or drop the file in")
    from data_loader.feeds import build_from_nifty_1min
    from indicators.registry import compute_all
    from backtester.ensemble import select_winners
    import polars as pl
    base, cov = build_from_nifty_1min(source="parquet", every="15m")
    coverage = cov["per_year_volume_coverage"].filter(pl.col("yr") < 2026)
    assert coverage["volume_pct"].min() >= 80.0
    master = pl.read_csv("output/master_evaluation.csv") if Path("output/master_evaluation.csv").exists() else None
    if master is None:
        pytest.skip("run main.py first to produce output/master_evaluation.csv")
    w = select_winners(master)
    assert w.bullish["Volume & Order Flow"] is not None
    assert w.bearish["Volume & Order Flow"] is not None
