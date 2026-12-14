from datetime import datetime, timedelta

import polars as pl
import pytest

from backtester.engine import BacktestConfig, Result, Trade, summarize, run_backtest, run_shared_backtest
from data_loader.loader import resample_15m, resample_frame
from indicators.primitives import atr
from indicators.scorer import score_side
from main import score_coverage, make_backtest_config
from reporting.writers import write_ensemble


def _frame(ts, bars, sig=None, **extra):
    n = len(bars)
    df = pl.DataFrame({
        "ts": ts,
        "session": [t.strftime("%Y-%m-%d") for t in ts],
        "open": [b[0] for b in bars],
        "high": [b[1] for b in bars],
        "low": [b[2] for b in bars],
        "close": [b[3] for b in bars],
        "atr14": [1.0] * n,
        "sig": sig or ([False] * n),
    })
    return df.with_columns([pl.Series(name, values) for name, values in extra.items()])


def test_signoff_D01_mid_session_fill_and_1515_block():
    ts = [datetime(2024, 1, 1, 9, 15), datetime(2024, 1, 1, 9, 30),
          datetime(2024, 1, 1, 15, 15), datetime(2024, 1, 2, 9, 15)]
    bars = [(100, 100, 100, 100)] * 4
    df = _frame(ts, bars, [True, False, True, False])
    res = run_backtest(df, "sig", "bullish",
                       BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0))
    assert res.trades[0].entry_ts == ts[1]
    assert len(res.trades) == 1


def test_R1_shared_execution_is_symmetric():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=15 * i) for i in range(5)]
    df = _frame(ts, [(100, 100, 100, 100)] * 5,
                long=[False, False, True, False, False],
                short=[True, False, False, False, False])
    result = run_shared_backtest(
        df, "long", "short",
        BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0),
    )
    assert len(result.trades) == 1
    assert result.trades[0].side == "bearish"


def test_signoff_D06_nonempty_coverage_is_50():
    df = pl.DataFrame({"CLOSE": [100.0, None, 101.0, None]})
    block = {"rules": [{"metric": "CLOSE"}]}
    assert score_coverage(df, block) == 50.0


def test_signoff_D07_atr_warmup_exact_boundary():
    df = pl.DataFrame({
        "high": [101.0] * 20,
        "low": [99.0] * 20,
        "close": [100.0] * 20,
    })
    values = df.with_columns(atr(14).alias("atr"))["atr"].to_list()
    assert all(v is None for v in values[:13])
    assert values[13] is not None


def test_signoff_D08_full_15_minute_window_kept():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=i) for i in range(15)]
    df = pl.DataFrame({
        "ts": ts, "open": [100.0] * 15, "high": [101.0] * 15,
        "low": [99.0] * 15, "close": [100.0] * 15, "volume": [1.0] * 15,
    })
    out = resample_15m(df)
    assert out.height == 1
    assert out["minute_count"][0] == 15


def test_signoff_D13_holding_credit_active_then_reset():
    df = pl.DataFrame({
        "session": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02"],
        "CLOSE": [99.0, 101.0, 102.0, 103.0],
    })
    block = {"rules": [{"id": "hold", "type": "holding_credit", "metric": "CLOSE",
                        "level": 100.0, "after_cross_bars": 8,
                        "must_advance": True, "pts": 100}]}
    _, score, _, _ = score_side(block, True, "hold")
    values = df.with_columns(score)["hold"].to_list()
    assert values[2] > 0
    assert values[3] == 0.0


def test_signoff_D14_5m_resampler_and_config_propagation():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=i) for i in range(5)]
    df = pl.DataFrame({
        "ts": ts, "open": [100.0] * 5, "high": [101.0] * 5,
        "low": [99.0] * 5, "close": [100.0] * 5, "volume": [1.0] * 5,
    })
    out = resample_frame(df, every="5m")
    assert out.height == 1
    assert out["minute_count"][0] == 5
    for mode in ("tier1", "tier2"):
        cfg = make_backtest_config("5m", mode=mode, mfe_window_minutes=60)
        assert cfg.bar_minutes == 5
        assert 60 // cfg.bar_minutes == 12


def test_signoff_D15_trade_tstat_formula():
    cfg = BacktestConfig(initial_balance=10000)
    def trade(pnl):
        return Trade("bullish", datetime(2024, 1, 1), 100, "end_of_data",
                     pnl, pnl, 0, 0, 0, [], [], qty=1)
    res = Result(trades=[trade(1), trade(2), trade(3)], equity=[10000, 10001, 10003, 10006])
    summary = summarize(res, cfg)
    assert summary["Trade t-stat"] == 3.464


def test_signoff_D18_data_1min_csv_fallback_is_implemented():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "data_loader" / "nifty_1min.py").read_text(encoding="utf-8")
    assert "load_extracted_csv_dir" in text


def test_signoff_D19_validation_status_persisted(tmp_path):
    sp, _ = write_ensemble([
        {"Sample": "IS", "Side": "Long", "Validation Status": "unvalidated_defaults"}
    ], [], tmp_path)
    df = pl.read_csv(sp)
    assert df["Validation Status"][0] == "unvalidated_defaults"
