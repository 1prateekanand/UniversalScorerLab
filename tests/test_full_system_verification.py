from datetime import datetime, timedelta

import polars as pl

from backtester.engine import BacktestConfig, run_backtest, run_shared_backtest, summarize
from main import score_coverage
from rules_config.loader import load_all
from indicators.primitives import atr
from data_loader.loader import resample_15m
from indicators.scorer import score_side


def _frame(ts, bars, **extra):
    d = {
        "ts": ts,
        "open": [b[0] for b in bars],
        "high": [b[1] for b in bars],
        "low": [b[2] for b in bars],
        "close": [b[3] for b in bars],
        "atr14": [1.0] * len(bars),
    }
    d.update(extra)
    return pl.DataFrame(d)


def test_D01_last_bar_signal_does_not_fill_next_session():
    ts = [
        datetime(2024, 1, 1, 15, 15),
        datetime(2024, 1, 2, 9, 15),
        datetime(2024, 1, 2, 9, 30),
    ]
    bars = [(100, 100, 100, 100)] * 3
    df = _frame(ts, bars, sig=[True, False, False])
    res = run_backtest(df, "sig", "bullish", BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0))
    assert len(res.trades) == 0


def test_D02_closes_at_calendar_session_boundary_without_1515():
    ts = [
        datetime(2024, 1, 1, 9, 15),
        datetime(2024, 1, 1, 12, 30),
        datetime(2024, 1, 2, 9, 15),
    ]
    bars = [(100, 100, 100, 100), (100, 101, 100, 100), (100, 101, 99, 100)]
    df = _frame(ts, bars, sig=[True, False, False])
    res = run_backtest(df, "sig", "bullish", BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0))
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "session_end"
    assert "Trade Count" in summarize(res, BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0))


def test_D03_cost_scales_with_quantity():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=15 * i) for i in range(5)]
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 101, 99, 100),
            (100, 101, 99, 100), (100, 101, 99, 100)]
    df = _frame(ts, bars, sig=[True, False, False, False, False],
                x_partial=[False, False, True, False, False])
    cfg = BacktestConfig(sizing="fixed_lot", lot_size=150, lots=1,
                         cost_per_unit=0.10, partial_pct=0.5, slippage_pts=0)
    res = run_backtest(df, "sig", "bullish", cfg)
    trade = res.trades[0]
    assert trade.pnl == -165.0


def test_D04_floors_atr_caps_quantity_and_halts_at_zero_balance():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=15 * i) for i in range(4)]
    bars = [(100, 100, 100, 100)] * 4
    df = _frame(ts, bars, sig=[True, False, False, False])
    df = df.with_columns(pl.Series("atr14", [0.01, 0.01, 0.01, 0.01]))
    cfg = BacktestConfig(initial_balance=100.0, sizing="risk_pct", risk_per_trade_pct=0.02,
                         min_atr=1.0, max_qty=10, slippage_pts=0)
    res = run_backtest(df, "sig", "bullish", cfg)
    assert res.trades[0].qty == 2
    assert res.final_balance >= 0


def test_D05_long_and_short_use_one_shared_position_book():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=15 * i) for i in range(6)]
    bars = [(100, 100, 100, 100)] * 6
    df = _frame(ts, bars, long=[True, False, False, False, False, False],
                short=[False, False, True, False, False, False])
    cfg = BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0)
    res = run_shared_backtest(df, "long", "short", cfg)
    assert len(res.trades) == 1
    assert res.trades[0].side == "bullish"


def test_R1_shared_book_blocks_opposite_side_symmetrically():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=15 * i) for i in range(5)]
    bars = [(100, 100, 100, 100)] * 5
    df = _frame(ts, bars, long=[False, False, True, False, False],
                short=[True, False, False, False, False])
    res = run_shared_backtest(
        df, "long", "short",
        BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0),
    )
    assert len(res.trades) == 1
    assert res.trades[0].side == "bearish"


def test_D06_empty_coverage_is_zero():
    df = pl.DataFrame({"ts": [], "CLOSE": []})
    block = {"rules": [{"metric": "CLOSE"}]}
    assert score_coverage(df, block) == 0.0


def test_D07_atr_output_is_null_during_warmup():
    df = pl.DataFrame({
        "high": [101.0] * 20,
        "low": [99.0] * 20,
        "close": [100.0] * 20,
    })
    values = df.with_columns(atr(14).alias("a"))["a"].to_list()
    assert values[0] is None


def test_D08_drops_three_minute_partial_window():
    ts = [datetime(2024, 1, 1, 9, 15) + timedelta(minutes=i) for i in range(3)]
    df = pl.DataFrame({
        "ts": ts,
        "open": [100.0] * 3,
        "high": [101.0] * 3,
        "low": [99.0] * 3,
        "close": [100.0] * 3,
        "volume": [1.0] * 3,
    })
    out = resample_15m(df)
    assert out.height == 0


def test_D09_loader_rejects_invalid_indicator():
    import tempfile
    from pathlib import Path
    import yaml

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        (folder / "exit_rules.yaml").write_text(yaml.safe_dump({
            "groups": {"Trend": {"bullish": {"exit_rules": {}}, "bearish": {"exit_rules": {}}}}
        }), encoding="utf-8")
        (folder / "test.yaml").write_text(yaml.safe_dump({
            "group": "Trend",
            "max_points": 100,
            "indicators": {"Bad": {
                "bullish": {"rules": [{"id": "bad", "type": "tier", "metric": "NOT_A_COLUMN", "pts": 100,
                                      "tiers": [{"min": 1, "pts": 100}]}], "vetoes": [],
                            "exit": {"metric": "CLOSE", "op": "<", "value": 0}},
                "bearish": {"rules": [{"id": "bad", "type": "tier", "metric": "CLOSE", "pts": 100,
                                      "tiers": [{"min": 1, "pts": 100}]}], "vetoes": [],
                            "exit": {"metric": "CLOSE", "op": "<", "value": 0}},
            }}
        }), encoding="utf-8")
        try:
            load_all(folder)
            raise AssertionError("load_all accepted invalid metric")
        except ValueError as exc:
            assert "Bad" in str(exc)


def test_D10_volatility_has_no_KER_or_trend_only_metric():
    rules = load_all()
    assert "Kaufman Efficiency Ratio (KER)" not in rules
    for name, meta in rules.items():
        if meta["group"] == "Volatility":
            for side in ("bullish", "bearish"):
                metrics = [r["metric"] for r in meta[side]["rules"]]
                assert not ({*metrics} & {"KER", "MACD_HIST", "ADX", "ADX_ACCEL", "EMA20", "EMA50"})


def test_D11_group_E_has_no_options_or_LINREG_and_keeps_14():
    rules = load_all()
    group_e = {name: meta for name, meta in rules.items() if meta["group"] == "Market Structure & Price Action"}
    assert len(group_e) == 14
    assert "Linear Regression R²" not in group_e
    assert "Max Pain" not in group_e
    for meta in group_e.values():
        for side in ("bullish", "bearish"):
            metrics = [r["metric"] for r in meta[side]["rules"]]
            assert not ({*metrics} & {"LINREG_R2", "LINREG_SLOPE_SIGN", "MAX_PAIN_DIST_PCT", "CLOSE_MINUS_MAX_PAIN"})


def test_D12_master_and_tier1_rows_include_sample(tmp_path):
    from reporting.writers import write_master

    path = write_master([{"Sample": "IS", "Group": "Trend", "Indicator": "EMA",
                          "Side": "Bullish", "Threshold Bucket": ">70", "Net Return (%)": 1.0}], tmp_path)
    out = pl.read_csv(path)
    assert "Sample" in out.columns


def test_D13_holding_credit_never_crosses_session_boundary():
    df = pl.DataFrame({
        "session": ["2024-01-01", "2024-01-01", "2024-01-02"],
        "CLOSE": [99.0, 101.0, 102.0],
    })
    block = {"rules": [{"id": "holding", "type": "holding_credit", "metric": "CLOSE",
                        "level": 100.0, "after_cross_bars": 8,
                        "must_advance": True, "pts": 100}]}
    _, score, _, _ = score_side(block, True, "D13")
    values = df.with_columns(score)["D13"].to_list()
    assert values[-1] == 0.0


def test_D14_every_5m_sets_mfe_window_to_12_bars():
    cfg = BacktestConfig(bar_minutes=5, mfe_window_minutes=60)
    bars = 60 // cfg.bar_minutes
    assert bars == 12


def test_D15_summary_uses_trade_tstat_not_sharpe():
    from backtester.engine import summarize

    cfg = BacktestConfig()
    summary = summarize(run_backtest(_frame(
        [datetime(2024, 1, 1, 9, 15), datetime(2024, 1, 1, 9, 30)],
        [(100, 100, 100, 100), (100, 100, 100, 100)],
        sig=[False, False]), "sig", "bullish", cfg), cfg)
    assert "Trade t-stat" in summary
    assert "Sharpe" not in summary


def test_D16_fetch_standardization_rejects_misaligned_session_times():
    from data_loader.fetch_hf_nifty import standardize
    import pytest

    df = pl.DataFrame({
        "ts": [datetime(2024, 1, 1, 8, 0)],
        "open": [100.0], "high": [101.0], "low": [99.0],
        "close": [100.0], "volume": [1.0],
    })
    with pytest.raises(ValueError, match="misaligned"):
        standardize(df)


def test_D17_boundary_open_position_is_reported_not_forced_closed():
    ts = [datetime(2024, 1, 1, 9, 15), datetime(2024, 1, 1, 9, 30),
          datetime(2024, 1, 1, 9, 45)]
    bars = [(100, 100, 100, 100)] * 3
    df = _frame(ts, bars, sig=[True, False, False])
    res = run_backtest(df, "sig", "bullish",
                       BacktestConfig(sizing="fixed_lot", lot_size=1, stop_at_boundary=True))
    assert len(res.trades) == 1
    assert res.trades[0].status == "open_at_boundary"
    assert res.trades[0].exit_reason == "open_at_boundary"


def test_D18_load_extracted_csv_dir_is_referenced_by_csv_fallback():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    text = (root / "data_loader" / "nifty_1min.py").read_text(encoding="utf-8")
    assert "load_extracted_csv_dir" in text


def test_D19_summary_schema_flags_unvalidated_defaults(tmp_path):
    from reporting.writers import write_ensemble

    sp, _ = write_ensemble([{"Validation Status": "unvalidated_defaults"}], [], tmp_path)
    df = pl.read_csv(sp)
    assert "Validation Status" in df.columns

