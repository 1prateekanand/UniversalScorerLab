from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtester.engine import BacktestConfig, Result, run_backtest
from backtester.ensemble import Winners, tier2_run, tier2_run_shared
from data_loader import feeds
from dashboard.summary import ensemble_status
from indicators.library_levels import _prior_session_levels, add_levels
from indicators.library_signals import _percentile_rank
from indicators.scorer import _flag, score_side
from optimization.walk_forward_search import run_purged_search
from reporting.writers import write_ensemble, write_final_audit_signoff
from rules_config.loader import load_all
from storage.store import SQLiteStore
from backtester.walk_forward import WalkForwardFold
import scripts.optimize_is_oos as optimizer


ROOT = Path(__file__).resolve().parents[1]
START = datetime(2024, 1, 2, 9, 15)


def _bars(count, start=START, **extra):
    return pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(count)],
        "open": [100.0] * count,
        "high": [100.2] * count,
        "low": [99.8] * count,
        "close": [100.0] * count,
        "atr14": [1.0] * count,
        **extra,
    })


def test_build_base_frame_returns_frame_and_volume_coverage_report(monkeypatch):
    start = datetime(2024, 1, 2, 9, 15)
    timestamps = [start, start + timedelta(minutes=1)]
    adjusted = pl.DataFrame({
        "ts": timestamps, "open": [100.0, 101.0], "high": [101.0, 102.0],
        "low": [99.0, 100.0], "close": [100.5, 101.5], "volume": [10.0, 0.0],
    })
    raw = pl.DataFrame({
        "ts": timestamps, "open": [100.0, 101.0], "high": [101.0, 102.0],
        "low": [99.0, 100.0], "close": [100.5, 101.5],
    })
    options = pl.DataFrame({
        "ts": timestamps, "vix": [12.0, 12.5], "atm_straddle": [100.0, 101.0],
        "pcr": [1.0, 1.1], "max_pain": [100.0, 100.0], "basis": [0.0, 0.0],
        "adr": [1.0, 1.0],
    })
    source_frames = {"adjusted": adjusted, "raw": raw, "options": options}
    monkeypatch.setattr(feeds, "load_bars", lambda path: source_frames[path])

    frame, report = feeds.build_base_frame("adjusted", "raw", "options", every="1m")

    assert frame.height == 2
    assert report["rows"] == 2
    assert report["first"] == str(timestamps[0])
    assert report["last"] == str(timestamps[-1])
    assert report["source"] == "adjusted=adjusted; raw=raw; options=options"
    assert report["per_year_volume_coverage"].row(0, named=True) == {
        "yr": 2024, "bars": 2, "volume_pct": 50.0,
    }


def test_gap_analysis_bearish_exit_uses_gap_mid():
    exit_rule = load_all()["Gap Analysis"]["bearish"]["exit"]
    assert exit_rule == {"metric": "CLOSE", "op": ">", "value": "GAP_MID"}


def test_fibonacci_score_uses_percentage_scale_in_both_directions():
    rules = load_all()["Fibonacci Retracement"]
    for side in ("bullish", "bearish"):
        block = rules[side]
        _, score, _, _ = score_side(block, side == "bullish", f"fib_{side}")
        values = [55.0, 40.0, 25.0, 10.0]
        df = pl.DataFrame({
            "FIB_RETRACE_PCT": values,
            "CLOSE_MINUS_FIB_618": [1.0] * 4,
            "session": ["2024-01-02"] * 4,
        })
        result = df.with_columns(score)[f"fib_{side}"].to_list()
        assert result == [40.0, 30.0, 12.0, 0.0]
        tiers = next(r for r in block["rules"] if r["id"] == "golden_zone")["tiers"]
        assert [tier["min"] for tier in tiers] == [50.0, 38.2, 23.6]

    timestamps = [datetime(2024, 1, 2, 9, 15) + timedelta(minutes=i) for i in range(21)]
    levels = add_levels(pl.DataFrame({
        "ts": timestamps,
        "session": [date(2024, 1, 2)] * 21,
        "raw_open": [110.0] * 21, "raw_high": [120.0] * 21,
        "raw_low": [100.0] * 21, "raw_close": [110.0] * 21,
        "volume": [1.0] * 21,
    }))
    assert levels["FIB_RETRACE_PCT"][-1] == 50.0


def test_bandwidth_percentile_score_uses_percentage_scale_in_both_directions():
    rules = load_all()["Bollinger Bandwidth"]
    for side in ("bullish", "bearish"):
        block = rules[side]
        _, score, _, _ = score_side(block, side == "bullish", f"bw_{side}")
        df = pl.DataFrame({
            "CLOSE_MINUS_MB": [1.0] * 3 if side == "bullish" else [-1.0] * 3,
            "BW_PERCENTILE_20": [5.0, 20.0, 30.0],
            "BW_MINUS_SMA10": [1.0] * 3,
            "BANDWIDTH": [1.0] * 3,
            "BW_HIGH_20": [10.0] * 3,
            "session": ["2024-01-02"] * 3,
        })
        result = df.with_columns(score)[f"bw_{side}"].to_list()
        assert result == [35.0, 18.0, 0.0]
        tiers = next(r for r in block["rules"] if r["id"] == "squeeze_state")["tiers"]
        assert [tier["max"] for tier in tiers] == [10.0, 25.0]
    assert _percentile_rank(np.arange(21, dtype=float), 20)[20] == 100.0


def test_custom_no_entry_time_blocks_1430_and_1445_entries():
    start = datetime(2024, 1, 2, 14, 15)
    cfg = BacktestConfig(
        no_entry_from=time(14, 30), lot_size=1, slippage_pts=0,
        sizing="fixed_lot",
    )
    bars = _bars(4, start=start)
    for signal in ([False, True, False, False], [False, False, True, False]):
        assert not run_backtest(
            bars.with_columns(pl.Series("sig", signal)), "sig", "bullish", cfg
        ).trades


def test_custom_late_cutoff_replaces_the_default_1500_cutoff():
    start = datetime(2024, 1, 2, 14, 45)
    bars = _bars(3, start=start, sig=[True, False, False])
    cfg = BacktestConfig(
        no_entry_from=time(15, 5), lot_size=1, slippage_pts=0,
        sizing="fixed_lot",
    )

    result = run_backtest(bars, "sig", "bullish", cfg)

    assert result.trades[0].entry_ts == datetime(2024, 1, 2, 15, 0)


def test_intraday_exit_cooldown_blocks_reentry_for_structural_stagnation_and_max_hold():
    cases = (
        ("structural", {"x_full": [False, False, True] + [False] * 7}, {}, 7),
        ("stagnation", {}, {"mode": "tier2", "stagnation_bars": 2}, 8),
        ("max_hold", {}, {"max_hold_bars": 2}, 8),
    )
    for reason, exit_columns, config, reentry_bar in cases:
        count = 10
        extra = {"sig": [False] + [True] * (count - 1)}
        extra.update(exit_columns)
        frame = _bars(count, **extra)
        cfg = BacktestConfig(
            lot_size=1, sizing="fixed_lot", slippage_pts=0,
            cooldown_bars=2, **config,
        )
        result = run_backtest(frame, "sig", "bullish", cfg)
        assert result.trades[0].exit_reason == reason
        assert result.trades[1].entry_ts == START + timedelta(minutes=15 * reentry_bar)


def test_relative_veto_threshold_multiplies_by_rel_to_and_is_required_metric():
    expression = _flag({
        "metric": "BANDWIDTH", "op": ">", "value": 1.25, "rel_to": "BW_HIGH_20",
    })
    result = pl.DataFrame({
        "BANDWIDTH": [12.4, 12.6, 20.0],
        "BW_HIGH_20": [10.0, 10.0, 20.0],
    }).select(expression).to_series().to_list()
    assert result == [False, True, False]

    from main import required_metrics
    required = required_metrics({
        "rules": [], "vetoes": [{
            "metric": "BANDWIDTH", "rel_to": "BW_HIGH_20",
        }],
    })
    assert required == {"BANDWIDTH", "BW_HIGH_20"}


def test_weekly_levels_keep_iso_year_boundary_in_one_week():
    sessions = [date(2024, 12, 23), date(2024, 12, 30), date(2025, 1, 2)]
    df = pl.DataFrame({
        "session": sessions,
        "raw_high": [110.0, 120.0, 130.0],
        "raw_low": [90.0, 100.0, 110.0],
        "raw_close": [100.0, 110.0, 120.0],
        "raw_open": [100.0, 110.0, 120.0],
    })

    levels = _prior_session_levels(df)

    assert levels["PWH"].to_list() == [None, 110.0, 110.0]
    assert levels["PWL"].to_list() == [None, 90.0, 90.0]


def test_tier2_sweeps_report_trail_mult_and_partial_atr(monkeypatch, capsys):
    monkeypatch.setattr(optimizer, "add_composite", lambda frame, *_: (frame, {}))
    monkeypatch.setattr(optimizer, "tier2_run", lambda *_: Result())
    monkeypatch.setattr(optimizer, "metric_row", lambda *_: {
        "Trades": 50, "Win Rate %": 50.0, "Profit Factor": 2.0,
        "Profit Factor Display": "2.000", "Expectancy pts": 1.0,
        "Max DD %": 10.0, "Net Return %": 5.0,
    })
    df = pl.DataFrame({
        "ts": [datetime(2020, 1, 2), datetime(2024, 1, 2)],
    })
    result, _, _ = optimizer.sweep_side(df, {}, Winners(), "bullish")

    assert result["partial_atr"] == 1.0
    assert result["trail_mult"] == 0.5
    assert "trail_atr" not in result
    optimizer.print_table("bullish", result)
    output = capsys.readouterr().out
    assert "partial_atr=1.0" in output
    assert "trail_mult=0.5" in output
    assert "trail_atr" not in output


def test_resumed_selection_backfills_missing_validation_metrics(tmp_path):
    store = SQLiteStore(tmp_path / "resume.sqlite")
    run_id = store.create_run({"seed": 1})
    fold = WalkForwardFold(
        fold_id=0,
        fit_start=date(2020, 1, 1), fit_end=date(2020, 1, 2),
        validation_start=date(2020, 1, 4), validation_end=date(2020, 1, 5),
        test_start=date(2020, 1, 7), test_end=date(2020, 1, 8),
    )
    selection = {
        "members": ["A"], "weights": {"A": 1.0}, "score": 1.5,
        "percentile_gate": 1.0, "gate_percentile": 0.9,
        "validation_metrics": {"trades": 17, "profit_factor": 1.4},
    }
    store.save_selection(run_id, fold.fold_id, selection)
    df = pl.DataFrame({
        "ts": [datetime(2020, 1, 7), datetime(2020, 1, 8)],
        "value": [1, 2],
    })

    result = run_purged_search(
        df, [fold], store, run_id,
        tune_fit=lambda *_: (_ for _ in ()).throw(AssertionError("fit should not run")),
        evaluate_validation=lambda *_: (_ for _ in ()).throw(
            AssertionError("validation should not run")
        ),
        evaluate_test=lambda *_: {"trades": 3},
    )

    assert result[0]["resumed"] is True
    assert store.get_fold_metrics(run_id, fold.fold_id, "validation") == selection[
        "validation_metrics"
    ]


def test_ensemble_spread_filter_matches_dashboard_status():
    assert ensemble_status(0.8, 0.6) == "NO TRIGGER"

    df = _bars(
        4,
        ENS_BULL_PCT=[0.8] * 4, ENS_BEAR_PCT=[0.6] * 4,
        ENS_BULL_GATE=[0.75] * 4, ENS_BEAR_GATE=[0.65] * 4,
        ENS_BULL_VETO=[False] * 4, ENS_BEAR_VETO=[False] * 4,
        ENS_EXIT_LONG=[False] * 4, ENS_EXIT_SHORT=[False] * 4,
        ENS_PARTIAL_LONG=[False] * 4, ENS_PARTIAL_SHORT=[False] * 4,
        LAST_SWING_LOW=[None] * 4, LAST_SWING_HIGH=[None] * 4,
    )
    cfg = BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0)

    shared = tier2_run_shared(df, Winners(), {}, cfg)
    long_only = tier2_run(df, "bullish", Winners(), {}, cfg)

    assert not shared.trades
    assert not long_only.trades


def test_summary_and_signoff_outputs_are_utf8_rupee_without_mojibake(tmp_path):
    summary, _ = write_ensemble([{
        "Sample": "OOS", "Side": "Shared",
        "Capital Allocation": "₹10,000 total shared book",
        "Trade Count": 2, "Net Return (%)": 1.0, "Profit Factor": 1.2,
        "Validation Status": "unvalidated_defaults",
    }], [], tmp_path)
    signoff = write_final_audit_signoff(summary, tmp_path)
    summary_text = summary.read_bytes().decode("utf-8")
    signoff_text = signoff.read_bytes().decode("utf-8")
    mojibake = "₹".encode("utf-8").decode("cp1252")

    assert "₹" in summary_text and "₹" in signoff_text
    assert mojibake not in summary_text and mojibake not in signoff_text
    for relative in (
        "backtester/engine.py", "reporting/writers.py", "main.py", "README.md",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert mojibake not in source
