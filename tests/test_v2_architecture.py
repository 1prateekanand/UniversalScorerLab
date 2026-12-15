from datetime import date, datetime, timedelta

import polars as pl

from backtester.engine import BacktestConfig
from backtester.ensemble import Winners, tier2_run_shared
from backtester.walk_forward import generate_rolling_folds
from optimization.optuna_tuner import ConvergenceStopper, _local_bounds
from optimization.optuna_tuner import tune_indicator, build_regime_tags
from optimization.sffs_combiner import SFFSCombiner, TunedCandidate, pairwise_correlation
from optimization.walk_forward_search import run_purged_search
from storage.store import SQLiteStore


class _Trial:
    def __init__(self, value, state="COMPLETE"):
        self.value = value
        self.state = type("State", (), {"name": state})()


class _Study:
    stopped = False

    def stop(self):
        self.stopped = True


def test_walk_forward_folds_have_purge_and_hold_out_final_oos():
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(90)]
    df = pl.DataFrame({"ts": [datetime.combine(d, datetime.min.time()) for d in dates]})
    folds = generate_rolling_folds(
        df, fit_days=10, validation_days=5, test_days=5,
        purge_days=3, step_days=5, final_oos_start=date(2020, 3, 1),
    )
    assert folds
    fold = folds[0]
    fit = fold.select(df, "fit")
    val = fold.select(df, "validation")
    test = fold.select(df, "test")
    assert fit["ts"].max().date() < val["ts"].min().date()
    assert (val["ts"].min().date() - fit["ts"].max().date()).days > 3
    assert val["ts"].max().date() < test["ts"].min().date()
    assert test["ts"].max().date() < date(2020, 3, 1)


def test_convergence_stopper_stops_after_patience_completed_trials():
    stopper = ConvergenceStopper(patience=3, min_delta=0.01)
    study = _Study()
    for value in (1.0, 1.0, 1.005, 1.009):
        stopper(study, _Trial(value))
    assert study.stopped
    assert stopper.stale_trials == 3


def test_local_polish_bounds_stay_within_ten_percent():
    local = _local_bounds(
        {"lookback": {"min": 1, "max": 100, "step": 1},
         "threshold": {"min": 0.0, "max": 1.0, "step": 0.01}},
        {"lookback": 50, "threshold": 0.5},
    )
    assert (local["lookback"]["min"], local["lookback"]["max"]) == (45, 55)
    assert abs(local["threshold"]["min"] - 0.45) < 1e-12
    assert abs(local["threshold"]["max"] - 0.55) < 1e-12


def test_optuna_tuner_uses_fit_slice_and_runs_local_polish():
    fit = pl.DataFrame({"bar": list(range(20))})
    received = []

    def evaluate(slice_, params):
        assert slice_.height == 20
        received.append(params)
        return {"trades": 200, "profit_factor": 1.5, "max_dd": 10.0}

    result = tune_indicator(
        "synthetic", "bullish", fit,
        {"cutoff": {"min": 1.0, "max": 3.0, "step": 1.0}},
        evaluate, max_trials=3, patience=2, min_trades=150,
    )
    assert result["status"] == "complete"
    assert result["stage1_trials"] <= 3
    assert result["stage2_trials"] <= 3
    assert len(received) >= 2


def test_regime_tags_use_prior_trailing_percentile():
    df = pl.DataFrame({
        "ADX": [26.0, 20.0, 20.0, 20.0],
        "CHOP": [50.0, 62.0, 62.0, 50.0],
        "ATR_PCT": [1.0, 2.0, 3.0, 100.0],
    })
    tagged = build_regime_tags(df, percentile_window=2)
    assert tagged["REGIME_TRENDING"].to_list() == [True, False, False, False]
    assert tagged["REGIME_SIDEWAYS"].to_list() == [False, True, True, False]
    assert tagged["REGIME_VOLATILE"][0] is False
    assert tagged["REGIME_VOLATILE"][3] is True


def test_sffs_excludes_candidates_correlated_above_threshold():
    a = [0, 0, 1, 1, 0, 1, 0, 1]
    correlated = [0, 0, 1, 1, 0, 1, 0, 1]
    independent = [0, 1, 0, 1, 1, 0, 1, 0]
    candidates = [
        TunedCandidate("A", a, 1.4, 100, 90, {}),
        TunedCandidate("B", independent, 1.3, 100, 90, {}),
        TunedCandidate("C", correlated, 1.2, 100, 90, {}),
    ]
    assert abs(pairwise_correlation(a, correlated)) > 0.70

    def evaluate(names):
        score = 10 if "A" in names else 8 if "B" in names else 1
        if len(names) == 2 and "A" in names and "B" in names:
            score = 20
        return {"trades": 100, "profit_factor": score, "regimes": {}}

    result = SFFSCombiner(max_size=3).search(
        candidates,
        {c.name: c.entry_signal for c in candidates},
        evaluate,
        {c.name: c.entry_signal for c in candidates},
    )
    assert result is not None
    assert not ({"A", "C"} <= set(result.members))


def test_sffs_selects_fit_derived_gate_on_validation():
    signals = {
        "A": [0, 1, 2, 3, 4, 5, 6, 7],
        "B": [7, 5, 3, 1, 0, 2, 4, 6],
    }
    candidates = [
        TunedCandidate("A", signals["A"], 1.5, 100, 90, {}),
        TunedCandidate("B", signals["B"], 1.4, 100, 90, {}),
    ]
    evaluated = []

    def gate_evaluator(names, weights, gate, percentile):
        evaluated.append((names, weights, gate, percentile))
        return {
            "trades": 100,
            "profit_factor": 2.0 if percentile == 0.90 else 1.0,
            "regimes": {},
        }

    result = SFFSCombiner(max_size=2).search(
        candidates, signals, lambda _: {}, signals,
        evaluate_gate=gate_evaluator,
    )
    assert result is not None
    assert result.gate_percentile == 0.90
    assert abs(result.percentile_gate - 5.5444444444) < 1e-8
    assert len(evaluated) == 6
    assert all(sum(weights.values()) == 1.0 for _, weights, _, _ in evaluated)


def test_shared_ensemble_uses_frozen_gates_and_directional_spread_filter():
    start = datetime(2024, 1, 1, 9, 15)
    df = pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(4)],
        "open": [100.0] * 4, "high": [100.2] * 4,
        "low": [99.8] * 4, "close": [100.0] * 4, "atr14": [1.0] * 4,
        "ENS_BULL_PCT": [0.8] * 4, "ENS_BEAR_PCT": [0.6] * 4,
        "ENS_BULL_GATE": [0.75] * 4, "ENS_BEAR_GATE": [0.65] * 4,
        "ENS_BULL_VETO": [False] * 4, "ENS_BEAR_VETO": [False] * 4,
        "ENS_EXIT_LONG": [False] * 4, "ENS_EXIT_SHORT": [False] * 4,
        "ENS_PARTIAL_LONG": [False] * 4, "ENS_PARTIAL_SHORT": [False] * 4,
        "LAST_SWING_LOW": [None] * 4, "LAST_SWING_HIGH": [None] * 4,
    })
    result = tier2_run_shared(
        df, Winners(), {},
        BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0),
    )
    assert not result.trades

    result = tier2_run_shared(
        df, Winners(), {},
        BacktestConfig(sizing="fixed_lot", lot_size=1, slippage_pts=0),
        spread_filter=0.0,
    )
    assert len(result.trades) == 1
    assert result.trades[0].side == "bullish"


def test_sqlite_store_resumes_config_and_memoizes_unordered_subsets(tmp_path):
    store = SQLiteStore(tmp_path / "state.sqlite")
    run_id = store.create_run({"seed": 42}, run_id="run-a")
    assert (tmp_path / "runs" / "run-a" / "config_used.yaml").exists()
    store.save_subset(run_id, 0, frozenset({"B", "A"}), {"pf": 1.2})
    assert store.get_subset(run_id, 0, frozenset({"A", "B"})) == {"pf": 1.2}
    store.save_subset_gate(run_id, 0, frozenset({"A", "B"}), 0.90, 0.8, {"pf": 1.3})
    assert store.get_subset_gate(run_id, 0, frozenset({"B", "A"}), 0.90, 0.8) == {"pf": 1.3}
    assert store.resume_run(run_id) == {"seed": 42}
    saved = store.save_config(run_id, tmp_path / "config_used.yaml")
    assert saved.exists()


def test_walk_forward_search_keeps_fit_validation_and_test_callbacks_isolated(tmp_path):
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(40)]
    df = pl.DataFrame({"ts": [datetime.combine(d, datetime.min.time()) for d in dates]})
    folds = generate_rolling_folds(
        df, fit_days=5, validation_days=5, test_days=5,
        purge_days=1, step_days=5, final_oos_start=date(2020, 2, 1),
    )
    store = SQLiteStore(tmp_path / "state.sqlite")
    run_id = store.create_run({"seed": 1})
    calls = []

    def tune_fit(fit, fold):
        assert fit["ts"].max().date() == fold.fit_end
        calls.append("fit")
        candidate = TunedCandidate("A", [0, 0, 1, 1], 1.5, 100, 90, {})
        other = TunedCandidate("B", [0, 1, 0, 1], 1.4, 100, 90, {})
        return [candidate, other], {"A": candidate.entry_signal, "B": other.entry_signal}, {
            "A": candidate.entry_signal, "B": other.entry_signal,
        }

    def validation_eval(validation, subset):
        assert validation["ts"].min().date() >= folds[0].validation_start
        calls.append("validation")
        return {"trades": 100, "profit_factor": 2.0 if len(subset) == 2 else 1.0}

    def validation_gate_eval(validation, subset, weights, gate, percentile):
        assert validation["ts"].min().date() >= folds[0].validation_start
        assert set(weights) == set(subset)
        calls.append("validation_gate")
        return {"trades": 100, "profit_factor": 2.0, "regimes": {}}

    def test_eval(test, selection):
        assert test["ts"].min().date() >= folds[0].test_start
        calls.append("test")
        return {"trades": 42}

    results = run_purged_search(
        df, folds[:1], store, run_id, tune_fit, validation_eval, test_eval,
        combiner=SFFSCombiner(max_size=2),
        evaluate_validation_gate=validation_gate_eval,
    )
    assert results[0]["test_metrics"] == {"trades": 42}
    assert results[0]["selected"].members
    assert calls.count("fit") == 1
    assert calls.count("test") == 1
    gate_count = calls.count("validation_gate")
    assert gate_count > 0
    second = run_purged_search(df, folds[:1], store, run_id, tune_fit, validation_eval, test_eval)
    assert second[0]["resumed"] is True
    assert second[0]["selected"].members == results[0]["selected"].members
    assert calls.count("validation_gate") == gate_count
    assert calls.count("fit") == 1
