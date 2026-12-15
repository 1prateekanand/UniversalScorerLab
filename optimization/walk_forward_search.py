"""Fit/validation/test orchestration with SQLite checkpoints."""
from __future__ import annotations

from typing import Callable, Sequence

import polars as pl

from backtester.walk_forward import WalkForwardFold
from optimization.sffs_combiner import SFFSCombiner, SFFSResult, TunedCandidate
from storage.store import SQLiteStore


def _selection_data(selection: SFFSResult) -> dict:
    return {
        "members": list(selection.members),
        "weights": selection.weights,
        "score": selection.score,
        "percentile_gate": selection.percentile_gate,
        "gate_percentile": selection.gate_percentile,
        "validation_metrics": selection.validation_metrics,
    }


def _restore_selection(data: dict) -> SFFSResult:
    return SFFSResult(
        members=tuple(data["members"]),
        weights=data["weights"],
        score=data["score"],
        percentile_gate=data["percentile_gate"],
        gate_percentile=data["gate_percentile"],
        composite_fit=(),
        validation_metrics=data["validation_metrics"],
    )


def run_purged_search(
    df: pl.DataFrame,
    folds: Sequence[WalkForwardFold],
    store: SQLiteStore,
    run_id: str,
    tune_fit: Callable[[pl.DataFrame, WalkForwardFold], tuple[
        Sequence[TunedCandidate], dict, dict
    ]],
    evaluate_validation: Callable[[pl.DataFrame, tuple[str, ...]], dict],
    evaluate_test: Callable[[pl.DataFrame, SFFSResult], dict],
    *,
    combiner: SFFSCombiner | None = None,
    evaluate_validation_gate: Callable[
        [pl.DataFrame, tuple[str, ...], dict[str, float], float, float], dict
    ] | None = None,
) -> list[dict]:
    """Run folds without exposing validation/test data to fit tuning or vice versa."""
    selector = combiner or SFFSCombiner()
    outputs = []
    for fold in folds:
        test = fold.select(df, "test")
        saved_selection = store.get_selection(run_id, fold.fold_id)
        selection = _restore_selection(saved_selection) if saved_selection else None
        cached_test = store.get_fold_metrics(run_id, fold.fold_id, "test")
        if cached_test is not None:
            outputs.append({
                "fold_id": fold.fold_id, "selected": selection,
                "test_metrics": cached_test, "resumed": True,
            })
            continue
        if selection is not None:
            validation_metrics = store.get_fold_metrics(
                run_id, fold.fold_id, "validation"
            )
            if validation_metrics is None:
                store.log_fold_metrics(
                    run_id, fold.fold_id, "validation",
                    selection.validation_metrics,
                )
            test_metrics = evaluate_test(test, selection)
            store.log_fold_metrics(run_id, fold.fold_id, "test", test_metrics)
            outputs.append({
                "fold_id": fold.fold_id, "selected": selection,
                "test_metrics": test_metrics, "resumed": True,
            })
            continue

        fit = fold.select(df, "fit")
        validation = fold.select(df, "validation")
        candidates, signal_map, fit_score_vectors = tune_fit(fit, fold)

        def cached_validation(subset: tuple[str, ...]) -> dict:
            key = frozenset(subset)
            metrics = store.get_subset(run_id, fold.fold_id, key)
            if metrics is None:
                metrics = evaluate_validation(validation, tuple(sorted(key)))
                store.save_subset(run_id, fold.fold_id, key, metrics)
            return metrics

        def cached_validation_gate(
            subset: tuple[str, ...], weights: dict[str, float],
            gate: float, percentile: float,
        ) -> dict:
            key = frozenset(subset)
            metrics = store.get_subset_gate(
                run_id, fold.fold_id, key, percentile, gate
            )
            if metrics is None:
                metrics = evaluate_validation_gate(
                    validation, tuple(sorted(key)), weights, gate, percentile
                )
                store.save_subset_gate(
                    run_id, fold.fold_id, key, percentile, gate, metrics
                )
            return metrics

        selected = selector.search(
            candidates, signal_map, cached_validation, fit_score_vectors,
            evaluate_gate=cached_validation_gate if evaluate_validation_gate else None,
        )
        if selected is None:
            metrics = {"status": "no_reliable_subset"}
            store.log_fold_metrics(run_id, fold.fold_id, "test", metrics)
            outputs.append({"fold_id": fold.fold_id, "test_metrics": metrics, "selected": None})
            continue

        store.save_selection(run_id, fold.fold_id, _selection_data(selected))
        store.log_fold_metrics(run_id, fold.fold_id, "validation", selected.validation_metrics)
        test_metrics = evaluate_test(test, selected)
        store.log_fold_metrics(run_id, fold.fold_id, "test", test_metrics)
        outputs.append({"fold_id": fold.fold_id, "selected": selected, "test_metrics": test_metrics})
    return outputs
