"""Correlation-filtered sequential forward floating feature selection."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TunedCandidate:
    name: str
    entry_signal: Sequence[float]
    pf_shrunk: float
    trades: int
    wins: int
    regime_metrics: Mapping[str, tuple[int, float]]


@dataclass(frozen=True)
class SFFSResult:
    members: tuple[str, ...]
    weights: dict[str, float]
    score: float
    percentile_gate: float
    gate_percentile: float
    composite_fit: tuple[float, ...]
    validation_metrics: dict


def wilson_lower_bound(wins: int, trades: int, z: float = 1.96) -> float:
    if trades <= 0:
        return 0.0
    p = wins / trades
    z2 = z * z
    return (p + z2 / (2 * trades) - z * math.sqrt((p * (1 - p) + z2 / (4 * trades)) / trades)) / (
        1 + z2 / trades
    )


def pairwise_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("entry signals must be one-dimensional and have equal lengths")
    if a.size == 0:
        return 0.0
    rho = np.corrcoef(a, b)[0, 1]
    return float(rho) if math.isfinite(float(rho)) else 0.0


class SFFSCombiner:
    def __init__(
        self,
        max_size: int = 10,
        correlation_cap: float = 0.70,
        min_wilson_lower: float = 0.25,
        min_regime_trades: int = 5,
    ):
        self.max_size = max_size
        self.correlation_cap = correlation_cap
        self.min_wilson_lower = min_wilson_lower
        self.min_regime_trades = min_regime_trades

    def weights_for(self, candidates: Sequence[TunedCandidate]) -> dict[str, float]:
        raw = {c.name: max(0.0, c.pf_shrunk - 1.0) for c in candidates}
        total = sum(raw.values())
        return {name: value / total for name, value in raw.items()} if total > 0 else {
            name: 0.0 for name in raw
        }

    def _eligible(self, candidate: TunedCandidate) -> bool:
        return wilson_lower_bound(candidate.wins, candidate.trades) >= self.min_wilson_lower

    def _uncorrelated(self, candidate, chosen, signal_map):
        return all(
            abs(pairwise_correlation(signal_map[candidate.name], signal_map[member]))
            <= self.correlation_cap
            for member in chosen
        )

    def _subset_weights(self, members: Sequence[str], weights: Mapping[str, float]) -> dict[str, float]:
        selected = {name: weights[name] for name in members}
        total = sum(selected.values())
        return {name: value / total for name, value in selected.items()} if total > 0 else selected

    def _composite(self, members, weights, score_vectors):
        first = np.asarray(score_vectors[members[0]], dtype=float)
        composite = np.zeros(first.shape, dtype=float)
        for name in members:
            values = np.asarray(score_vectors[name], dtype=float)
            if values.shape != composite.shape:
                raise ValueError("fit score vectors must have equal lengths")
            composite += weights.get(name, 0.0) * values
        return composite

    def _evaluate_gates(self, subset, metrics, weights, fit_score_vectors, percentiles, evaluate_gate):
        if evaluate_gate is None:
            return [(self._score(subset, metrics), 0.875, metrics)]
        composite = self._composite(subset, weights, fit_score_vectors)
        finite = composite[np.isfinite(composite)]
        if finite.size == 0:
            return [(-math.inf, percentile, {}) for percentile in percentiles]
        options = []
        for percentile in percentiles:
            gate = float(np.quantile(finite, percentile))
            validation_metrics = evaluate_gate(subset, weights, gate, percentile)
            options.append((self._score(subset, validation_metrics), percentile, validation_metrics))
        return options

    def _score(self, subset, metrics):
        trades = int(metrics.get("trades", 0))
        pf = float(metrics.get("profit_factor", 0.0))
        if trades <= 0 or not math.isfinite(pf):
            return -math.inf
        score = pf * math.log(trades)
        regimes = metrics.get("regimes", {})
        score -= 0.10 * sum(
            1 for values in regimes.values()
            if values.get("trades", 0) >= self.min_regime_trades and values.get("profit_factor", 0) < 1.0
        )
        return score

    def search(
        self,
        candidates: Sequence[TunedCandidate],
        signal_map: Mapping[str, Sequence[float]],
        evaluate_validation: Callable[[tuple[str, ...]], dict],
        fit_score_vectors: Mapping[str, Sequence[float]],
        percentiles: tuple[float, ...] = (0.85, 0.90),
        evaluate_gate: Callable[[tuple[str, ...], dict[str, float], float, float], dict] | None = None,
    ) -> SFFSResult | None:
        """Search candidate sets; evaluator is called only with validation subsets.

        Candidate metadata and composite weights/gates are fit-derived. The caller
        must pass validation-only metrics from evaluate_validation.
        """
        eligible = [
            c for c in candidates
            if c.pf_shrunk > 1.0 and self._eligible(c)
            and c.name in signal_map and c.name in fit_score_vectors
        ]
        by_name = {c.name: c for c in eligible}
        weights = self.weights_for(eligible)
        chosen: list[str] = []
        seen: set[tuple[str, ...]] = set()
        scored: list[tuple[float, tuple[str, ...], dict]] = []
        max_size = min(self.max_size, len(eligible))

        while len(chosen) < max_size:
            options = [
                c for c in eligible if c.name not in chosen
                and self._uncorrelated(c, chosen, signal_map)
            ]
            if not options:
                break
            ranked = []
            for candidate in options:
                subset = tuple(sorted((*chosen, candidate.name)))
                subset_weights = self._subset_weights(subset, weights)
                if evaluate_gate is None:
                    metrics = evaluate_validation(subset)
                else:
                    metrics = {}
                gate_options = self._evaluate_gates(
                    subset, metrics, subset_weights, fit_score_vectors, percentiles, evaluate_gate
                )
                score, percentile, metrics = max(gate_options, key=lambda x: x[0])
                ranked.append((score, subset, percentile, metrics))
            score, subset, percentile, metrics = max(ranked, key=lambda x: x[0])
            if not math.isfinite(score):
                break
            chosen = list(subset)
            if len(chosen) >= 2 and subset not in seen:
                scored.append((score, subset, percentile, metrics))
                seen.add(subset)

            # Floating step: remove any member whose removal improves validation score.
            improved = True
            while improved and len(chosen) > 2:
                improved = False
                current = tuple(sorted(chosen))
                current_weights = self._subset_weights(current, weights)
                if evaluate_gate is None:
                    current_metrics = evaluate_validation(current)
                else:
                    current_metrics = {}
                current_options = self._evaluate_gates(
                    current, current_metrics, current_weights, fit_score_vectors,
                    percentiles, evaluate_gate,
                )
                current_score = max(x[0] for x in current_options)
                removals = []
                for member in chosen:
                    reduced = tuple(sorted(set(chosen) - {member}))
                    reduced_weights = self._subset_weights(reduced, weights)
                    if evaluate_gate is None:
                        candidate_metrics = evaluate_validation(reduced)
                    else:
                        candidate_metrics = {}
                    options = self._evaluate_gates(
                        reduced, candidate_metrics, reduced_weights, fit_score_vectors,
                        percentiles, evaluate_gate,
                    )
                    candidate_score, candidate_percentile, candidate_metrics = max(
                        options, key=lambda x: x[0]
                    )
                    removals.append((candidate_score, reduced, candidate_percentile, candidate_metrics))
                best_remove = max(removals, key=lambda x: x[0])
                if best_remove[0] > current_score:
                    chosen = list(best_remove[1])
                    scored.append(best_remove)
                    improved = True

        if not scored:
            return None
        score, members, gate_percentile, validation_metrics = max(scored, key=lambda x: x[0])
        selected_weights = self._subset_weights(members, weights)
        composite = self._composite(members, selected_weights, fit_score_vectors)
        finite = composite[np.isfinite(composite)]
        gate = float(np.quantile(finite, gate_percentile)) if finite.size else 0.0
        return SFFSResult(
            members=members,
            weights=selected_weights,
            score=score,
            percentile_gate=gate,
            gate_percentile=gate_percentile,
            composite_fit=tuple(composite.tolist()),
            validation_metrics=validation_metrics,
        )
