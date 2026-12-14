"""Optuna rule tuner. Evaluation callbacks receive only the supplied fit slice."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import polars as pl
import yaml


class ConvergenceStopper:
    def __init__(self, patience: int = 50, min_delta: float = 0.01):
        if patience < 1 or min_delta < 0:
            raise ValueError("patience must be positive and min_delta non-negative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = -math.inf
        self.stale_trials = 0

    def __call__(self, study, trial) -> None:
        if trial.state.name != "COMPLETE" or trial.value is None:
            return
        current = float(trial.value)
        if current >= self.best_value + self.min_delta:
            self.best_value = current
            self.stale_trials = 0
        else:
            self.stale_trials += 1
        if self.stale_trials >= self.patience:
            study.stop()


def load_search_space(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_regime_tags(df: pl.DataFrame, percentile_window: int = 750) -> pl.DataFrame:
    """Create trailing-only regime flags; the current ATR percentile uses prior bars."""
    if percentile_window < 1:
        raise ValueError("percentile_window must be positive")
    adx_name = "ADX_14" if "ADX_14" in df.columns else "ADX"
    chop_name = "CHOP_14" if "CHOP_14" in df.columns else "CHOP"
    atr_name = "ATRP_14" if "ATRP_14" in df.columns else "ATR_PCT"
    atr_pct = pl.col(atr_name)
    trailing_q75 = atr_pct.rolling_quantile(
        quantile=0.75, window_size=percentile_window, min_samples=percentile_window
    ).shift(1)
    trending = pl.col(adx_name) > 25
    return df.with_columns(
        trending.alias("REGIME_TRENDING"),
        ((pl.col(chop_name) > 61.8) & ~trending).alias("REGIME_SIDEWAYS"),
        (atr_pct > trailing_q75).fill_null(False).alias("REGIME_VOLATILE"),
    )


def _suggest(trial, bounds: dict[str, dict], prefix: str = "") -> dict[str, float | int]:
    params = {}
    for name, spec in bounds.items():
        key = f"{prefix}{name}"
        lo, hi, step = spec["min"], spec["max"], spec["step"]
        if all(isinstance(v, int) for v in (lo, hi, step)):
            params[name] = trial.suggest_int(key, lo, hi, step=step)
        else:
            params[name] = trial.suggest_float(key, lo, hi, step=step)
    return params


def _local_bounds(bounds: dict, best: dict) -> dict:
    local = {}
    for name, spec in bounds.items():
        step = spec["step"]
        center = best[name]
        radius = abs(center) * 0.10
        lo = max(spec["min"], center - radius)
        hi = min(spec["max"], center + radius)
        origin = spec["min"]
        first_step = math.ceil((lo - origin) / step - 1e-12)
        last_step = math.floor((hi - origin) / step + 1e-12)
        if first_step <= last_step:
            lo = origin + first_step * step
            hi = origin + last_step * step
            if not all(isinstance(v, int) for v in (origin, spec["max"], step)):
                precision = len(f"{step:.12f}".rstrip("0").split(".")[-1])
                lo, hi = round(lo, precision), round(hi, precision)
        else:
            lo = hi = center
        local[name] = {**spec, "min": lo, "max": hi}
    return local


def tune_indicator(
    indicator: str,
    side: str,
    fit_slice: pl.DataFrame,
    bounds: dict[str, dict],
    evaluate_fit: Callable[[pl.DataFrame, dict], dict],
    *,
    max_trials: int = 1000,
    patience: int = 50,
    min_delta: float = 0.01,
    min_trades: int = 150,
    max_dd_cap: float = 35.0,
    prior_strength: float = 30.0,
) -> dict:
    """Two-stage TPE optimization; evaluate_fit is never given validation or test rows."""
    import optuna

    if fit_slice.is_empty():
        raise ValueError("fit_slice cannot be empty")

    def objective_for(space):
        def objective(trial):
            params = _suggest(trial, space)
            metrics = evaluate_fit(fit_slice, params)
            trades = int(metrics["trades"])
            pf = float(metrics["profit_factor"])
            max_dd = float(metrics["max_dd"])
            if trades < min_trades or not math.isfinite(pf) or max_dd > max_dd_cap:
                return -math.inf
            shrunk_pf = 1.0 + (pf - 1.0) * trades / (trades + prior_strength)
            trial.set_user_attr("metrics", metrics)
            trial.set_user_attr("pf_shrunk", shrunk_pf)
            return shrunk_pf * math.log(trades)
        return objective

    def optimize(space, trials):
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        stopper = ConvergenceStopper(patience, min_delta)
        study.optimize(objective_for(space), n_trials=trials, callbacks=[stopper])
        return study

    stage1 = optimize(bounds, max_trials)
    if not stage1.best_trials or not math.isfinite(float(stage1.best_value)):
        return {"indicator": indicator, "side": side, "status": "no_valid_trials"}
    local = _local_bounds(bounds, stage1.best_params)
    stage2 = optimize(local, max_trials)
    best = stage2.best_trial if stage2.best_trials and math.isfinite(float(stage2.best_value)) else stage1.best_trial
    return {
        "indicator": indicator,
        "side": side,
        "status": "complete",
        "params": best.params,
        "value": best.value,
        "metrics": best.user_attrs.get("metrics", {}),
        "stage1_trials": len(stage1.trials),
        "stage2_trials": len(stage2.trials),
    }
