"""Purged rolling walk-forward fold construction."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import polars as pl


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    fit_start: date
    fit_end: date
    validation_start: date
    validation_end: date
    test_start: date
    test_end: date

    def select(self, df: pl.DataFrame, sample: Literal["fit", "validation", "test"]) -> pl.DataFrame:
        bounds = {
            "fit": (self.fit_start, self.fit_end),
            "validation": (self.validation_start, self.validation_end),
            "test": (self.test_start, self.test_end),
        }
        start, end = bounds[sample]
        dates = pl.col("ts").dt.date()
        return df.filter((dates >= start) & (dates <= end))


def generate_rolling_folds(
    df: pl.DataFrame,
    fit_days: int,
    validation_days: int,
    test_days: int,
    purge_days: int = 5,
    step_days: int | None = None,
    final_oos_start: date = date(2023, 1, 1),
) -> list[WalkForwardFold]:
    """Make rolling historical folds, never using dates on/after final_oos_start.

    Purge gaps are measured in distinct trading dates and exist between each
    adjacent sample. Each interval is inclusive and non-overlapping.
    """
    if min(fit_days, validation_days, test_days) < 1 or purge_days < 0:
        raise ValueError("sample lengths must be positive and purge_days non-negative")
    step = step_days or test_days
    if step < 1:
        raise ValueError("step_days must be positive")
    trading_dates = (
        df.select(pl.col("ts").dt.date().alias("d"))
        .filter(pl.col("d") < final_oos_start)
        .unique()
        .sort("d")["d"]
        .to_list()
    )
    folds = []
    start = 0
    while True:
        fit_end_idx = start + fit_days - 1
        val_start_idx = fit_end_idx + purge_days + 1
        val_end_idx = val_start_idx + validation_days - 1
        test_start_idx = val_end_idx + purge_days + 1
        test_end_idx = test_start_idx + test_days - 1
        if test_end_idx >= len(trading_dates):
            break
        folds.append(WalkForwardFold(
            fold_id=len(folds),
            fit_start=trading_dates[start],
            fit_end=trading_dates[fit_end_idx],
            validation_start=trading_dates[val_start_idx],
            validation_end=trading_dates[val_end_idx],
            test_start=trading_dates[test_start_idx],
            test_end=trading_dates[test_end_idx],
        ))
        start += step
    return folds
