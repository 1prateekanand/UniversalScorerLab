"""Sustained high-score episode extractor (>= min_minutes above a threshold)."""
from __future__ import annotations
import polars as pl
from datetime import time

THRESHOLDS = (70, 80, 90)


def extract_episodes(df: pl.DataFrame, score_col: str, indicator: str, side: str,
                     thresh: int, min_minutes: int = 30, bar_minutes: int = 15) -> list[dict]:
    """df must contain ts, close, score_col, and be sorted by ts (1-minute bars)."""
    above = (df[score_col] > thresh).to_list()
    ts = df["ts"].to_list()
    close = df["close"].to_list()
    scores = df[score_col].to_list()
    episodes, i, n = [], 0, len(above)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while (j < n and above[j] and ts[j].date() == ts[i].date()
               and ts[j].time() <= time(15, 15)):
            j += 1
        duration = (j - i) * bar_minutes
        if duration >= min_minutes:
            exit_idx = j - 1
            post_idx = min(exit_idx + max(1, 30 // bar_minutes), n - 1)
            seg = scores[i:j]
            episodes.append({
                "Indicator": indicator, "Side": side, "Threshold": thresh,
                "Date": ts[i].date().isoformat(), "Start Time": ts[i].strftime("%H:%M"),
                "End Time": ts[j - 1].strftime("%H:%M"), "Duration (Mins)": duration,
                "Peak Score": round(max(seg), 2), "Avg Score": round(sum(seg) / len(seg), 2),
                "Nifty Entry Price": close[i], "Nifty Exit Price": close[exit_idx],
                "Net Move (Pts)": round(close[exit_idx] - close[i], 2),
                "Post-30m Continuation (Pts)": round(close[post_idx] - close[exit_idx], 2),
            })
        i = j
    return episodes
