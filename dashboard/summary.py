"""Static HTML leaderboard + ensemble gauge text. Live dashboard is out of scope for v1."""
from __future__ import annotations
from pathlib import Path
import polars as pl


def render_leaderboard(master_csv: Path, out_html: Path) -> Path:
    df = pl.read_csv(master_csv)
    rows = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.iter_rows()
    )
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    html = f"""<!doctype html><meta charset="utf-8"><title>UniversalScorerLab</title>
<style>body{{font-family:system-ui;margin:16px}}table{{border-collapse:collapse;font-size:12px}}
td,th{{border:1px solid #ccc;padding:4px 6px}}th{{background:#f3f3f3}}</style>
<h2>UniversalScorerLab leaderboard</h2><table><tr>{head}</tr>{rows}</table>"""
    out_html.write_text(html, encoding="utf-8")
    return out_html


def ensemble_status(bull_pct: float, bear_pct: float, tl: float = 0.75, ts: float = 0.72) -> str:
    """Entry trigger logic from spec section 7 (spread filter 0.25)."""
    if bull_pct >= tl and (bull_pct - bear_pct) >= 0.25:
        return "BUY TRIGGER ACTIVE"
    if bear_pct >= ts and (bear_pct - bull_pct) >= 0.25:
        return "SHORT TRIGGER ACTIVE"
    return "NO TRIGGER"
