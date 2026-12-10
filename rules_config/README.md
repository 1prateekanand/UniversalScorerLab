# Rule configuration

Each indicator is one block per side (`bullish` / `bearish`) in a group file.

Constraints enforced by `tests/test_rules.py`:
- Group purity: every indicator lives in exactly one group file and uses only its own group's indicators.
- 2 <= N <= 7 sub-rules per indicator.
- Sub-rule points sum to exactly 100.
- Every indicator has at least one entry-only veto or structural exit.

Rule types (`type:`):
- `tier`: `metric`, `tiers: [{min|max, pts}]` - current-state strength (Block 1).
- `fresh_cross`: `metric`, `level`, `direction` (up/down), `within` bars - trigger (Block 2).
- `holding_credit`: `metric`, `level`, `after_cross_bars: 8`, `must_advance: true` - decaying holding credit.
- `monotonic`: `metric`, `bars: 2|3` - slope/persistence (Block 3+).

Direction gate (`gate:`): Volatility blocks only. A failed gate zeroes the whole score.
Metric names are upper-case computed series (e.g. `CMF`, `RSI`) or derived names
(e.g. `CLOSE_MINUS_EMA20`). A value may also be a column name (e.g. `VWAP`, `EMA20`).

Vetoes (`vetoes:`) block NEW entries only. Exits (`exit:`) are structural and fire at t+1 open.
