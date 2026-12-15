# UniversalScorerLab v1

Isolated backtesting lab for NIFTY indicators, built from the Bullish and Bearish
indicator specs (51 indicators, 5 groups).

## Layout
```
data_loader/   feeds (ADJUSTED_FUTURES, RAW_PRICE, OPTIONS), 15m resampling, rollover adjust, session flags
indicators/    primitives (EMA, ATR, RSI, MACD, ROC, BB width, KER, CMF, VWAP, CPR, Donchian),
               registry (computed series), scorer (100-pt rule engine)
rules_config/  YAML rule blocks per group + loader
backtester/    isolated backtest (ATR stop, costs, cooldown, 15:15 square-off), sustained-episode extractor
reporting/     master evaluation CSV, episode audit CSV, combined Excel
dashboard/     static HTML leaderboard, ensemble trigger logic (BUY / SHORT / NO TRIGGER)
tests/         rule-config validation (2-7 rules, 100-pt sums, exits) and scorer checks
main.py        pipeline entry point
```

## Run
```
pip install -r requirements.txt
python -m pytest -q tests
python main.py --adjusted data/adj.parquet --raw data/raw.parquet --options data/opt.parquet --out output
```
Inputs are parquet or CSV with a `ts` column plus OHLCV (`open, high, low, close, volume, oi`).
Options file needs `ts, vix, atm_straddle, pcr, max_pain, basis, adr`.

## Data
Put the 1-minute archive at `data/nifty_1min_2017_2026.zip` (included). Run with
`python main.py --nifty-zip data/nifty_1min_2017_2026.zip --out output`.
See `data/README.md` for coverage and limitations (spot only, no options or futures, volume null before 2026).

Pipeline options:
- `--split-date YYYY-MM-DD` for an IS/OOS walk-forward split; use `--split-date none` for a Full run.
- `--every 15m` or `--every 5m` selects bar size; MFE and stagnation windows are converted to bars dynamically.
- `min_atr` is configured in `BacktestConfig` (`0.5` points by default) to floor ATR sizing and stop distances.

## Known issues (read before trusting results)
- **P&L sizing remains approximate.** Risk-percent sizing does not model futures margin or historical lot sizes.
- Results depend on the local data file and parameter defaults; inspect coverage and validation status.

## Status (v2 architecture)
The local merged NIFTY volume Parquet is used when present. Its 2017-2025 volume coverage and 2026 partial
coverage are printed at run time and written to `data_coverage.csv`.

What works now:
- **Loader:** `data_loader/fetch_hf_nifty.py` (download + standardize to IST, dedupe, Parquet).
  `data_loader/nifty_1min.py` reads the Parquet or the zip and reports per-year volume coverage
  (`output/data_coverage.csv`). `--source auto` prefers the Parquet when present.
- **Sizing (default `risk_pct`):** qty = floor(equity x 2% / ATR14), set at bar t+1. Qty < 2 uses the
  1-lot fallback. Qty < 1 skips the signal. Entries stop when equity <= 0.
  `fixed_lot` mode is available: lots x lot size, with a configurable starting balance (e.g. 2,00,000).
- **Pure points:** Cumulative Net Points and Max Drawdown (Pts) in every sheet, alongside ₹ balance and Max DD (%).
- **Saved Drawdown:** counterfactual. A trade that armed a ratchet and exited beyond the initial stop
  saves max(0, realized + entry ATR) points per unit. It sums per-unit points, not rupees.
- Tier 2 evaluates the five groups and routes Long/Short signals into one shared chronological position book.
- Split runs write per-indicator IS/OOS rows to `master_evaluation.csv`; the leaderboard and audit sign-off
  are generated next to the run outputs.

Known limits:
- Gap-through fills can lose more than 2% of equity (for example, a 2-ATR gap costs 4%).
- Options-feed metrics (VIX, straddle, PCR, basis, ADR, OI) are still null, so those flags never fire.
- Veto thresholds support relative values through `rel_to`. `Trade t-stat` is per trade (mu/sigma * sqrt(n)); it is not an annualised Sharpe ratio.

## Tests
`python -m pytest -q tests`.

## Exit architecture (Two-Tier)
Tier 1 (isolated indicator): initial ATR(14) stop + the indicator's own group exit spec from
`rules_config/exit_rules.yaml` (merged into each indicator's block as `exit_rules`):
break-even at +1 ATR, ratcheted 1.5 ATR trail (0.6 when the group's tighten flag is on),
group partial (50%, once per trade), group structural exit, and 15:15 square-off.
Tier 2 (5-group ensemble): `BacktestConfig(mode="tier2")` adds the runner trail at 0.75 ATR after a
partial, a fractal trail (tighter of Chandelier and fractal, 0.2 ATR buffer), a 6-bar stagnation stop
(exit if MFE < 0.5 ATR), and structural exits fed by ensemble flags (`x_full`, `x_partial` columns).
The `partial_atr` threshold is the Tier 2 MFE-in-ATR trigger for partial booking; Tier 2 sweeps vary
this threshold separately from the `trail_mult`.
Both directions are evaluated bar-by-bar against one capital book; an open trade blocks the opposite side.

Timing: signals on closed bar t execute at bar t+1 open. Stops and trails are intrabar
from t+1 onward and use ATR(14) from bar t. Entries are never on an exit bar.
Cooldown: after a stop-out, structural, stagnation, or max-hold exit at bar s, signals on s+1 and s+2 are blocked.

Metric definitions:
- Exit Breakdown (%): share of exit LEGS by reason. A partial is one leg, so it counts too.
- MFE Capture Ratio (%): average realized points / average MFE over the first 60 minutes, x100.
- Saved Drawdown (Pts): for trades that armed break-even/trail (or booked a partial) and ended on a
  trailing stop, sum of max(0, realized points + entry ATR). This is points kept versus a full
  initial stop-out at -1 ATR.
- Unresolved Exit Flags: count of exit-flag metrics that are not computed yet. Those flags are
  ignored, so the Tier 1 exit logic is incomplete for that indicator.

Bars: scoring and execution run on 15-minute closed bars (`--every 15m`, the default).
Use `--every 1m` for the old 1-minute behaviour.

## Assumptions to confirm
- **Capital scope:** Tier 2 Long and Short signals execute bar-by-bar on one mutually exclusive book
  with ₹10,000 total initial capital. Tier 1 indicator backtests remain isolated diagnostics.
- `ensemble_500pt_summary.csv` reports the shared-book capital allocation; `oos_group_leaderboard.csv`
  and `FINAL_AUDIT_SIGNOFF.md` are generated alongside the evaluation outputs.
- Parameter sensitivity is not validated by default. Summary headers include `Validation Status: unvalidated_defaults`
  until thresholds and sizing parameters are sensitivity-tested.
- Trade sizing: 1 lot of NIFTY futures (`lot_size=75` in `BacktestConfig`). Lot size has changed
  over 2016-2026, so set it per period if you need exact rupee P&L.
- Costs are a flat ₹60 per round trip (approximation). Replace with the exact STT/exchange/GST
  schedule for futures when using the deprecated `cost_per_trade` compatibility option.
- Holding credit looks back 8 bars excluding the current bar, so the trigger bar earns trigger points only.
- Options-feed fields are forward-filled, never back-filled, to avoid look-ahead.

## Walk-forward optimization
`backtester.walk_forward.generate_rolling_folds` builds rolling fit/validation/test samples separated
by purge gaps and excludes dates from 2023 onward by default. `optimization.optuna_tuner` provides the
two-stage TPE tuner and patience stopper; `optimization.sffs_combiner` performs correlation-filtered
subset search. `optimization.walk_forward_search.run_purged_search` passes only the relevant slice to
each stage and uses `storage.store.SQLiteStore` to checkpoint subsets and fold metrics. SQLite runs
persist a `config_used.yaml` and can be reopened by `run_id`.
