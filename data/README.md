# Data

`nifty_1min_2017_2026.zip` is the NIFTY 1-minute archive (spot index bars), unmodified.

- Coverage: 2017-04-03 to 2026-11-20. 891,853 bars across 20 CSV files.
- Read directly by `data_loader/nifty_1min.py`. Nothing is extracted to disk.
- The archive also contains root-level copies of the 2017-2025 files. They are byte-identical
  duplicates and are ignored.
- Per-year folder `1min/<year>/` (2017-2025) and `1min/2026/` (monthly files).
- Columns: `Epoch, Timestamp, Open, High, Low, Close` (2017-2025), plus `Volume` (2026 only).

Quality after loading:
- 0 duplicate timestamps after de-duplication.
- 121 bars outside 09:15-15:29 are dropped. These are special sessions such as Muhurat trading.
- Volume is null for 2017-2025 (809,673 rows), so volume-based indicators are NaN for those years.
- Weekend bars are real special sessions (Budget Sunday, Muhurat) and are kept.

Limitations:
- This is spot index data. There are no futures contracts, rollovers, open interest,
  options, India VIX, PCR, ADR, or ATM straddle. Options-based rules are unresolved.
- The 2026 `Volume` is not verified as futures or spot. The spec forbids spot index volume.
