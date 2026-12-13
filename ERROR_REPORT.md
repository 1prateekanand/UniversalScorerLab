| Defect | Severity | Root Cause | Status | Commit Hash |
|---|---|---|---|---|
| D01 | High | Entry execution ignored fill-bar calendar date. | Fixed | 5255ad5 |
| D02 | High | Engine relied on 15:15 instead of calendar session boundaries. | Fixed | 6bd39d5 |
| D03 | High | Trading costs were flat instead of quantity-scaled. | Fixed | 84171a7 |
| D04 | High | Near-zero ATR could create oversized positions and balance could go negative unchecked. | Fixed | 4703915 |
| D05 | High | Tier 2 long and short runs had independent position state. | Fixed | 7ba51a8 |
| D06 | Medium | Empty coverage slices divided by zero or crashed sampling. | Fixed | 8fc623e |
| D07 | Low | Primitive and SuperTrend outputs became valid before warm-up/seed completion. | Fixed | 5484d4a |
| D08 | Low | Resampling had no minute-count completeness gate. | Fixed | 34566e7 |
| D09 | Medium | YAML loader accepted invalid sums, missing fields, and unresolved metrics. | Fixed | 3975761 |
| D10 | Medium | Group C contained KER, a trend metric. | Fixed | 59ebc4f |
| D11 | Medium | Group E contained options-derived and LINREG trend metrics. | Fixed | 10ff99a |
| D12 | Medium | Master/Tier 1 evaluation rows lacked a sample identifier. | Fixed | 5600569 |
| D13 | Medium | Holding Credit could carry breakout state across session dates. | Fixed | c3c577d |
| D14 | Medium | --every was not propagated into MFE/stagnation bar windows. | Fixed | f2e0ca9 |
| D15 | Low | Outputs used an ambiguous Sharpe label. | Fixed | 6a314f0 |
| D16 | Low | HF source timestamps had no explicit timezone/session alignment assertion. | Fixed | 6975988 |
| D17 | Low | IS/OOS boundaries forced open trades into end-of-data exits. | Fixed | 07c1149 |
| D18 | Low | Extracted-CSV fallback reference required verification. | Fixed | 449bf17 |
| D19 | Low | Parameters and defaults had no explicit validation status. | Fixed | ac953b9 |
