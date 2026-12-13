import polars as pl
from indicators.scorer import score_side
from rules_config.loader import load_all


def test_cmf_tier_and_trigger():
    df = pl.DataFrame({"CMF": [0.0, 0.05, 0.15, 0.25, 0.25],
                       "session": ["2024-01-01"] * 5})
    meta = load_all()["CMF"]["bullish"]
    _, score, _, _ = score_side(meta, True, "t")
    out = df.with_columns(score)["t"].to_list()
    assert out[-1] >= 40  # tier 40 + trigger/slope may add
