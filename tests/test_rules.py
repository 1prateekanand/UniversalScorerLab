from rules_config.loader import load_all

EXPECTED_COUNTS = {"Trend": 12, "Momentum": 5, "Volatility": 7,
                   "Volume & Order Flow": 13, "Market Structure & Price Action": 14}


def test_total_51_and_group_counts():
    rules = load_all()
    # "+DI / -DI" is one key: bullish uses +DI, bearish uses -DI (one spec row, two sides).
    assert len(rules) == 51
    from collections import Counter
    counts = Counter(m["group"] for m in rules.values())
    assert dict(counts) == EXPECTED_COUNTS


def test_rule_points_sum_and_count():
    for name, meta in load_all().items():
        for side in ("bullish", "bearish"):
            rules = meta[side]["rules"]
            assert 2 <= len(rules) <= 7, name
            assert sum(r["pts"] for r in rules) == 100, f"{name} {side}"


def test_each_side_has_exit():
    for name, meta in load_all().items():
        for side in ("bullish", "bearish"):
            assert meta[side].get("exit"), name


def test_volatility_has_direction_gate():
    for name, meta in load_all().items():
        if meta["group"] == "Volatility":
            for side in ("bullish", "bearish"):
                assert meta[side].get("gate"), f"{name} {side} missing gate"
