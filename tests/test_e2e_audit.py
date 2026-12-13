from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import yaml

from backtester.engine import BacktestConfig, run_backtest
from backtester.episodes import extract_episodes
from rules_config.loader import load_all


def test_yaml_group_purity_zero_cross_group_metric_references():
    folder = Path(__file__).resolve().parents[1] / "rules_config"
    group_files = [
        "trend.yaml", "momentum.yaml", "volatility.yaml",
        "volume_order_flow.yaml", "market_structure.yaml",
    ]
    owner = {}
    for filename in group_files:
        doc = yaml.safe_load((folder / filename).read_text(encoding="utf-8"))
        group = doc["group"]
        for indicator, sides in doc["indicators"].items():
            for side in ("bullish", "bearish"):
                block = sides[side]
                refs = [r.get("metric") for r in block.get("rules", []) if r.get("metric")]
                refs += [v.get("metric") for v in block.get("vetoes", []) if v.get("metric")]
                if block.get("exit"):
                    refs.append(block["exit"].get("metric"))
                for metric in refs:
                    if isinstance(metric, str):
                        owner.setdefault(metric, set()).add(group)

    exits = yaml.safe_load((folder / "exit_rules.yaml").read_text(encoding="utf-8"))["groups"]
    for group, sides in exits.items():
        for side in ("bullish", "bearish"):
            block = sides[side]
            for section in ("exit", "partial", "tighten"):
                for flag in block.get(section, {}).get("flags", []):
                    metric = flag["metric"]
                    owners = owner.get(metric, set())
                    if owners:
                        assert group in owners, (
                            f"Cross-group exit metric {metric}: exit group {group}, "
                            f"indicator owners {sorted(owners)}"
                        )


def test_stopout_cooldown_blocks_same_and_next_two_closed_signal_bars():
    start = datetime(2024, 1, 1, 9, 15)
    bars = [(100, 100, 100, 100)] * 3
    bars += [(100, 100.5, 99.5, 100), (99.5, 99.8, 98.5, 99)]
    bars += [(100, 100, 100, 100)] * 6
    sig = [False, True] + [False, False, True, True, True] + [False] * 4
    df = pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(len(bars))],
        "open": [float(b[0]) for b in bars], "high": [float(b[1]) for b in bars],
        "low": [float(b[2]) for b in bars], "close": [float(b[3]) for b in bars],
        "atr14": [1.0] * len(bars),
    }).with_columns(pl.Series("sig", sig))
    res = run_backtest(df, "sig", "bullish",
                       BacktestConfig(lot_size=1, slippage_pts=0.0, cost_per_trade=0.0,
                                      cooldown_bars=2))
    entry_times = [t.entry_ts for t in res.trades]
    assert len(entry_times) >= 1
    stop_time = next(t.legs[-1]["ts"] for t in res.trades if t.exit_reason == "initial_stop")
    blocked = {stop_time + timedelta(minutes=15 * i) for i in (0, 1, 2)}
    assert not (set(entry_times) & blocked)


def test_split_lot_pnl_commission_and_slippage_exact():
    start = datetime(2024, 1, 1, 9, 15)
    bars = [
        (100, 100, 100, 100),
        (100, 100, 100, 100),
        (100, 100.5, 100.2, 100),
        (102, 102.5, 101.5, 102),
        (100.5, 100.5, 99.5, 100),
    ]
    df = pl.DataFrame({
        "ts": [start + timedelta(minutes=15 * i) for i in range(len(bars))],
        "open": [float(b[0]) for b in bars], "high": [float(b[1]) for b in bars],
        "low": [float(b[2]) for b in bars], "close": [float(b[3]) for b in bars],
        "atr14": [1.0] * len(bars),
    }).with_columns(
        pl.Series("sig", [False, True, False, False, False]),
        pl.Series("x_partial", [False, False, True, False, False]),
    )
    cfg = BacktestConfig(sizing="fixed_lot", lot_size=150, lots=1,
                         partial_pct=0.5, slippage_pts=0.5, cost_per_trade=60.0)
    res = run_backtest(df, "sig", "bullish", cfg)
    trade = res.trades[0]
    partial = next(l for l in trade.legs if l["reason"] == "climax_partial")
    runner = trade.legs[-1]

    assert partial["frac"] == pytest.approx(0.5)
    assert partial["price"] == pytest.approx(101.5)
    assert partial["pts"] == pytest.approx(1.0)
    assert partial["pnl"] == pytest.approx(45.0)
    assert runner["frac"] == pytest.approx(0.5)
    assert runner["price"] == pytest.approx(100.0)
    assert runner["pnl"] == pytest.approx(-67.5)
    assert trade.realized_pts == pytest.approx(0.25)
    assert trade.pnl == pytest.approx(-22.5)

    commissions = sum(cfg.cost_per_trade * l["frac"] for l in trade.legs)
    assert commissions == pytest.approx(60.0)


@pytest.mark.parametrize("threshold", [70, 80, 90])
def test_episode_never_crosses_1515_or_overnight(threshold):
    start = datetime(2024, 1, 1, 9, 15)
    ts = [start + timedelta(minutes=15 * i) for i in range(25)]
    ts += [datetime(2024, 1, 2, 9, 15) + timedelta(minutes=15 * i) for i in range(4)]
    df = pl.DataFrame({
        "ts": ts,
        "close": [100.0] * len(ts),
        "score": ([threshold + 1.0] * 25) + [threshold - 1.0] * 4,
    })
    episodes = extract_episodes(df, "score", "Test", "bullish", threshold, bar_minutes=15)
    assert episodes
    assert all(e["End Time"] == "15:15" for e in episodes)
    assert all(e["Date"] == "2024-01-01" for e in episodes)


def test_all_rules_load_for_split_and_full_runs():
    rules = load_all()
    assert len(rules) == 51
