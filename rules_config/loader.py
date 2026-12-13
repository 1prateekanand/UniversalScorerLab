"""Loads and validates every group YAML in this folder."""
from __future__ import annotations
from pathlib import Path
import yaml

HERE = Path(__file__).parent

VALID_METRICS = {
    "ADR","ADX","ADX_ACCEL","ATR14","ATR_PCT",    "BANDWIDTH","BASIS_PCT","CLOSE_RAW","BW_MINUS_SMA10",
    "BW_PERCENTILE_20","CHAND_LONG","CHAND_LONG_DIST_PCT","CHAND_SHORT","CHAND_SHORT_DIST_PCT",
    "CHOP","CLOSE","CLOSE_CHG_PCT","CLOSE_RAW","CLOSE_MINUS_CAM_H3","CLOSE_MINUS_CAM_H3_PCT",
    "CLOSE_MINUS_CAM_H4","CLOSE_MINUS_CAM_L3","CLOSE_MINUS_CAM_L3_PCT","CLOSE_MINUS_CAM_L4",
    "CLOSE_MINUS_CHAND_LONG","CLOSE_MINUS_CHAND_SHORT","CLOSE_MINUS_CPR_BC","CLOSE_MINUS_CPR_BC_PCT",
    "CLOSE_MINUS_CPR_TC","CLOSE_MINUS_CPR_TC_PCT","CLOSE_MINUS_DON_HIGH","CLOSE_MINUS_DON_LOW",
    "CLOSE_MINUS_EMA20","CLOSE_MINUS_EMA50","CLOSE_MINUS_FIB_618","CLOSE_MINUS_GAP_MID",
    "CLOSE_MINUS_IBH","CLOSE_MINUS_IBL","CLOSE_MINUS_LAST_SWING_HIGH","CLOSE_MINUS_LAST_SWING_LOW",
    "CLOSE_MINUS_MAX_PAIN","CLOSE_MINUS_ORH","CLOSE_MINUS_ORL","CLOSE_MINUS_PDH","CLOSE_MINUS_PDH_PCT",
    "CLOSE_MINUS_PDL","CLOSE_MINUS_PDL_PCT","CLOSE_MINUS_POC","CLOSE_MINUS_POC_PCT","CLOSE_MINUS_PWH",
    "CLOSE_MINUS_PWH_PCT","CLOSE_MINUS_PWL","CLOSE_MINUS_PWL_PCT","CLOSE_MINUS_VAH","CLOSE_MINUS_VAL",
    "CMF","CUM_DELTA_SLOPE","CUM_DELTA_Z","DI_DIFF","DON_POSITION","ELDER_STATE","EMA20",
    "EMA20_DIST_PCT","EMA50","EMA50_DIST_PCT","EMA9_21_SPREAD_PCT","FIB_RETRACE_PCT","GAP_PCT",
    "HA_BODY_PCT","HA_LOWER_WICK_PCT","HA_UPPER_WICK_PCT","HL_HOLD_FLAG","IB_EXT_PCT","KER",
    "LH_HOLD_FLAG","LINREG_R2","LINREG_SLOPE_PCT","LINREG_SLOPE_SIGN","LONG_BUILDUP_SCORE",
    "MACD_HIST","MAX_PAIN_DIST_PCT","MFI","MINUS_DI","MTF_TREND_SCORE","OBV","OBV_MINUS_SMA20",
    "OI_CHG_PCT","OR_POSITION","PCR","PLUS_DI","ROC","RSI","RVOL","SHORT_BUILDUP_SCORE",
    "SQUEEZE_RELEASE_SCORE","STOCH_RSI_K","STRADDLE_CHG_5","STRADDLE_PCT_CHG_5","ST_DIR",
    "ST_DIR_15M","ST_DIR_1H","ST_DIR_MTF_SCORE","ST_DIST_PCT","TTM_MOM","VA_EXT_PCT","VIX",
    "VIX_PCT_CHG_5","VOL_OSC","VWAP","VWAP_SD_Z","avwap_dist_pct","close","close_vs_avwap",
    "close_vs_vwap","vwap_dist_pct","CPR_PIVOT","CPR_TC","CPR_BC","PWH","PWL","PDH","PDL","PDC",
}


def load_exit_rules(folder: Path = HERE) -> dict:
    """Group-level Tier 1 exit specs from exit_rules.yaml."""
    return yaml.safe_load((folder / "exit_rules.yaml").read_text(encoding="utf-8"))


def load_all(folder: Path = HERE) -> dict[str, dict]:
    """Returns {indicator_name: {'group': ..., 'bullish': block, 'bearish': block}}.

    Each side block gets `exit_rules` = its own group's Tier 1 spec (pure, no cross-group inputs).
    """
    exits = load_exit_rules(folder)["groups"]
    out: dict[str, dict] = {}
    for f in sorted(folder.glob("*.yaml")):
        doc = yaml.safe_load(f.read_text(encoding="utf-8"))
        max_points = int(doc.get("max_points", 100))
        for name, blocks in doc.get("indicators", {}).items():
            if name in out:
                raise ValueError(f"indicator '{name}' defined in two groups")
            entry = {"group": doc["group"], **blocks}
            for side in ("bullish", "bearish"):
                block = blocks.get(side)
                if not isinstance(block, dict):
                    raise ValueError(f"indicator '{name}' side '{side}' is missing")
                rules = block.get("rules")
                if not isinstance(rules, list):
                    raise ValueError(f"indicator '{name}' side '{side}' missing rules")
                if sum(int(r.get("pts", 0)) for r in rules) != max_points:
                    raise ValueError(f"indicator '{name}' side '{side}' rule points must sum to {max_points}")
                for r in rules:
                    if "tier" not in r and "type" not in r:
                        raise ValueError(f"indicator '{name}' side '{side}' missing tier or type field")
                    kind = r.get("type")
                    if kind == "tier" and "tiers" not in r:
                        raise ValueError(f"indicator '{name}' side '{side}' rule '{r.get('id')}' missing tier field")
                    if kind == "fresh_cross" and "within" not in r:
                        raise ValueError(f"indicator '{name}' side '{side}' rule '{r.get('id')}' missing fresh_cross window")
                    metric = r.get("metric")
                    if metric not in VALID_METRICS:
                        raise ValueError(f"indicator '{name}' side '{side}' metric '{metric}' is not a valid primitive/signal")
                    if doc["group"] == "Volatility" and metric in {"KER", "MACD_HIST", "ADX", "ADX_ACCEL",
                                                                   "EMA20", "EMA50", "LINREG_R2", "LINREG_SLOPE_SIGN"}:
                        raise ValueError(f"indicator '{name}' trend-only metric '{metric}' is invalid in Group C")
                for veto in block.get("vetoes", []):
                    if veto.get("metric") not in VALID_METRICS:
                        raise ValueError(f"indicator '{name}' side '{side}' metric '{veto.get('metric')}' is not valid")
                exit_metric = block.get("exit", {}).get("metric")
                if exit_metric not in VALID_METRICS:
                    raise ValueError(f"indicator '{name}' side '{side}' exit metric '{exit_metric}' is not valid")
                entry[side] = {**block, "exit_rules": exits[doc["group"]][side]}
            out[name] = entry
    return out
