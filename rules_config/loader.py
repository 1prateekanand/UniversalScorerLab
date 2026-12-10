"""Loads and validates every group YAML in this folder."""
from __future__ import annotations
from pathlib import Path
import yaml

HERE = Path(__file__).parent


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
        for name, blocks in doc.get("indicators", {}).items():
            if name in out:
                raise ValueError(f"indicator '{name}' defined in two groups")
            entry = {"group": doc["group"], **blocks}
            for side in ("bullish", "bearish"):
                entry[side] = {**blocks[side], "exit_rules": exits[doc["group"]][side]}
            out[name] = entry
    return out
