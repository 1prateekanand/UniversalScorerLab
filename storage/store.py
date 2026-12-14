"""SQLite checkpoint store for resumable walk-forward searches."""
from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import yaml


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    config_yaml TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS evaluated_subsets (
                    run_id TEXT NOT NULL,
                    fold_id INTEGER NOT NULL,
                    subset_key TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, fold_id, subset_key)
                );
                CREATE TABLE IF NOT EXISTS evaluated_subset_gates (
                    run_id TEXT NOT NULL,
                    fold_id INTEGER NOT NULL,
                    subset_key TEXT NOT NULL,
                    gate_percentile REAL NOT NULL,
                    gate_value REAL NOT NULL,
                    metrics_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, fold_id, subset_key, gate_percentile, gate_value)
                );
                CREATE TABLE IF NOT EXISTS fold_metrics (
                    run_id TEXT NOT NULL,
                    fold_id INTEGER NOT NULL,
                    sample TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, fold_id, sample)
                );
                CREATE TABLE IF NOT EXISTS fold_selections (
                    run_id TEXT NOT NULL,
                    fold_id INTEGER NOT NULL,
                    selection_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, fold_id)
                );
            """)

    def _connect(self):
        return sqlite3.connect(self.path)

    def create_run(self, config: dict[str, Any], run_id: str | None = None) -> str:
        run_id = run_id or uuid.uuid4().hex
        config_yaml = yaml.safe_dump(config, sort_keys=True)
        with self._connect() as con:
            con.execute(
                "INSERT INTO runs (run_id, config_yaml) VALUES (?, ?)",
                (run_id, config_yaml),
            )
        self.save_config(run_id)
        return run_id

    def resume_run(self, run_id: str) -> dict[str, Any]:
        with self._connect() as con:
            row = con.execute("SELECT config_yaml FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run_id: {run_id}")
        return yaml.safe_load(row[0])

    def save_config(self, run_id: str, path: str | Path | None = None) -> Path:
        config = self.resume_run(run_id)
        path = Path(path) if path is not None else self.path.parent / "runs" / run_id / "config_used.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
        return path

    def get_subset(self, run_id: str, fold_id: int, subset: frozenset[str]) -> dict | None:
        key = json.dumps(sorted(subset), separators=(",", ":"))
        with self._connect() as con:
            row = con.execute(
                "SELECT metrics_json FROM evaluated_subsets WHERE run_id=? AND fold_id=? AND subset_key=?",
                (run_id, fold_id, key),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_subset(self, run_id: str, fold_id: int, subset: frozenset[str], metrics: dict) -> None:
        key = json.dumps(sorted(subset), separators=(",", ":"))
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO evaluated_subsets VALUES (?, ?, ?, ?)",
                (run_id, fold_id, key, json.dumps(metrics, sort_keys=True)),
            )

    def get_subset_gate(
        self, run_id: str, fold_id: int, subset: frozenset[str],
        gate_percentile: float, gate_value: float,
    ) -> dict | None:
        key = json.dumps(sorted(subset), separators=(",", ":"))
        with self._connect() as con:
            row = con.execute(
                """SELECT metrics_json FROM evaluated_subset_gates
                   WHERE run_id=? AND fold_id=? AND subset_key=?
                     AND gate_percentile=? AND gate_value=?""",
                (run_id, fold_id, key, gate_percentile, gate_value),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_subset_gate(
        self, run_id: str, fold_id: int, subset: frozenset[str],
        gate_percentile: float, gate_value: float, metrics: dict,
    ) -> None:
        key = json.dumps(sorted(subset), separators=(",", ":"))
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO evaluated_subset_gates VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, fold_id, key, gate_percentile, gate_value,
                 json.dumps(metrics, sort_keys=True)),
            )

    def log_fold_metrics(self, run_id: str, fold_id: int, sample: str, metrics: dict) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO fold_metrics VALUES (?, ?, ?, ?)",
                (run_id, fold_id, sample, json.dumps(metrics, sort_keys=True)),
            )

    def get_fold_metrics(self, run_id: str, fold_id: int, sample: str) -> dict | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT metrics_json FROM fold_metrics WHERE run_id=? AND fold_id=? AND sample=?",
                (run_id, fold_id, sample),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_selection(self, run_id: str, fold_id: int, selection: dict) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO fold_selections VALUES (?, ?, ?)",
                (run_id, fold_id, json.dumps(selection, sort_keys=True)),
            )

    def get_selection(self, run_id: str, fold_id: int) -> dict | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT selection_json FROM fold_selections WHERE run_id=? AND fold_id=?",
                (run_id, fold_id),
            ).fetchone()
        return json.loads(row[0]) if row else None
