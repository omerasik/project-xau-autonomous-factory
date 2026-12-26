"""Immutable chronological splits, Nested WFA folds, and SQLite research audit ledger.

Split discipline:
  - DISCOVERY / Nested WFA Pool: dataset start .. 2021-12-31 23:59:59 UTC
  - VALIDATION / Selection:      2022-01-01 .. 2023-12-31 23:59:59 UTC
  - SEALED FINAL HOLDOUT:        2024-01-01 .. latest (opened ONCE at final stage!)
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

DISCOVERY_END_UTC: Final = "2021-12-31 23:59:59"
VAL_START_UTC: Final = "2022-01-01 00:00:00"
VAL_END_UTC: Final = "2023-12-31 23:59:59"
HOLDOUT_START_UTC: Final = "2024-01-01 00:00:00"


def utc_ns(dt_str: str) -> int:
    return int(pd.Timestamp(dt_str, tz="UTC").value)


DISCOVERY_END_NS: Final = utc_ns(DISCOVERY_END_UTC)
VAL_START_NS: Final = utc_ns(VAL_START_UTC)
VAL_END_NS: Final = utc_ns(VAL_END_UTC)
HOLDOUT_START_NS: Final = utc_ns(HOLDOUT_START_UTC)


def discovery_mask(open_ts_ns: np.ndarray) -> np.ndarray:
    return open_ts_ns <= DISCOVERY_END_NS


def validation_mask(open_ts_ns: np.ndarray) -> np.ndarray:
    return (open_ts_ns >= VAL_START_NS) & (open_ts_ns <= VAL_END_NS)


def holdout_mask(open_ts_ns: np.ndarray) -> np.ndarray:
    return open_ts_ns >= HOLDOUT_START_NS


@dataclass(frozen=True, slots=True)
class WFAFold:
    fold_id: int
    train_start_year: int
    train_end_year: int
    test_year: int


def make_expanding_wfa_folds(
    first_year: int,
    last_discovery_year: int = 2021,
    min_train_years: int = 4,
) -> list[WFAFold]:
    """Generate expanding-window outer WFA folds strictly inside Discovery."""
    folds: list[WFAFold] = []
    fid = 0
    for test_yr in range(first_year + min_train_years, last_discovery_year + 1):
        folds.append(
            WFAFold(
                fold_id=fid,
                train_start_year=first_year,
                train_end_year=test_yr - 1,
                test_year=test_yr,
            )
        )
        fid += 1
    return folds


class ResearchLedger:
    """Append-only SQLite audit log recording cumulative trials and window openings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS window_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    window_name TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    notes_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trial_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    campaign_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    combinatorial_space TEXT NOT NULL,
                    unique_genomes INTEGER NOT NULL,
                    exact_backtests INTEGER NOT NULL,
                    runtime_sec REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS screening_audits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    sample_size INTEGER NOT NULL,
                    miss_rate REAL NOT NULL,
                    recall REAL NOT NULL,
                    report_json TEXT NOT NULL
                );
                """
            )

    def record_window_open(
        self, window_name: str, phase: str, dataset_sha256: str, notes: dict | None = None
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO window_events(ts_utc, window_name, phase, dataset_sha256, notes_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (now, window_name, phase, dataset_sha256, json.dumps(notes or {})),
            )

    def count_window_opens(self, window_name: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM window_events WHERE window_name = ?",
                (window_name,),
            ).fetchone()
            return int(row[0]) if row else 0

    def record_trial_batch(
        self,
        campaign_id: str,
        phase: str,
        timeframe: str,
        combinatorial_space: int | str,
        unique_genomes: int,
        exact_backtests: int,
        runtime_sec: float,
        metadata: dict | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO trial_batches(ts_utc, campaign_id, phase, timeframe, combinatorial_space, "
                "unique_genomes, exact_backtests, runtime_sec, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    now,
                    campaign_id,
                    phase,
                    timeframe,
                    str(combinatorial_space),
                    int(unique_genomes),
                    int(exact_backtests),
                    float(runtime_sec),
                    json.dumps(metadata or {}),
                ),
            )

    def cumulative_counts(self, campaign_id: str | None = None) -> dict[str, int]:
        with self._connect() as conn:
            if campaign_id is None:
                row = conn.execute(
                    "SELECT COALESCE(SUM(unique_genomes), 0), COALESCE(SUM(exact_backtests), 0) "
                    "FROM trial_batches"
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COALESCE(SUM(unique_genomes), 0), COALESCE(SUM(exact_backtests), 0) "
                    "FROM trial_batches WHERE campaign_id = ?",
                    (campaign_id,),
                ).fetchone()
            return {
                "unique_genomes": int(row[0]),
                "exact_backtests": int(row[1]),
            }

    def record_screening_audit(self, sample_size: int, miss_rate: float, report: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO screening_audits(ts_utc, sample_size, miss_rate, recall, report_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (now, int(sample_size), float(miss_rate), float(1.0 - miss_rate), json.dumps(report)),
            )
