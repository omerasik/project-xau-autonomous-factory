"""Checkpointed SQLite campaign runner & resume manager."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class CampaignCheckpoint:
    """Durable checkpoint/resume store for multi-phase XAU discovery campaigns."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS completed_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    phase TEXT NOT NULL,
                    completed_ts REAL NOT NULL,
                    eval_count INTEGER NOT NULL,
                    top_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS candidates (
                    genome_id TEXT PRIMARY KEY,
                    phase TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    family TEXT NOT NULL,
                    score REAL NOT NULL,
                    total_net_r REAL NOT NULL,
                    mean_annual_r REAL NOT NULL,
                    sharpe REAL NOT NULL,
                    max_dd_r REAL NOT NULL,
                    years_ge_30r INTEGER NOT NULL,
                    n_trades INTEGER NOT NULL,
                    genome_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );
                """
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def is_done(self, chunk_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM completed_chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            return row is not None

    def mark_done(self, chunk_id: str, phase: str, eval_count: int, top_rows: list[dict[str, Any]]) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO completed_chunks(chunk_id, phase, completed_ts, eval_count, top_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (chunk_id, phase, time.time(), int(eval_count), json.dumps(top_rows)),
            )
            for row in top_rows:
                conn.execute(
                    "INSERT OR REPLACE INTO candidates(genome_id, phase, timeframe, family, score, "
                    "total_net_r, mean_annual_r, sharpe, max_dd_r, years_ge_30r, n_trades, genome_json, metrics_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        row["genome_id"],
                        phase,
                        row["timeframe"],
                        row["family"],
                        float(row["score"]),
                        float(row["total_net_r"]),
                        float(row["mean_annual_r"]),
                        float(row["sharpe"]),
                        float(row["max_dd_r"]),
                        int(row["years_ge_30r"]),
                        int(row["n_trades"]),
                        json.dumps(row["genome"]),
                        json.dumps(row["metrics"]),
                    ),
                )

    def top_candidates(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT genome_id, phase, timeframe, family, score, total_net_r, mean_annual_r, "
                "sharpe, max_dd_r, years_ge_30r, n_trades, genome_json, metrics_json "
                "FROM candidates ORDER BY score DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "genome_id": r[0], "phase": r[1], "timeframe": r[2], "family": r[3],
                    "score": r[4], "total_net_r": r[5], "mean_annual_r": r[6],
                    "sharpe": r[7], "max_dd_r": r[8], "years_ge_30r": r[9], "n_trades": r[10],
                    "genome": json.loads(r[11]), "metrics": json.loads(r[12]),
                }
            )
        return out

    def total_evals(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT COALESCE(SUM(eval_count), 0) FROM completed_chunks").fetchone()
            return int(row[0]) if row else 0
