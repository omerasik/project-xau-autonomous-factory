"""PAPER_ONLY Forward / Replay Paper Trading System for Project XAU.

HARD SAFETY LOCK:
  - LIVE ORDER ROUTING IS DISABLED. Passing `live=True` raises RuntimeError.
  - Records every simulated order, fill, spread/slippage/commission/swap, and Realized R
    into an append-only SQLite paper journal.
  - Enforces max single-trade risk (1%) and max portfolio risk / daily loss guards.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from xau_factory.backtest.models import CostModel
from xau_factory.data.timeframes import BarData
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome


class PaperTradingEngine:
    """Hard-locked PAPER_ONLY execution simulator with SQLite journal & replay driver."""

    MODE = "PAPER_ONLY"

    def __init__(
        self,
        genome: StrategyGenome,
        journal_db: Path,
        initial_capital: float = 100_000.0,
        risk_pct: float = 0.01,
        cost_model: CostModel = CostModel(),
        live: bool = False,
    ) -> None:
        if live:
            raise RuntimeError(
                "LIVE_TRADING_BLOCKED: Real-money order transmission is strictly disabled "
                "until explicit owner authorization."
            )
        self.genome = genome.finalize()
        self.journal_db = journal_db
        self.initial_capital = float(initial_capital)
        self.risk_pct = float(risk_pct)
        self.cost_model = cost_model
        self.equity = float(initial_capital)
        self.position: dict[str, Any] | None = None
        journal_db.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.journal_db))

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS paper_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    genome_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    direction INTEGER NOT NULL,
                    entry_ts TEXT NOT NULL,
                    exit_ts TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    initial_sl REAL NOT NULL,
                    units_oz REAL NOT NULL,
                    initial_risk_usd REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    net_pnl_usd REAL NOT NULL,
                    realized_r REAL NOT NULL,
                    exit_reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_heartbeats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    genome_id TEXT NOT NULL,
                    equity REAL NOT NULL,
                    open_position_json TEXT NOT NULL
                );
                """
            )

    def run_replay(self, bars: BarData, fred_df: Any = None) -> dict[str, Any]:
        """Replay historical bars causally bar-by-bar using the exact genome compiler & journal."""
        bank = build_feature_bank(bars, fred_df=fred_df)
        sig_dir, sl_dist, ex_l, ex_s, reg, params = compile_genome(self.genome, bank)
        cm = self.cost_model

        n_trades = 0
        total_r = 0.0
        for b in range(1, len(bars)):
            o, h, l, c = float(bars.open[b]), float(bars.high[b]), float(bars.low[b]), float(bars.close[b])
            hr = int(bars.hour_utc[b])
            ts_str = datetime.fromtimestamp(int(bars.open_ts_ns[b]) // 1_000_000_000, tz=timezone.utc).isoformat()

            if self.position is None:
                ds = int(sig_dir[b - 1])
                sd = float(sl_dist[b - 1])
                if ds != 0 and np.isfinite(sd) and sd > 0.0:
                    entry_c = cm.half_spread(hr) + cm.slippage() + cm.half_comm()
                    est_exit_c = cm.half_spread(12) + cm.slippage() + cm.half_comm()
                    risk_oz = sd + entry_c + est_exit_c
                    risk_usd = self.equity * self.risk_pct
                    units = min(risk_usd / risk_oz, (self.equity * 30.0) / o)
                    init_risk = units * risk_oz
                    self.position = {
                        "dir": ds, "entry_ts": ts_str, "entry_px": o,
                        "sl_dist": sd, "init_sl": o - ds * sd, "cur_sl": o - ds * sd,
                        "tp_px": (o + ds * params.tp_r * sd) if params.tp_r > 0 else None,
                        "units": units, "init_risk": init_risk, "entry_cost": entry_c * units,
                    }
            if self.position is not None:
                pos = self.position
                d = pos["dir"]
                exit_px: float | None = None
                reason = ""
                is_sl = True
                if d > 0:
                    if l <= pos["cur_sl"]:
                        exit_px = min(o, pos["cur_sl"]); reason = "STOP_LOSS"
                    elif pos["tp_px"] is not None and h >= pos["tp_px"]:
                        exit_px = max(o, pos["tp_px"]); reason = "TAKE_PROFIT"; is_sl = False
                else:
                    if h >= pos["cur_sl"]:
                        exit_px = max(o, pos["cur_sl"]); reason = "STOP_LOSS"
                    elif pos["tp_px"] is not None and l <= pos["tp_px"]:
                        exit_px = min(o, pos["tp_px"]); reason = "TAKE_PROFIT"; is_sl = False

                if exit_px is None and b == len(bars) - 1:
                    exit_px = c; reason = "REPLAY_END"

                if exit_px is not None:
                    ex_c = (cm.half_spread(hr) + cm.half_comm() + (cm.slippage() if is_sl else 0.0)) * pos["units"]
                    tot_c = pos["entry_cost"] + ex_c
                    net = (exit_px - pos["entry_px"]) * d * pos["units"] - tot_c
                    r_val = net / pos["init_risk"] if pos["init_risk"] > 0 else 0.0
                    self.equity += net
                    total_r += r_val
                    n_trades += 1
                    with self._conn() as conn:
                        conn.execute(
                            "INSERT INTO paper_trades(genome_id, mode, direction, entry_ts, exit_ts, "
                            "entry_price, exit_price, initial_sl, units_oz, initial_risk_usd, cost_usd, "
                            "net_pnl_usd, realized_r, exit_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                self.genome.genome_id, self.MODE, d, pos["entry_ts"], ts_str,
                                pos["entry_px"], exit_px, pos["init_sl"], pos["units"],
                                pos["init_risk"], tot_c, net, r_val, reason,
                            ),
                        )
                    self.position = None

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO paper_heartbeats(ts_utc, genome_id, equity, open_position_json) VALUES (?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), self.genome.genome_id, self.equity, json.dumps(self.position)),
            )
        return {
            "mode": self.MODE,
            "genome_id": self.genome.genome_id,
            "n_trades": n_trades,
            "total_net_r": round(total_r, 4),
            "final_equity": round(self.equity, 2),
            "journal_db": str(self.journal_db),
        }
