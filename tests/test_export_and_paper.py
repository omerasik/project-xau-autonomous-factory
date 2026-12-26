"""Tests for TradingView Pine Script v5 non-repainting exporter and hard-locked PAPER_ONLY trader."""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.paper.paper_trader import PaperTradingEngine
from xau_factory.search.screening_audit import random_genome


def test_pinescript_export_is_non_repainting_v5():
    rng = random.Random(12)
    g = random_genome(rng, "15m", ["1H", "4H", "1D"])
    pine = export_to_pinescript_v5(g, status_label="REJECTED_RESEARCH_ONLY")
    assert pine.startswith("//@version=5")
    assert "lookahead=barmerge.lookahead_off" in pine
    assert "[1]" in pine
    assert "strategy.entry" in pine
    assert "strategy.exit" in pine
    assert "REJECTED_RESEARCH_ONLY" in pine


def test_paper_trader_blocks_live_and_replays_to_sqlite(tmp_path: Path):
    rng = random.Random(33)
    g = random_genome(rng, "1H", ["4H", "1D"])
    g.entry_model = {"family": "ema_cross", "threshold": 1.0}
    g.session_filter = {"session": "ALL_NON_ROLLOVER"}
    g.market_regime = {"enabled": False}
    g.confirmation_filters = []
    g.stop_loss_model = {"model": "atr", "param": 1.5, "lookback": 14}
    g.take_profit_model = {"enabled": True, "tp_r": 2.0}
    g.finalize()

    db = tmp_path / "paper.sqlite"
    with pytest.raises(RuntimeError, match="LIVE_TRADING_BLOCKED"):
        PaperTradingEngine(g, db, live=True)

    # Generate 600 synthetic 1H bars and run replay
    n = 600
    np_rng = np.random.default_rng(7)
    t0 = 1_609_459_200_000_000_000
    ts = t0 + np.arange(n, dtype=np.int64) * 3600_000_000_000
    c = 1800.0 + np.cumsum(np_rng.normal(0, 3.0, n))
    o = np.roll(c, 1); o[0] = 1800.0
    h = np.maximum(o, c) + 2.0
    l = np.minimum(o, c) - 2.0
    bars = resample_from_m1(ts, o, h, l, c, np.ones(n), "1H")

    pt = PaperTradingEngine(g, db, live=False)
    assert pt.MODE == "PAPER_ONLY"
    res = pt.run_replay(bars)
    assert res["mode"] == "PAPER_ONLY"
    assert res["n_trades"] >= 1
    with sqlite3.connect(str(db)) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0]
        hb = conn.execute("SELECT COUNT(*) FROM paper_heartbeats").fetchone()[0]
    assert cnt == res["n_trades"]
    assert hb == 1
