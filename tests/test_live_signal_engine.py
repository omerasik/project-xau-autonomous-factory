"""Unit tests for dynamic PAPER_ONLY live signal & alert engine."""

from __future__ import annotations

import numpy as np

from xau_factory.backtest.models import SimParams
from xau_factory.data.timeframes import BarData
from xau_factory.genome.schema import StrategyGenome
from xau_factory.paper.live_signal_engine import build_sleeve_signal_from_arrays


def _dummy_bars(n: int = 10) -> BarData:
    ts = np.arange(n, dtype=np.int64) * 14_400_000_000_000 + 1_700_000_000_000_000_000
    close = np.linspace(2600.0, 2650.0, n)
    return BarData(
        timeframe="4H",
        tf_minutes=240,
        open_ts_ns=ts,
        close_ts_ns=ts + 14_400_000_000_000,
        open=close - 2.0,
        high=close + 5.0,
        low=close - 5.0,
        close=close,
        volume=np.full(n, 1000.0),
        m1_start_idx=np.arange(n, dtype=np.int64),
        m1_end_idx=np.arange(n, dtype=np.int64) + 1,
        gap_before=np.zeros(n, dtype=bool),
        day_id=(ts // 86_400_000_000_000).astype(np.int64),
        dow=np.zeros(n, dtype=np.int8),
        hour_utc=np.zeros(n, dtype=np.int8),
        minute_utc=np.zeros(n, dtype=np.int8),
        year=np.full(n, 2026, dtype=np.int16),
    )


def test_build_sleeve_signal_long_and_flat():
    g = StrategyGenome.from_dict({
        "entry_model": {"family": "ichimoku_trend", "threshold": 1.0},
        "math_features": {},
        "long_conditions": {"enabled": True},
        "short_conditions": {"enabled": True},
        "market_regime": {"enabled": False},
        "timeframe": {"entry_tf": "4H", "regime_tf": "4H", "risk_tf": "4H"},
        "session_filter": {"session": "ALL_NON_ROLLOVER"},
        "confirmation_filters": [],
        "stop_loss_model": {"model": "atr", "param": 1.2},
        "take_profit_model": {"enabled": True, "tp_r": 4.0},
        "exit_model": {"be_enabled": True, "be_trigger_r": 1.0, "trail_enabled": True, "trail_mult": 3.0},
        "position_management": {"order_type": 0, "cooldown_bars": 0},
        "risk_management": {"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": 30.0, "min_sl_dist": 0.10, "symbol": "XAUUSD"},
        "adaptation_model": {"enabled": False},
    }).finalize()
    bars = _dummy_bars(10)
    sig = np.zeros(10, dtype=np.int8)
    sig[-1] = 1
    sl_d = np.full(10, 10.0, dtype=np.float64)
    params = SimParams(tp_r=4.0, be_trigger_r=1.0, trail_mult=3.0)

    out = build_sleeve_signal_from_arrays(g, bars, sig, sl_d, params, dynamic_weight=0.10, eff_scale=2.0, capital_usd=100_000.0)
    assert out.action == "LONG"
    assert out.stop_loss_price == 2640.0
    assert out.take_profit_price == 2690.0
    assert out.dynamic_risk_usd == 200.0
    assert out.position_units == 20.0
    assert "PAPER_ONLY" in out.alert_message

    sig_flat = np.zeros(10, dtype=np.int8)
    sig_flat[4] = -1
    out_f = build_sleeve_signal_from_arrays(g, bars, sig_flat, sl_d, params, dynamic_weight=0.10, eff_scale=2.0)
    assert out_f.action == "FLAT"
    assert out_f.stop_loss_price is None
    assert out_f.last_signal_action == "SHORT"
