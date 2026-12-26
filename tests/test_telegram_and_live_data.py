"""Unit tests for live_data_fetcher and telegram_alerts."""

from __future__ import annotations

import pandas as pd

from xau_factory.paper.live_data_fetcher import merge_tail_bars
from xau_factory.paper.telegram_alerts import format_telegram_signal_message


def test_merge_tail_bars_appends_only_strictly_newer():
    base = pd.DataFrame({
        "ts_ns": [100, 200, 300],
        "open": [1.0, 2.0, 3.0],
        "high": [1.1, 2.1, 3.1],
        "low": [0.9, 1.9, 2.9],
        "close": [1.05, 2.05, 3.05],
        "volume": [10.0, 10.0, 10.0],
    })
    tail = pd.DataFrame({
        "ts_ns": [200, 300, 400, 500],
        "open": [2.0, 3.0, 4.0, 5.0],
        "high": [2.1, 3.1, 4.1, 5.1],
        "low": [1.9, 2.9, 3.9, 4.9],
        "close": [2.05, 3.05, 4.05, 5.05],
        "volume": [10.0, 10.0, 12.0, 15.0],
    })
    merged, n_new = merge_tail_bars(base, tail)
    assert n_new == 2
    assert list(merged["ts_ns"]) == [100, 200, 300, 400, 500]


def test_format_telegram_signal_message_active_and_flat():
    payload = {
        "generated_utc": "2026-12-26 22:00:00 UTC",
        "capital_usd": 100_000.0,
        "portfolio_state": {
            "macro_regime": "RATE_HIKE_DOLLAR_SURGE",
            "portfolio_scale": 3.82,
            "n_active_sleeves": 16,
        },
        "signals": [
            {
                "symbol": "NSXUSD",
                "timeframe": "12H",
                "family": "stat_arb_real_yield",
                "action": "LONG",
                "entry_ref_price": 27861.98,
                "stop_loss_price": 25952.71,
                "sl_distance": 1909.26,
                "take_profit_price": 35499.02,
                "tp_r": 4.0,
                "trail_atr_mult": 0.0,
                "dynamic_risk_usd": 279.92,
                "dynamic_weight_pct": 7.34,
                "position_units": 0.1466,
                "last_signal_action": "LONG",
                "last_signal_ts_utc": "2026-11-13 00:00 UTC",
                "last_signal_entry_ref": 27861.98,
            }
        ],
    }
    msg = format_telegram_signal_message(payload)
    assert "LONG NSXUSD" in msg
    assert "25952.71" in msg
    assert "35499.02" in msg
    assert "$279.92" in msg
    assert "PAPER_ONLY" in msg
