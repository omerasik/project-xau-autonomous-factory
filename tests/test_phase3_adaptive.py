"""Unit tests for Phase 3: 25 timeframes (1m..12m + swing), 2D plateau selector, and strict causality."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase3_router import (
    causal_online_expectancy_gate,
    simulate_causal_exp3_adaptive_portfolio,
    simulate_causal_regime_specialist_router,
)
from xau_factory.backtest.models import TradeRecord
from xau_factory.data.timeframes import ALL_TIMEFRAMES, resample_from_m1
from xau_factory.search.plateau_selector import select_best_plateau_config


def _make_trade(idx: int, ent_day: int, ext_day: int, r: float, regime: int = 1) -> TradeRecord:
    ns_d = 86_400_000_000_000
    yr = 2015 + (ext_day // 365)
    return TradeRecord(
        trade_id=idx,
        direction=1,
        entry_bar=ent_day,
        exit_bar=ext_day,
        entry_ts_ns=ent_day * ns_d,
        exit_ts_ns=ext_day * ns_d,
        entry_year=2015 + (ent_day // 365),
        exit_year=yr,
        entry_price=100.0,
        exit_price=100.0 + r,
        initial_sl=99.0,
        initial_sl_dist=1.0,
        units_oz=1.0,
        initial_risk_usd=1000.0,
        gross_pnl_usd=1000.0 * r,
        cost_usd=0.0,
        swap_usd=0.0,
        net_pnl_usd=1000.0 * r,
        realized_r=r,
        partial_taken=False,
        exit_reason="TAKE_PROFIT" if r > 0 else "STOP_LOSS",
        hold_bars=max(1, ext_day - ent_day),
        ambiguous_bar=False,
        entry_regime=regime,
    )


def test_25_timeframes_including_2m_to_12m():
    assert len(ALL_TIMEFRAMES) == 25
    n = 1200
    ts0 = 1_609_459_200_000_000_000
    ts = ts0 + np.arange(n, dtype=np.int64) * 60_000_000_000
    px = 2000.0 + np.cumsum(np.sin(np.arange(n) * 0.05))
    for tf in ("1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "10m", "11m", "12m"):
        assert tf in ALL_TIMEFRAMES
        bd = resample_from_m1(ts, px, px + 0.5, px - 0.5, px + 0.1, np.ones(n), tf)
        assert len(bd) >= n // ALL_TIMEFRAMES[tf] - 1
        assert bool(np.all(np.diff(bd.open_ts_ns) > 0))
        assert bool(np.all(bd.m1_end_idx > bd.m1_start_idx))
        assert int(bd.m1_end_idx[-1]) == n


def test_plateau_selector_rejects_needle_spike_picks_broad_plateau():
    n_sl, n_exit, n_yrs = 6, 6, 6
    sl_g = [0, 0, 0, 0, 0, 0]
    ex_g = [0, 0, 0, 0, 0, 0]
    net_r = np.full((n_sl, n_exit), -30.0, dtype=np.float64)
    # Huge isolated needle spike at (0, 0): surrounded by negatives -> MUST BE REJECTED
    net_r[0, 0] = 600.0
    # Moderate broad positive plateau at (3..5, 3..5) -> MUST BE SELECTED
    net_r[3:6, 3:6] = 120.0
    net_r[4, 4] = 140.0
    mdd = np.full((n_sl, n_exit), 10.0, dtype=np.float64)
    trades = np.full((n_sl, n_exit), 120, dtype=np.int64)
    ann_mat = np.repeat((net_r.reshape(-1, 1)) / n_yrs, n_yrs, axis=1)

    res = select_best_plateau_config(
        net_r.ravel(), mdd.ravel(), trades.ravel(), ann_mat,
        n_sl, n_exit, sl_g, ex_g, disc_years=float(n_yrs), min_trades=50,
    )
    assert res is not None
    assert (res["si"], res["ei"]) != (0, 0), "Isolated spike must be rejected!"
    assert 3 <= res["si"] <= 5 and 3 <= res["ei"] <= 5
    assert res["plateau_pos_frac"] == 1.0
    assert res["era_pos_count"] == 3


def test_causal_exp3_and_online_gate_prefix_invariance():
    rng = np.random.default_rng(123)
    n = 400
    t_cut = 220
    idx = np.arange(n, dtype=np.int64)
    df1 = pd.DataFrame({"A": rng.normal(0.001, 0.01, n), "B": rng.normal(-0.0005, 0.012, n)}, index=idx)
    df2 = df1.copy()
    # Violently perturb future returns t >= t_cut
    df2.iloc[t_cut:, 0] = -0.25
    df2.iloc[t_cut:, 1] = 0.25
    starts = {"A": 0, "B": 50}
    w0 = {"A": 0.5, "B": 0.5}

    r1 = simulate_causal_exp3_adaptive_portfolio(df1, ["A", "B"], starts, w0, pause_next_day_thresh=-0.03)
    r2 = simulate_causal_exp3_adaptive_portfolio(df2, ["A", "B"], starts, w0, pause_next_day_thresh=-0.03)
    assert np.allclose(r1["daily_returns"][:t_cut], r2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(r1["weight_history"].iloc[:t_cut].to_numpy(), r2["weight_history"].iloc[:t_cut].to_numpy(), atol=1e-12)

    # Trade-level online expectancy gate prefix invariance
    tr1 = [_make_trade(i, i * 3, i * 3 + 2, -1.0 if i < 30 else 2.0) for i in range(60)]
    tr2 = [_make_trade(i, i * 3, i * 3 + 2, -1.0 if i < 30 else (-10.0 if i >= 45 else 2.0)) for i in range(60)]
    g1, _ = causal_online_expectancy_gate(tr1, lookback_trades=10, pause_thresh=-0.2, resume_thresh=0.1)
    g2, _ = causal_online_expectancy_gate(tr2, lookback_trades=10, pause_thresh=-0.2, resume_thresh=0.1)
    ids1 = [t.trade_id for t in g1 if t.trade_id < 45]
    ids2 = [t.trade_id for t in g2 if t.trade_id < 45]
    assert ids1 == ids2

    # Multi-asset regime specialist router prefix invariance
    d_cut = 135
    m1 = simulate_causal_regime_specialist_router({"S1": tr1}, idx)
    m2 = simulate_causal_regime_specialist_router({"S1": tr2}, idx)
    assert np.allclose(m1["daily_returns"][:d_cut], m2["daily_returns"][:d_cut], atol=1e-12)
