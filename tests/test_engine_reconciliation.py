"""Trade-by-trade reconciliation test across Exact Decimal, C AVX-512+OpenMP, Rust, and Numba engines."""

from __future__ import annotations

import numpy as np
import pytest

from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import (
    ORDER_LIMIT,
    ORDER_MARKET,
    ORDER_STOP,
    CostModel,
    SimParams,
)
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_params_array,
    run_c_batch_multi_sl,
    run_c_single,
)
from xau_factory.backtest.numba_engine import run_numba_batch_multi_sl
from xau_factory.backtest.rust_engine import run_rust_batch_multi_sl
from xau_factory.data.timeframes import resample_from_m1


def _make_synthetic_bars(seed: int = 42, n_m1: int = 6000):
    rng = np.random.default_rng(seed)
    t0 = 1_609_459_200_000_000_000  # 2021-01-01 00:00:00 UTC
    ts = t0 + np.arange(n_m1, dtype=np.int64) * 60_000_000_000
    steps = rng.normal(0.0, 0.45, size=n_m1)
    # Inject occasional realistic gaps
    steps[500] += 6.0
    steps[1800] -= 8.0
    steps[3500] += 12.0
    px = 1800.0 + np.cumsum(steps)
    o = np.empty(n_m1)
    o[0] = 1800.0
    o[1:] = px[:-1]
    c = px
    spread = np.abs(rng.normal(0.25, 0.3, size=n_m1))
    h = np.maximum(o, c) + spread
    l = np.minimum(o, c) - np.abs(rng.normal(0.25, 0.3, size=n_m1))
    v = rng.integers(1, 50, size=n_m1).astype(np.float64)
    bars = resample_from_m1(ts, o, h, l, c, v, "15m")
    return bars, h, l


def test_reconcile_100_random_strategies():
    bars, m1_h, m1_l = _make_synthetic_bars(seed=123, n_m1=9000)
    n = len(bars)
    rng = np.random.default_rng(777)
    atr = np.maximum(bars.high - bars.low, 0.5)

    for trial in range(100):
        # Random entry signals (~15% active bars)
        u = rng.random(n)
        sig_dir = np.where(u < 0.08, 1, np.where(u > 0.92, -1, 0)).astype(np.int8)
        sl_dist = rng.uniform(1.0, 8.0, size=n)
        exit_l = (rng.random(n) < 0.05).astype(np.int8)
        exit_s = (rng.random(n) < 0.05).astype(np.int8)
        regime = rng.integers(0, 4, size=n, dtype=np.int8)

        order_type = int(rng.choice([ORDER_MARKET, ORDER_LIMIT, ORDER_STOP]))
        use_ptp = bool(rng.random() < 0.4)
        tp_r = float(rng.choice([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0]))
        params = SimParams(
            initial_capital=100_000.0,
            risk_pct=0.01,
            leverage=30.0,
            order_type=order_type,
            order_offset_atr=float(rng.uniform(0.1, 0.6)) if order_type != ORDER_MARKET else 0.0,
            tp_r=tp_r,
            partial_tp_r=float(rng.uniform(0.8, 1.5)) if use_ptp else 0.0,
            partial_tp_frac=float(rng.choice([0.3, 0.5])) if use_ptp else 0.0,
            be_trigger_r=float(rng.choice([0.0, 1.0, 1.5])),
            be_offset_r=0.05,
            be_on_partial=int(rng.integers(0, 2)),
            trail_mult=float(rng.choice([0.0, 1.5, 2.5])),
            trail_start_r=float(rng.choice([0.0, 1.0])),
            max_hold_bars=int(rng.choice([0, 12, 32])),
            use_signal_exit=int(rng.integers(0, 2)),
            use_regime_exit=int(rng.integers(0, 2)),
            cooldown_bars=int(rng.choice([0, 2, 5])),
            allow_long=int(rng.choice([1, 1, 0])),
            allow_short=int(rng.choice([1, 1, 0])),
            latency_bars=int(rng.choice([0, 1])),
        )
        cm = CostModel(cost_multiplier=float(rng.choice([1.0, 1.5, 2.5])))

        res_dec = run_exact_decimal_backtest(
            bars, sig_dir, sl_dist, exit_l, exit_s, atr, regime, cm, params, m1_h, m1_l
        )
        res_c = run_c_single(
            bars, sig_dir, sl_dist, exit_l, exit_s, atr, regime, cm, params, m1_h, m1_l
        )

        assert res_c.n_trades == res_dec.n_trades, f"trial={trial} trades {res_c.n_trades}!={res_dec.n_trades}"
        assert res_c.ambiguous_bars == res_dec.ambiguous_bars, f"trial={trial} ambig mismatch"
        assert abs(res_c.total_net_r - res_dec.total_net_r) < 1e-6, (
            f"trial={trial} net_r {res_c.total_net_r} vs {res_dec.total_net_r}"
        )
        assert abs(res_c.max_dd_r - res_dec.max_dd_r) < 1e-6
        assert abs(res_c.final_equity_comp - res_dec.final_equity_comp) < 1e-2

        for td, tc in zip(res_dec.trades, res_c.trades):
            assert td.entry_bar == tc.entry_bar
            assert td.exit_bar == tc.exit_bar
            assert td.exit_reason == tc.exit_reason
            assert abs(td.realized_r - tc.realized_r) < 1e-6

        # Reconcile batch jump-table C and Rust on every 5th trial
        if trial % 5 == 0:
            ns = build_next_sig_idx(sig_dir)
            sl_mat = np.ascontiguousarray(sl_dist[None, :], dtype=np.float64)
            p_arr = pack_params_array([params])
            out_cb, _, _ = run_c_batch_multi_sl(
                bars, sig_dir, sl_mat, p_arr, 1, exit_l, exit_s, atr, regime, ns, cm, m1_h, m1_l
            )
            assert int(out_cb[0]["n_trades"]) == res_dec.n_trades, f"trial={trial} c_batch mismatch"
            assert abs(float(out_cb[0]["total_net_r"]) - res_dec.total_net_r) < 1e-6

            out_rb = run_rust_batch_multi_sl(
                bars, sig_dir, sl_mat, [params], exit_l, exit_s, atr, regime, ns, cm, m1_h, m1_l
            )
            assert int(out_rb[0]["n_trades"]) == res_dec.n_trades, f"trial={trial} rust mismatch"
            assert abs(float(out_rb[0]["total_net_r"]) - res_dec.total_net_r) < 1e-6


def test_reconcile_numba_matches_decimal():
    bars, m1_h, m1_l = _make_synthetic_bars(seed=99, n_m1=6000)
    n = len(bars)
    rng = np.random.default_rng(55)
    sig_dir = np.where(rng.random(n) < 0.08, 1, np.where(rng.random(n) > 0.92, -1, 0)).astype(np.int8)
    sl_mat = np.vstack([np.full(n, 2.0), np.full(n, 4.0)])
    atr = np.maximum(bars.high - bars.low, 0.5)
    params_list = [
        SimParams(tp_r=1.5),
        SimParams(tp_r=3.0, be_trigger_r=1.0),
        SimParams(tp_r=0.0, trail_mult=2.0, max_hold_bars=24),
    ]
    cm = CostModel()
    ns = build_next_sig_idx(sig_dir)
    ntr, nr, ndd = run_numba_batch_multi_sl(bars, sig_dir, sl_mat, params_list, atr, ns, cm, m1_h, m1_l)
    for si in range(2):
        for ei, p in enumerate(params_list):
            idx = si * len(params_list) + ei
            ref = run_exact_decimal_backtest(bars, sig_dir, sl_mat[si], None, None, atr, None, cm, p, m1_h, m1_l)
            assert int(ntr[idx]) == ref.n_trades
            assert abs(float(nr[idx]) - ref.total_net_r) < 1e-6
            assert abs(float(ndd[idx]) - ref.max_dd_r) < 1e-6


def test_gap_loss_exceeds_minus_1r_never_capped():
    # Create a gap-down bar blowing straight through long SL
    t0 = 1_609_459_200_000_000_000
    ts = t0 + np.arange(10, dtype=np.int64) * 60_000_000_000
    o = np.array([1800, 1800, 1800, 1780, 1780, 1780, 1780, 1780, 1780, 1780], dtype=np.float64)
    h = o + 1.0
    l = o - 1.0
    c = o.copy()
    bars = resample_from_m1(ts, o, h, l, c, np.ones(10), "1m")
    sig_dir = np.zeros(10, dtype=np.int8)
    sig_dir[0] = 1
    sl_dist = np.full(10, 5.0)
    p = SimParams(tp_r=2.0)
    res_d = run_exact_decimal_backtest(bars, sig_dir, sl_dist, params=p)
    res_c = run_c_single(bars, sig_dir, sl_dist, params=p)
    assert res_d.n_trades == 1
    assert res_d.trades[0].realized_r < -3.0, f"Expected gap loss < -3R, got {res_d.trades[0].realized_r}"
    assert abs(res_d.trades[0].realized_r - res_c.trades[0].realized_r) < 1e-6


def test_reconcile_compact_bar_micro_sweep():
    from xau_factory.backtest.native_engine import pack_compact_bars, run_c_fine_micro_sweep
    bars, m1_h, m1_l = _make_synthetic_bars(seed=321, n_m1=7500)
    n = len(bars)
    rng = np.random.default_rng(101)
    u = rng.random(n)
    sig_dir = np.where(u < 0.08, 1, np.where(u > 0.92, -1, 0)).astype(np.int8)
    sl_mat = np.vstack([rng.uniform(1.5, 5.0, size=n), rng.uniform(2.0, 7.0, size=n)])
    el = (rng.random(n) < 0.05).astype(np.int8)
    es = (rng.random(n) < 0.05).astype(np.int8)
    atr = np.maximum(bars.high - bars.low, 0.5)
    reg = rng.integers(0, 4, size=n, dtype=np.int8)
    cb = pack_compact_bars(bars, atr=atr, regime_id=reg, sig_exit_long=el, sig_exit_short=es)
    assert cb.itemsize == 64, f"Expected 64-byte CompactBar, got {cb.itemsize}"
    params_list = [
        SimParams(tp_r=2.1),
        SimParams(tp_r=3.0, be_trigger_r=1.0, partial_tp_r=1.2, partial_tp_frac=0.5, be_on_partial=1),
        SimParams(order_type=ORDER_LIMIT, order_offset_atr=0.25, tp_r=2.5),
        SimParams(order_type=ORDER_STOP, order_offset_atr=0.2, tp_r=0.0, trail_mult=2.0, use_signal_exit=1, use_regime_exit=1),
        SimParams(tp_r=4.0, allow_long=1, allow_short=0, max_hold_bars=20, cooldown_bars=2),
    ]
    cm = CostModel(cost_multiplier=1.5)
    ns = build_next_sig_idx(sig_dir)
    p_arr = pack_params_array(params_list)
    out_s, _, _ = run_c_fine_micro_sweep(
        cb, bars.tf_minutes, sig_dir, sl_mat, p_arr, len(params_list),
        ns, cm, m1_h, m1_l, 0, n, int(bars.year[0]), int(bars.year[-1]), True,
    )
    for si in range(2):
        for ei, p in enumerate(params_list):
            idx = si * len(params_list) + ei
            ref = run_exact_decimal_backtest(bars, sig_dir, sl_mat[si], el, es, atr, reg, cm, p, m1_h, m1_l)
            assert int(out_s[idx]["n_trades"]) == ref.n_trades
            assert abs(float(out_s[idx]["total_net_r"]) - ref.total_net_r) < 1e-6
            assert abs(float(out_s[idx]["max_dd_r"]) - ref.max_dd_r) < 1e-6


def test_limit_no_phantom_fill_tp_before_entry():
    """Verify a 1H bar that hits TP BEFORE dipping to a buy-limit cannot produce a phantom win."""
    from xau_factory.backtest.native_engine import pack_compact_bars, run_c_fine_micro_sweep
    t0 = 1_609_459_200_000_000_000
    n_m1 = 180  # 3 full 1H bars
    ts = t0 + np.arange(n_m1, dtype=np.int64) * 60_000_000_000
    o = np.full(n_m1, 1800.0)
    h = np.full(n_m1, 1800.5)
    l = np.full(n_m1, 1799.5)
    c = np.full(n_m1, 1800.0)
    # Bar 1 (minutes 60..119): first SPIKES UP to 1820 at m=65 (above TP),
    # then DIPS to 1795 at m=90 (fills buy-limit at 1796), then drops to 1790 at m=105 (hits SL at 1791)!
    h[65] = 1820.0; c[65] = 1810.0
    l[90] = 1795.0; c[90] = 1796.0
    l[105] = 1790.0; c[105] = 1790.5
    bars = resample_from_m1(ts, o, h, l, c, np.ones(n_m1), "1H")
    assert len(bars) == 3
    sig_dir = np.array([1, 0, 0], dtype=np.int8)
    sl_dist = np.full(3, 5.0)
    atr = np.full(3, 8.0)  # offset=0.5*8=4 => buy-limit trigger = 1800 - 4 = 1796
    p = SimParams(order_type=ORDER_LIMIT, order_offset_atr=0.5, tp_r=2.5)  # TP = 1796 + 12.5 = 1808.5
    cm = CostModel()

    res_d = run_exact_decimal_backtest(bars, sig_dir, sl_dist, atr=atr, cost_model=cm, params=p, m1_high=h, m1_low=l)
    res_c = run_c_single(bars, sig_dir, sl_dist, atr=atr, cost_model=cm, params=p, m1_high=h, m1_low=l)
    assert res_d.n_trades == 1
    assert res_d.trades[0].exit_reason == "STOP_LOSS", f"Expected STOP_LOSS, got {res_d.trades[0].exit_reason}"
    assert res_d.trades[0].realized_r < -0.9
    assert abs(res_d.total_net_r - res_c.total_net_r) < 1e-6

    # Also verify CompactBar and Rust agree identically
    cb = pack_compact_bars(bars, atr=atr)
    ns = build_next_sig_idx(sig_dir)
    out_cb, _, _ = run_c_fine_micro_sweep(cb, bars.tf_minutes, sig_dir, sl_dist[None, :], pack_params_array([p]), 1, ns, cm, h, l, 0, 3, int(bars.year[0]), int(bars.year[-1]), True)
    out_r = run_rust_batch_multi_sl(bars, sig_dir, sl_dist[None, :], [p], atr=atr, next_sig_idx=ns, cost_model=cm, m1_high=h, m1_low=l)
    assert abs(float(out_cb[0]["total_net_r"]) - res_d.total_net_r) < 1e-6
    assert abs(float(out_r[0]["total_net_r"]) - res_d.total_net_r) < 1e-6


def test_cost_in_bps_reconciliation():
    """Verify cost_in_bps=1 scales spread/slippage/comm with price identically across Decimal, C, CompactBar, and Rust."""
    from xau_factory.backtest.native_engine import pack_compact_bars, run_c_fine_micro_sweep
    rng = np.random.default_rng(2026)
    n_m1 = 7500
    t0 = 1_609_459_200_000_000_000
    ts = t0 + np.arange(n_m1, dtype=np.int64) * 60_000_000_000
    # Wide crypto-like price drift from 3,000 -> 60,000 to make bps scaling unmistakable!
    px = np.geomspace(3_000.0, 60_000.0, n_m1) * np.exp(np.cumsum(rng.normal(0.0, 0.0012, size=n_m1)))
    o = np.empty(n_m1); o[0] = px[0]; o[1:] = px[:-1]
    c = px
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.0008, size=n_m1)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.0008, size=n_m1)))
    bars = resample_from_m1(ts, o, h, l, c, np.ones(n_m1), "15m")
    n = len(bars)
    u = rng.random(n)
    sig_dir = np.where(u < 0.12, 1, np.where(u > 0.88, -1, 0)).astype(np.int8)
    sl_dist = np.maximum(bars.close * 0.015, 5.0)
    el = (rng.random(n) < 0.04).astype(np.int8)
    es = (rng.random(n) < 0.04).astype(np.int8)
    atr = np.maximum(bars.high - bars.low, 1.0)
    reg = rng.integers(0, 4, size=n, dtype=np.int8)
    cm = CostModel(
        base_spread_usd=3.0, rollover_spread_usd=6.0, slippage_per_side_usd=3.0,
        commission_rt_usd=8.0, swap_annual_long=-0.10, swap_annual_short=0.0,
        cost_multiplier=1.0, cost_in_bps=1,
    )
    params_list = [
        SimParams(tp_r=2.5, leverage=5.0, min_sl_dist=5.0),
        SimParams(tp_r=4.0, partial_tp_r=1.5, partial_tp_frac=0.5, be_on_partial=1, leverage=5.0, min_sl_dist=5.0),
        SimParams(order_type=ORDER_LIMIT, order_offset_atr=0.3, tp_r=2.5, leverage=5.0, min_sl_dist=5.0),
    ]
    cb = pack_compact_bars(bars, atr=atr, regime_id=reg, sig_exit_long=el, sig_exit_short=es)
    ns = build_next_sig_idx(sig_dir)
    out_cb, _, _ = run_c_fine_micro_sweep(cb, bars.tf_minutes, sig_dir, sl_dist[None, :], pack_params_array(params_list), len(params_list), ns, cm, h, l, 0, n, int(bars.year[0]), int(bars.year[-1]), True)
    out_r = run_rust_batch_multi_sl(bars, sig_dir, sl_dist[None, :], params_list, el, es, atr, reg, ns, cm, h, l)

    for ei, p in enumerate(params_list):
        rd = run_exact_decimal_backtest(bars, sig_dir, sl_dist, el, es, atr, reg, cm, p, h, l)
        rc = run_c_single(bars, sig_dir, sl_dist, el, es, atr, reg, cm, p, h, l)
        assert rd.n_trades > 5
        assert rc.n_trades == rd.n_trades
        assert abs(rc.total_net_r - rd.total_net_r) < 1e-6
        assert int(out_cb[ei]["n_trades"]) == rd.n_trades
        assert abs(float(out_cb[ei]["total_net_r"]) - rd.total_net_r) < 1e-6
        assert int(out_r[ei]["n_trades"]) == rd.n_trades
        assert abs(float(out_r[ei]["total_net_r"]) - rd.total_net_r) < 1e-6

