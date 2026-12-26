"""Strict causality, prefix-invariance, mathematical behavior, and simulator tests for Phase 3 alphas.

Proves bit-for-bit prefix invariance `f(bars[:t]) == f(bars)[:t]` across ALL 6 new alpha signals
over boundary and interior cutoffs, plus future-perturbation invariance, scale invariance,
and regime/event-specific domain behavior.
"""

from __future__ import annotations

import numpy as np
import pytest

from xau_factory.backtest.models import CostModel, SimParams
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_compact_bars,
    pack_params_array,
    run_c_fine_micro_sweep,
    run_c_single,
)
from xau_factory.data.timeframes import BarData, resample_from_m1
from xau_factory.features.phase3_alphas import (
    PHASE3_ALPHA_NAMES,
    PHASE3_ALPHA_REGISTRY,
    asymmetric_skew_trend,
    compute_phase3_alpha,
    liquidity_sweep_reversal,
    multi_horizon_hurst,
    multi_horizon_hurst_switch,
    post_shock_fade,
    vol_adjusted_carry_momentum,
    volatility_squeeze_breakout,
)
from xau_factory.search.plateau_selector import build_plateau_exit_grid, select_best_plateau_config


def _slice_bars_prefix(bars: BarData, t: int) -> BarData:
    """Return exact prefix `bars[:t]` as a new BarData."""
    n = len(bars)
    mask = np.zeros(n, dtype=bool)
    mask[:t] = True
    return bars.slice_mask(mask)


def _make_bars_from_ohlcv(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray | None = None,
    tf: str = "4H",
) -> BarData:
    n = len(c)
    if v is None:
        v = np.full(n, 100.0, dtype=np.float64)
    tf_min = 240 if tf == "4H" else 60
    t0 = 1_514_764_800_000_000_000  # 2018-01-01 UTC
    ts = t0 + np.arange(n, dtype=np.int64) * tf_min * 60_000_000_000
    return resample_from_m1(ts, o, h, l, c, v, tf)


def _make_rich_multi_regime_bars(n: int = 800, seed: int = 42) -> BarData:
    """Synthetic multi-regime OHLCV featuring squeezes, shocks, trends, mean-reversion, and wick sweeps."""
    rng = np.random.default_rng(seed)
    c = np.empty(n, dtype=np.float64)
    o = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)
    v = rng.uniform(50.0, 500.0, n)

    px = 1800.0
    for i in range(n):
        phase = (i // 100) % 4
        if phase == 0:
            # Quiet squeeze + breakout impulse
            if (i % 100) < 60:
                ret = rng.normal(0.0, 0.0012)
            elif (i % 100) < 80:
                ret = 0.0085 + rng.normal(0.0, 0.0025)
            else:
                ret = -0.0065 + rng.normal(0.0, 0.003)
        elif phase == 1:
            # Persistent positively-skewed trend
            shock = rng.exponential(0.005) if rng.random() < 0.25 else 0.0
            ret = 0.0022 + shock - 0.0015 + rng.normal(0.0, 0.0025)
        elif phase == 2:
            # Anti-persistent mean-reverting oscillation
            target = 1800.0 * (1.0 + 0.06 * np.sin(i * 0.45))
            ret = 0.45 * np.log(target / max(px, 1e-6)) + rng.normal(0.0, 0.003)
        else:
            # Negatively-skewed downtrend with periodic liquidity shocks
            ret = -0.0025 + rng.normal(0.0, 0.0035)
            if (i % 25) == 10:
                ret = -0.032  # sharp crash shock
            elif (i % 25) == 11:
                ret = 0.007   # settlement rebound

        o_i = px
        c_i = max(10.0, o_i * np.exp(ret))
        wick_up = abs(rng.normal(0.0, 0.0025))
        wick_dn = abs(rng.normal(0.0, 0.0025))
        # Inject occasional deep liquidity sweep wicks
        if i % 37 == 15:
            wick_dn = 0.018
            c_i = max(o_i * 1.002, c_i)
        elif i % 37 == 30:
            wick_up = 0.018
            c_i = min(o_i * 0.998, c_i)

        h_i = max(o_i, c_i) * (1.0 + wick_up)
        l_i = min(o_i, c_i) * (1.0 - wick_dn)

        o[i], h[i], l[i], c[i] = o_i, h_i, l_i, c_i
        px = c_i

    return _make_bars_from_ohlcv(o, h, l, c, v, tf="4H")


# ---------------------------------------------------------------------------
# 1. Exact Output Contract & Registry
# ---------------------------------------------------------------------------

def test_registry_has_all_six_alphas_and_exact_return_contract():
    expected = {
        "volatility_squeeze_breakout",
        "post_shock_fade",
        "multi_horizon_hurst_switch",
        "liquidity_sweep_reversal",
        "asymmetric_skew_trend",
        "vol_adjusted_carry_momentum",
    }
    assert set(PHASE3_ALPHA_NAMES) == expected
    assert set(PHASE3_ALPHA_REGISTRY.keys()) == expected

    bars = _make_rich_multi_regime_bars(n=800, seed=7)
    for name in PHASE3_ALPHA_NAMES:
        sig, ex_l, ex_s = compute_phase3_alpha(bars, name, threshold=1.0)
        assert sig.dtype == np.int8, f"{name} sig must be int8"
        assert ex_l.dtype == np.bool_, f"{name} exit_long must be bool"
        assert ex_s.dtype == np.bool_, f"{name} exit_short must be bool"
        assert sig.shape == (len(bars),)
        assert ex_l.shape == (len(bars),)
        assert ex_s.shape == (len(bars),)
        assert sig.flags["C_CONTIGUOUS"]
        assert ex_l.flags["C_CONTIGUOUS"]
        assert ex_s.flags["C_CONTIGUOUS"]
        assert set(np.unique(sig).tolist()).issubset({-1, 0, 1})
        assert int(np.count_nonzero(sig)) > 0, f"{name} emitted zero signals on rich multi-regime test data"

        # Empty input edge case
        empty = _slice_bars_prefix(bars, 0)
        e_sig, e_l, e_s = compute_phase3_alpha(empty, name)
        assert len(e_sig) == 0 and e_sig.dtype == np.int8
        assert len(e_l) == 0 and e_l.dtype == np.bool_
        assert len(e_s) == 0 and e_s.dtype == np.bool_

    with pytest.raises(ValueError):
        compute_phase3_alpha(bars, "nonexistent_alpha")


# ---------------------------------------------------------------------------
# 2. STRICT PREFIX-INVARIANCE CAUSALITY PROOF: f(bars[:t]) == f(bars)[:t]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha_name", PHASE3_ALPHA_NAMES)
def test_strict_prefix_invariance_exact_equality_all_6_alphas(alpha_name: str):
    """Prove exact bit-for-bit prefix invariance: f(bars[:t]) == f(bars)[:t] for all t."""
    bars = _make_rich_multi_regime_bars(n=800, seed=101)
    fn = PHASE3_ALPHA_REGISTRY[alpha_name]
    full_sig, full_exl, full_exs = fn(bars, threshold=1.0)

    # Confirm non-trivial signal activity so equality is not vacuous
    assert int(np.count_nonzero(full_sig)) > 0, f"{alpha_name} must fire signals on test bars"
    assert int(np.count_nonzero(full_exl)) > 0 or int(np.count_nonzero(full_exs)) > 0

    cutoffs = (0, 1, 10, 48, 96, 119, 120, 121, 180, 300, 450, 620, 799)
    for t in cutoffs:
        prefix_bars = _slice_bars_prefix(bars, t)
        p_sig, p_exl, p_exs = fn(prefix_bars, threshold=1.0)
        assert np.array_equal(p_sig, full_sig[:t]), f"PREFIX LEAK in {alpha_name} sig at t={t}"
        assert np.array_equal(p_exl, full_exl[:t]), f"PREFIX LEAK in {alpha_name} exit_long at t={t}"
        assert np.array_equal(p_exs, full_exs[:t]), f"PREFIX LEAK in {alpha_name} exit_short at t={t}"


@pytest.mark.parametrize("alpha_name", PHASE3_ALPHA_NAMES)
def test_violent_future_perturbation_zero_lookahead(alpha_name: str):
    """Mutating bars[cutoff:] drastically must produce ZERO change in outputs[:cutoff]."""
    bars1 = _make_rich_multi_regime_bars(n=800, seed=202)
    cutoff = 520

    o2 = bars1.open.copy()
    h2 = bars1.high.copy()
    l2 = bars1.low.copy()
    c2 = bars1.close.copy()
    v2 = bars1.volume.copy()
    o2[cutoff:] *= 3.1
    h2[cutoff:] *= 4.0
    l2[cutoff:] *= 1.8
    c2[cutoff:] *= 2.9
    v2[cutoff:] *= 25.0
    bars2 = _make_bars_from_ohlcv(o2, h2, l2, c2, v2, tf="4H")

    fn = PHASE3_ALPHA_REGISTRY[alpha_name]
    s1, xl1, xs1 = fn(bars1)
    s2, xl2, xs2 = fn(bars2)

    assert np.array_equal(s1[:cutoff], s2[:cutoff]), f"FUTURE LEAK in {alpha_name} sig!"
    assert np.array_equal(xl1[:cutoff], xl2[:cutoff]), f"FUTURE LEAK in {alpha_name} exit_long!"
    assert np.array_equal(xs1[:cutoff], xs2[:cutoff]), f"FUTURE LEAK in {alpha_name} exit_short!"


# ---------------------------------------------------------------------------
# 3. Multi-Asset Scale Invariance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha_name", PHASE3_ALPHA_NAMES)
def test_multi_asset_price_scale_invariance(alpha_name: str):
    """Signals must be identical across FX (~1.8), Gold (~1800), and BTC (~180,000) price scales."""
    bars = _make_rich_multi_regime_bars(n=600, seed=303)
    fn = PHASE3_ALPHA_REGISTRY[alpha_name]
    s_base, xl_base, xs_base = fn(bars)

    for mult in (0.001, 50.0):
        scaled = _make_bars_from_ohlcv(
            bars.open * mult,
            bars.high * mult,
            bars.low * mult,
            bars.close * mult,
            bars.volume,
            tf="4H",
        )
        s_m, xl_m, xs_m = fn(scaled)
        assert np.array_equal(s_base, s_m), f"{alpha_name} not scale-invariant for mult={mult}"
        assert np.array_equal(xl_base, xl_m)
        assert np.array_equal(xs_base, xs_m)


# ---------------------------------------------------------------------------
# 4. Domain-Specific Quantitative Behavior Tests
# ---------------------------------------------------------------------------

def test_volatility_squeeze_breakout_fires_on_compression_then_expansion():
    rng = np.random.default_rng(11)
    n = 300
    c = np.empty(n, dtype=np.float64)
    o = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)

    px = 100.0
    for i in range(n):
        if i < 160:
            ret = rng.normal(0.0, 0.008)
            wk = 0.006
        elif i < 205:
            # Tight BB/KC volatility squeeze
            ret = rng.normal(0.0, 0.0005)
            wk = 0.002
        elif i < 220:
            # Decisive upward volatility expansion breakout
            ret = 0.014
            wk = 0.004
        else:
            ret = rng.normal(0.0, 0.004)
            wk = 0.003
        o[i] = px
        c[i] = px * np.exp(ret)
        h[i] = max(o[i], c[i]) * (1.0 + wk)
        l[i] = min(o[i], c[i]) * (1.0 - wk)
        px = c[i]

    bars = _make_bars_from_ohlcv(o, h, l, c)
    sig, _, _ = volatility_squeeze_breakout(bars, threshold=1.0)
    # Must NOT fire during the tight quiet squeeze interior [170..204]
    assert int(np.count_nonzero(sig[170:205])) == 0
    # Must fire bullish breakout (+1) when expansion breaks out around [205..215]
    assert int(np.sum(sig[205:216] == 1)) >= 1


def test_post_shock_fade_waits_strictly_until_shock_settles():
    rng = np.random.default_rng(22)
    n = 260
    o = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)

    px = 2000.0
    shock_idx = 200
    for i in range(n):
        if i == shock_idx:
            # Massive panic crash bar (> 5x ATR)
            o[i] = px
            c[i] = px * 0.945
            h[i] = o[i] * 1.001
            l[i] = c[i] * 0.996
        elif i == shock_idx + 1:
            # Calm settlement & buyer absorption bar strictly holding above shock_low
            o[i] = px
            c[i] = px * 1.012
            l[i] = px * 0.998
            h[i] = c[i] * 1.002
        else:
            o[i] = px
            c[i] = px * np.exp(rng.normal(0.0, 0.003))
            h[i] = max(o[i], c[i]) * 1.002
            l[i] = min(o[i], c[i]) * 0.998
        px = c[i]

    bars = _make_bars_from_ohlcv(o, h, l, c)
    sig, ex_l, _ = post_shock_fade(bars, threshold=1.0)
    # Strictly ZERO fade signal ON the shock bar itself (and protective long exit active)
    assert sig[shock_idx] == 0
    assert bool(ex_l[shock_idx]) is True
    # Long fade (+1) triggers strictly AFTER shock settles
    assert sig[shock_idx + 1] == 1


def test_multi_horizon_hurst_switch_flat_in_transition_and_switches_regimes():
    bars = _make_rich_multi_regime_bars(n=800, seed=55)
    h_vals = multi_horizon_hurst(bars.close, w_short=48, w_long=96)
    sig, _, _ = multi_horizon_hurst_switch(bars, hurst_trend_th=0.54, hurst_mr_th=0.44)

    # STRICT INVARIANT: every bar in transition band [0.44, 0.54] MUST be flat (0)
    in_transition = np.isfinite(h_vals) & (h_vals >= 0.44) & (h_vals <= 0.54)
    assert int(np.count_nonzero(in_transition)) > 20
    assert np.all(sig[in_transition] == 0), "Non-zero signal found inside Hurst transition band [0.44, 0.54]!"

    # Must emit trend signals in persistent H > 0.54 bars AND MR signals in anti-persistent H < 0.44 bars
    assert int(np.count_nonzero(sig[np.isfinite(h_vals) & (h_vals > 0.54)])) > 0
    assert int(np.count_nonzero(sig[np.isfinite(h_vals) & (h_vals < 0.44)])) > 0


def test_liquidity_sweep_reversal_detects_wick_sweep_and_ignores_clean_breakdown():
    n = 220
    o = np.full(n, 100.0, dtype=np.float64)
    h = np.full(n, 101.2, dtype=np.float64)
    l = np.full(n, 98.8, dtype=np.float64)
    c = np.full(n, 100.0, dtype=np.float64)

    # Small realistic variation over prior bars so ATR ~ 2.4 and prior_ll ~ 98.5
    rng = np.random.default_rng(33)
    for i in range(n):
        mid = 100.0 + 0.4 * np.sin(i * 0.3)
        o[i] = mid - 0.1
        c[i] = mid + 0.1
        h[i] = mid + 1.1
        l[i] = mid - 1.1

    # Bar 160: Clean stop-hunt sweep below prior 20-bar low with close back inside & strong lower wick
    sweep_idx = 160
    prior_ll = float(np.min(l[sweep_idx - 20 : sweep_idx]))
    o[sweep_idx] = prior_ll + 0.3
    l[sweep_idx] = prior_ll - 1.6  # deep wick below prior low
    c[sweep_idx] = prior_ll + 0.8  # closed back inside prior range
    h[sweep_idx] = prior_ll + 1.0

    # Bar 190: Clean breakdown closing OUTSIDE below prior low -> must NOT trigger bullish sweep reversal
    bd_idx = 190
    prior_ll_bd = float(np.min(l[bd_idx - 20 : bd_idx]))
    o[bd_idx] = prior_ll_bd + 0.2
    h[bd_idx] = prior_ll_bd + 0.3
    l[bd_idx] = prior_ll_bd - 2.0
    c[bd_idx] = prior_ll_bd - 1.7

    bars = _make_bars_from_ohlcv(o, h, l, c)
    sig, _, _ = liquidity_sweep_reversal(bars, threshold=1.0, lookback=20)
    assert sig[sweep_idx] == 1
    assert sig[bd_idx] == 0


def test_asymmetric_skew_trend_and_vol_adjusted_carry_momentum_directional():
    # Build steady positively skewed uptrend with brief pause + resumption
    rng = np.random.default_rng(77)
    n = 320
    o = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    px = 500.0
    for i in range(n):
        if 210 <= i < 220:
            ret = -0.002  # brief shallow pullback
        else:
            # Positively skewed steady upward drift
            burst = 0.015 if (i % 12 == 0) else 0.0
            ret = 0.002 + burst + rng.normal(0.0, 0.0018)
        o[i] = px
        c[i] = px * np.exp(ret)
        h[i] = max(o[i], c[i]) * 1.0015
        l[i] = min(o[i], c[i]) * 0.9985
        px = c[i]

    bars = _make_bars_from_ohlcv(o, h, l, c)
    sig_sk, _, _ = asymmetric_skew_trend(bars, threshold=1.0)
    sig_cm, _, _ = vol_adjusted_carry_momentum(bars, threshold=1.0)
    assert int(np.sum(sig_sk == 1)) >= 1
    assert int(np.sum(sig_sk == -1)) == 0
    assert int(np.sum(sig_cm == 1)) >= 1
    assert int(np.sum(sig_cm == -1)) == 0


# ---------------------------------------------------------------------------
# 5. End-to-End Integration with C Backtest Engine & Plateau Selector
# ---------------------------------------------------------------------------

def test_all_6_alphas_integrate_with_c_engine_and_plateau_selector():
    bars = _make_rich_multi_regime_bars(n=800, seed=404)
    ex_presets, ex_groups = build_plateau_exit_grid(compact=True)
    ex_arr = pack_params_array([ep.params for ep in ex_presets])
    atr_sl = np.maximum(bars.high - bars.low, 0.5)
    sl_mat = np.ascontiguousarray(np.vstack([atr_sl * m for m in (1.0, 1.5, 2.0, 2.5)]), dtype=np.float64)
    sl_groups = [0, 0, 0, 0]
    cm = CostModel()

    for name in PHASE3_ALPHA_NAMES:
        sig, ex_l, ex_s = compute_phase3_alpha(bars, name, threshold=1.0)
        res = run_c_single(
            bars, sig, atr_sl * 1.5,
            sig_exit_long=ex_l, sig_exit_short=ex_s,
            cost_model=cm, params=SimParams(tp_r=2.0, use_signal_exit=1),
            record_trades=True,
        )
        assert res.n_trades >= 0

        cb = pack_compact_bars(bars, atr=atr_sl, sig_exit_long=ex_l, sig_exit_short=ex_s)
        ns = build_next_sig_idx(sig, 0, len(bars))
        out_s, ann_mat, _ = run_c_fine_micro_sweep(
            cb, bars.tf_minutes, sig, sl_mat, ex_arr, len(ex_presets),
            ns, cm, None, None, 0, len(bars), int(bars.year[0]), int(bars.year[-1]), True,
        )
        assert len(out_s) == sl_mat.shape[0] * len(ex_presets)
        # Ensure plateau selector runs cleanly without error (may return None or dict)
        _ = select_best_plateau_config(
            out_s["total_net_r"], out_s["max_dd_r"], out_s["n_trades"], ann_mat,
            sl_mat.shape[0], len(ex_presets), sl_groups, ex_groups,
            disc_years=1.0, min_trades=5,
        )
