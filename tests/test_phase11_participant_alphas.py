"""Unit tests for Phase 11 participant-behavior & microstructure alphas."""

from __future__ import annotations

import numpy as np
import pytest

from xau_factory.data.timeframes import BarData, resample_from_m1
from xau_factory.features.phase11_participant_alphas import (
    PHASE11_ALPHA_NAMES,
    PHASE11_ALPHA_REGISTRY,
    compute_participant_behavior_features,
    compute_phase11_alpha,
)


def _make_bars(
    n: int = 1200,
    base_price: float = 2000.0,
    seed: int = 11,
    zero_vol: bool = False,
    constant_px: bool = False,
) -> BarData:
    rng = np.random.default_rng(seed)
    t0 = 1_451_606_400_000_000_000  # 2016-01-01 00:00:00 UTC
    ts = t0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000
    if n == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i64 = np.zeros(0, dtype=np.int64)
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_i8 = np.zeros(0, dtype=np.int8)
        return BarData(
            timeframe="1H", tf_minutes=60,
            open_ts_ns=empty_i64, close_ts_ns=empty_i64,
            open=empty_f, high=empty_f, low=empty_f, close=empty_f, volume=empty_f,
            m1_start_idx=empty_i64, m1_end_idx=empty_i64, gap_before=empty_i8,
            year=empty_i32, dow=empty_i8, hour_utc=empty_i8, minute_utc=empty_i8, day_id=empty_i64,
        )
    if constant_px:
        c = np.full(n, base_price, dtype=np.float64)
        o = c.copy()
        h = c.copy()
        l = c.copy()
    else:
        # Alternate trend up/down waves and mean-reverting chop with occasional stop sweeps
        t = np.arange(n, dtype=np.float64)
        drift = 0.0025 * np.sin(t / 45.0)
        rets = drift + rng.normal(0.0, 0.006, n)
        # Inject stop-hunt cascade spikes both down and up
        for idx in (220, 480, 740, 980):
            if idx < n:
                rets[idx] = -0.025
        for idx in (340, 610, 860, 1080):
            if idx < n:
                rets[idx] = 0.025
        c = base_price * np.exp(np.cumsum(rets))
        o = np.empty_like(c)
        o[0] = base_price
        o[1:] = c[:-1]
        wick_up = np.abs(rng.normal(0.0, 0.004, n)) * c
        wick_dn = np.abs(rng.normal(0.0, 0.004, n)) * c
        h = np.maximum(o, c) + wick_up
        l = np.maximum(np.minimum(o, c) - wick_dn, base_price * 1e-4)
        # Turn spikes into sweep-and-close-inside wicks
        for idx in (220, 480, 740, 980):
            if idx < n:
                l[idx] = min(l[idx], c[idx] * 0.965)
                c[idx] = o[idx] * 0.999
        for idx in (340, 610, 860, 1080):
            if idx < n:
                h[idx] = max(h[idx], c[idx] * 1.035)
                c[idx] = o[idx] * 1.001
    v = np.zeros(n, dtype=np.float64) if zero_vol else rng.uniform(50.0, 2000.0, n)
    return resample_from_m1(ts, o, h, l, c, v, "1H")


def _slice_bars(bars: BarData, end: int) -> BarData:
    return BarData(
        timeframe=bars.timeframe,
        tf_minutes=bars.tf_minutes,
        open_ts_ns=bars.open_ts_ns[:end].copy(),
        close_ts_ns=bars.close_ts_ns[:end].copy(),
        open=bars.open[:end].copy(),
        high=bars.high[:end].copy(),
        low=bars.low[:end].copy(),
        close=bars.close[:end].copy(),
        volume=bars.volume[:end].copy(),
        m1_start_idx=bars.m1_start_idx[:end].copy(),
        m1_end_idx=bars.m1_end_idx[:end].copy(),
        gap_before=bars.gap_before[:end].copy(),
        year=bars.year[:end].copy(),
        dow=bars.dow[:end].copy(),
        hour_utc=bars.hour_utc[:end].copy(),
        minute_utc=bars.minute_utc[:end].copy(),
        day_id=bars.day_id[:end].copy(),
    )


def test_participant_features_strict_prefix_and_future_perturbation_invariance():
    bars = _make_bars(n=900, base_price=2500.0, seed=101)
    cutoff = 540
    sub = _slice_bars(bars, cutoff)

    # Perturb future massively
    pert = _slice_bars(bars, len(bars))
    pert.open[cutoff:] *= 3.0
    pert.high[cutoff:] *= 3.5
    pert.low[cutoff:] *= 2.5
    pert.close[cutoff:] *= 3.0
    pert.volume[cutoff:] *= 10.0

    f_full = compute_participant_behavior_features(bars)
    f_sub = compute_participant_behavior_features(sub)
    f_pert = compute_participant_behavior_features(pert)

    expected_keys = {
        "vpin_toxicity_z",
        "kyle_lambda_z",
        "forced_liq_pressure",
        "algo_crowding_sync",
        "gamma_pin_magnet",
        "carry_funding_crowding",
    }
    assert set(f_full.keys()) == expected_keys

    for k in expected_keys:
        assert f_full[k].dtype == np.float64
        assert f_full[k].flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(f_full[k]))
        np.testing.assert_allclose(f_sub[k], f_full[k][:cutoff], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(f_pert[k][:cutoff], f_full[k][:cutoff], rtol=0.0, atol=1e-12)

    assert np.all(f_full["algo_crowding_sync"] >= -1.0 - 1e-12)
    assert np.all(f_full["algo_crowding_sync"] <= 1.0 + 1e-12)


def test_all_6_participant_alphas_strict_prefix_invariance():
    assert len(PHASE11_ALPHA_NAMES) == 6
    assert set(PHASE11_ALPHA_REGISTRY.keys()) == set(PHASE11_ALPHA_NAMES)

    bars = _make_bars(n=1000, base_price=2200.0, seed=77)
    cutoff = 620
    sub = _slice_bars(bars, cutoff)
    pert = _slice_bars(bars, len(bars))
    pert.open[cutoff:] *= 3.0
    pert.high[cutoff:] *= 3.4
    pert.low[cutoff:] *= 2.4
    pert.close[cutoff:] *= 3.0
    pert.volume[cutoff:] *= 10.0

    for fam in PHASE11_ALPHA_NAMES:
        s_full, el_full, es_full = compute_phase11_alpha(bars, fam, threshold=0.8)
        s_sub, el_sub, es_sub = compute_phase11_alpha(sub, fam, threshold=0.8)
        s_pert, el_pert, es_pert = compute_phase11_alpha(pert, fam, threshold=0.8)

        assert s_full.dtype == np.int8 and s_full.flags["C_CONTIGUOUS"]
        assert el_full.dtype == np.bool_ and es_full.dtype == np.bool_
        assert np.all(s_full[:120] == 0)
        np.testing.assert_array_equal(s_sub, s_full[:cutoff])
        np.testing.assert_array_equal(el_sub, el_full[:cutoff])
        np.testing.assert_array_equal(es_sub, es_full[:cutoff])
        np.testing.assert_array_equal(s_pert[:cutoff], s_full[:cutoff])


def test_scale_invariance_across_eurusd_xauusd_btcusdt():
    b_fx = _make_bars(n=1200, base_price=1.08, seed=42)
    b_au = _make_bars(n=1200, base_price=2500.0, seed=42)
    b_btc = _make_bars(n=1200, base_price=85000.0, seed=42)

    f_fx = compute_participant_behavior_features(b_fx)
    f_au = compute_participant_behavior_features(b_au)
    f_btc = compute_participant_behavior_features(b_btc)

    assert np.std(f_fx["gamma_pin_magnet"]) > 0.0
    assert np.std(f_au["gamma_pin_magnet"]) > 0.0
    assert np.std(f_btc["gamma_pin_magnet"]) > 0.0
    np.testing.assert_allclose(f_fx["algo_crowding_sync"], f_au["algo_crowding_sync"], atol=1e-10)
    np.testing.assert_allclose(f_fx["algo_crowding_sync"], f_btc["algo_crowding_sync"], atol=1e-10)

    # Every family emits signals across realistic 1200-bar waves
    for fam in PHASE11_ALPHA_NAMES:
        s_au, _, _ = compute_phase11_alpha(b_au, fam, threshold=0.75)
        n_long = int(np.sum(s_au == 1))
        n_short = int(np.sum(s_au == -1))
        assert n_long + n_short > 0, f"{fam} emitted zero signals on 1200-bar wave"


def test_edge_cases_and_unknown_family():
    for kwargs in (
        {"n": 0, "base_price": 2000.0},
        {"n": 40, "base_price": 2000.0},
        {"n": 300, "base_price": 2000.0, "zero_vol": True},
        {"n": 300, "base_price": 2000.0, "constant_px": True},
    ):
        b = _make_bars(**kwargs)
        feats = compute_participant_behavior_features(b)
        for arr in feats.values():
            assert len(arr) == len(b)
            assert np.all(np.isfinite(arr))
        for fam in PHASE11_ALPHA_NAMES:
            sig, el, es = compute_phase11_alpha(b, fam, threshold=1.0)
            assert len(sig) == len(b)
            assert len(el) == len(b)
            assert len(es) == len(b)

    with pytest.raises(ValueError, match="Unknown Phase 11 alpha family"):
        compute_phase11_alpha(_make_bars(n=50), "does_not_exist")
