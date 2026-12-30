"""Unit tests for Phase 14 strictly causal institutional MM & HF alpha library."""

from __future__ import annotations

import numpy as np
import pytest

from xau_factory.data.timeframes import BarData, resample_from_m1
from xau_factory.features.phase14_institutional_mm_alphas import (
    PHASE14_MM_FAMILIES,
    compute_institutional_mm_features,
    compute_phase14_mm_alpha,
)


def _make_bars(
    n: int = 1200,
    base_price: float = 2000.0,
    seed: int = 14,
    zero_vol: bool = False,
    constant_px: bool = False,
) -> BarData:
    if n == 0:
        ef = np.zeros(0, dtype=np.float64)
        ei64 = np.zeros(0, dtype=np.int64)
        ei32 = np.zeros(0, dtype=np.int32)
        ei8 = np.zeros(0, dtype=np.int8)
        return BarData(
            timeframe="1H", tf_minutes=60,
            open_ts_ns=ei64, close_ts_ns=ei64,
            open=ef, high=ef, low=ef, close=ef, volume=ef,
            m1_start_idx=ei64, m1_end_idx=ei64, gap_before=ei8,
            year=ei32, dow=ei8, hour_utc=ei8, minute_utc=ei8, day_id=ei64,
        )

    rng = np.random.default_rng(seed)
    t0 = 1_451_606_400_000_000_000  # 2016-01-01 00:00:00 UTC
    ts = t0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000

    if constant_px:
        c = np.full(n, base_price, dtype=np.float64)
        o = c.copy()
        h = c.copy()
        l = c.copy()
    else:
        t = np.arange(n, dtype=np.float64)
        # Multi-frequency waves create both trends (TSMOM/Ichimoku) and OU pullbacks
        drift = 0.0022 * np.sin(t / 70.0) + 0.0018 * np.sin(t / 13.0)
        rets = drift + rng.normal(0.0, 0.006, n)
        # Inject clustered Hawkes jumps up and down
        for idx in (210, 212, 214, 520, 522, 830, 831):
            if idx < n:
                rets[idx] = 0.022
        for idx in (360, 362, 680, 682, 684, 990, 992):
            if idx < n:
                rets[idx] = -0.022
        c = base_price * np.exp(np.cumsum(rets))
        o = np.empty_like(c)
        o[0] = base_price
        o[1:] = c[:-1]
        wick_up = np.abs(rng.normal(0.0, 0.004, n)) * c
        wick_dn = np.abs(rng.normal(0.0, 0.004, n)) * c
        h = np.maximum(o, c) + wick_up
        l = np.maximum(np.minimum(o, c) - wick_dn, base_price * 1e-4)
        # Inject liquidity vacuum sweep wicks with absorption closes
        for idx in (260, 440, 720, 960):
            if idx < n:
                l[idx] = min(l[idx], o[idx] * 0.96)
                c[idx] = o[idx] * 1.001
        for idx in (310, 580, 840, 1060):
            if idx < n:
                h[idx] = max(h[idx], o[idx] * 1.04)
                c[idx] = o[idx] * 0.999

    v = np.zeros(n, dtype=np.float64) if zero_vol else rng.uniform(80.0, 2500.0, n)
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


def test_family_names_exact():
    expected = (
        "mm_avellaneda_stoikov_inventory_skew",
        "mm_ofi_liquidity_vacuum_snipe",
        "hf_hawkes_self_exciting_momentum",
        "hf_kalman_ou_stat_arb_spread",
        "hybrid_champion_tsmom_mm_filter",
        "hybrid_champion_trend_hawkes_boost",
    )
    assert PHASE14_MM_FAMILIES == expected


@pytest.mark.parametrize("cutoff", [180, 260, 340, 420])
def test_strict_prefix_invariance_features_and_all_signals(cutoff: int):
    bars = _make_bars(n=700, base_price=2400.0, seed=101)
    sub = _slice_bars(bars, cutoff)

    f_full = compute_institutional_mm_features(bars)
    f_sub = compute_institutional_mm_features(sub)
    assert set(f_full.keys()) == set(f_sub.keys())
    for k, arr_full in f_full.items():
        assert arr_full.dtype == np.float64
        assert arr_full.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(arr_full)), f"Non-finite values in feature {k}"
        np.testing.assert_array_equal(f_sub[k], arr_full[:cutoff], err_msg=f"Prefix mismatch in feature {k} at t={cutoff}")

    for fam in PHASE14_MM_FAMILIES:
        s_full = compute_phase14_mm_alpha(bars, fam, threshold=0.75, cached_feats=f_full)
        s_full_uncached = compute_phase14_mm_alpha(bars, fam, threshold=0.75)
        s_sub = compute_phase14_mm_alpha(sub, fam, threshold=0.75, cached_feats=f_sub)
        assert s_full.dtype == np.int8 and s_full.flags["C_CONTIGUOUS"]
        assert set(np.unique(s_full)).issubset({-1, 0, 1})
        assert np.all(s_full[:120] == 0)
        np.testing.assert_array_equal(s_full, s_full_uncached)
        np.testing.assert_array_equal(s_sub, s_full[:cutoff], err_msg=f"Prefix mismatch in {fam} at t={cutoff}")


def test_zero_future_leakage_under_extreme_perturbation():
    bars = _make_bars(n=800, base_price=3000.0, seed=55)
    cutoff = 420
    pert = _slice_bars(bars, len(bars))
    pert.open[cutoff:] *= 5.0
    pert.high[cutoff:] *= 6.0
    pert.low[cutoff:] *= 0.2
    pert.close[cutoff:] *= 4.0
    pert.volume[cutoff:] *= 25.0

    f_orig = compute_institutional_mm_features(bars)
    f_pert = compute_institutional_mm_features(pert)
    for k in f_orig:
        np.testing.assert_array_equal(f_pert[k][:cutoff], f_orig[k][:cutoff])

    for fam in PHASE14_MM_FAMILIES:
        s_orig = compute_phase14_mm_alpha(bars, fam, threshold=0.75, cached_feats=f_orig)
        s_pert = compute_phase14_mm_alpha(pert, fam, threshold=0.75, cached_feats=f_pert)
        np.testing.assert_array_equal(s_pert[:cutoff], s_orig[:cutoff])


def test_nonzero_signals_for_all_6_families():
    bars = _make_bars(n=1400, base_price=2200.0, seed=77)
    feats = compute_institutional_mm_features(bars)
    for fam in PHASE14_MM_FAMILIES:
        sig = compute_phase14_mm_alpha(bars, fam, threshold=0.75, cached_feats=feats)
        n_nz = int(np.count_nonzero(sig))
        n_pos = int(np.sum(sig == 1))
        n_neg = int(np.sum(sig == -1))
        assert n_nz > 0, f"{fam} emitted zero signals on 1400-bar synthetic series"
        assert n_pos > 0 and n_neg > 0, f"{fam} emitted only one side: +{n_pos}/-{n_neg}"


def test_nan_inf_flat_zero_vol_and_short_safety():
    # Empty, short, zero-vol, flat-price
    for kwargs in (
        {"n": 0, "base_price": 2000.0},
        {"n": 40, "base_price": 2000.0},
        {"n": 350, "base_price": 2000.0, "zero_vol": True},
        {"n": 350, "base_price": 2000.0, "constant_px": True},
    ):
        b = _make_bars(**kwargs)
        feats = compute_institutional_mm_features(b)
        for k, arr in feats.items():
            assert len(arr) == len(b)
            assert np.all(np.isfinite(arr)), f"Non-finite in {k} for {kwargs}"
        for fam in PHASE14_MM_FAMILIES:
            sig = compute_phase14_mm_alpha(b, fam, threshold=1.0, cached_feats=feats)
            assert len(sig) == len(b)
            assert sig.dtype == np.int8
            assert set(np.unique(sig)).issubset({-1, 0, 1})
            if kwargs.get("constant_px"):
                assert int(np.count_nonzero(sig)) == 0, f"{fam} fired on constant price"

    # Inject NaN, +Inf, -Inf, negative prices, negative volume
    b_dirty = _make_bars(n=500, base_price=2000.0, seed=99)
    b_dirty.open[5] = np.nan
    b_dirty.high[150] = np.inf
    b_dirty.low[180] = -np.inf
    b_dirty.close[200] = np.nan
    b_dirty.close[250] = -100.0
    b_dirty.volume[220] = np.nan
    b_dirty.volume[260] = np.inf
    b_dirty.volume[270] = -50.0

    f_dirty = compute_institutional_mm_features(b_dirty)
    for k, arr in f_dirty.items():
        assert np.all(np.isfinite(arr)), f"Non-finite in {k} with NaN/Inf input"
    for fam in PHASE14_MM_FAMILIES:
        sig = compute_phase14_mm_alpha(b_dirty, fam, threshold=0.75, cached_feats=f_dirty)
        assert sig.dtype == np.int8
        assert set(np.unique(sig)).issubset({-1, 0, 1})

    # Verify prefix invariance still holds on dirty series
    cutoff = 300
    b_dirty_sub = _slice_bars(b_dirty, cutoff)
    f_dirty_sub = compute_institutional_mm_features(b_dirty_sub)
    for k in f_dirty:
        np.testing.assert_array_equal(f_dirty_sub[k], f_dirty[k][:cutoff])

    with pytest.raises(ValueError, match="Unknown Phase 14 MM family"):
        compute_phase14_mm_alpha(_make_bars(n=50), "nonexistent_family")
