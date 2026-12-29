"""Strict causality and unit tests for the Adaptive Volatility Intelligence Engine."""

from __future__ import annotations

import numpy as np
import pytest

from xau_factory.data.ingest_fred import FRED_SERIES
from xau_factory.features.volatility_intelligence import (
    compute_volatility_intelligence,
    generate_iv_spike_fade_positions,
    generate_vol_squeeze_positions,
)


def _synthetic_ohlc_and_iv(n: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    # Generate mean-reverting IV (OU process) and heteroskedastic price
    iv = np.empty(n, dtype=np.float64)
    iv[0] = 16.0
    for i in range(1, n):
        shock = rng.normal(0.0, 1.2)
        if i in (180, 340):
            shock += 10.0  # Volatility spike
        iv[i] = max(8.0, min(60.0, iv[i - 1] + 0.08 * (16.0 - iv[i - 1]) + shock))

    close = np.empty(n, dtype=np.float64)
    open_ = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)
    low = np.empty(n, dtype=np.float64)
    close[0] = 1800.0
    open_[0] = 1800.0
    high[0] = 1810.0
    low[0] = 1790.0
    for i in range(1, n):
        daily_sig = (iv[i - 1] / 100.0) / np.sqrt(252.0)
        ret = rng.normal(0.0002, daily_sig)
        open_[i] = close[i - 1]
        close[i] = close[i - 1] * np.exp(ret)
        span = abs(close[i] - open_[i]) + close[i] * daily_sig * rng.uniform(0.2, 1.0)
        high[i] = max(open_[i], close[i]) + 0.5 * span
        low[i] = min(open_[i], close[i]) - 0.5 * span
    return open_, high, low, close, iv


def test_gvzcls_registered_in_fred_series():
    assert "GVZCLS" in FRED_SERIES
    assert "GVZ" in FRED_SERIES["GVZCLS"]


def test_compute_volatility_intelligence_prefix_invariance():
    o, h, l, c, iv = _synthetic_ohlc_and_iv(420, seed=7)
    full = compute_volatility_intelligence(o, h, l, c, iv_pct_points=iv)
    for t in (60, 150, 260, 380):
        pref = compute_volatility_intelligence(o[:t], h[:t], l[:t], c[:t], iv_pct_points=iv[:t])
        for key in full:
            a = full[key][:t]
            b = pref[key]
            np.testing.assert_array_equal(a, b, err_msg=f"Lookahead leakage in {key} at t={t}")


def test_positions_prefix_invariance():
    o, h, l, c, iv = _synthetic_ohlc_and_iv(450, seed=11)
    vi_full = compute_volatility_intelligence(o, h, l, c, iv_pct_points=iv)
    sq_full = generate_vol_squeeze_positions(c, vi_full)
    fade_full = generate_iv_spike_fade_positions(c, vi_full)

    for t in (120, 240, 360):
        vi_p = compute_volatility_intelligence(o[:t], h[:t], l[:t], c[:t], iv_pct_points=iv[:t])
        sq_p = generate_vol_squeeze_positions(c[:t], vi_p)
        fade_p = generate_iv_spike_fade_positions(c[:t], vi_p)
        np.testing.assert_array_equal(sq_full[:t], sq_p, err_msg=f"Squeeze leakage at t={t}")
        np.testing.assert_array_equal(fade_full[:t], fade_p, err_msg=f"Fade leakage at t={t}")


def test_fallback_without_iv_handles_gracefully():
    o, h, l, c, _ = _synthetic_ohlc_and_iv(300, seed=3)
    vi = compute_volatility_intelligence(o, h, l, c, iv_pct_points=None)
    assert np.all(np.isnan(vi["iv"]))
    assert np.all(np.isnan(vi["vrp"]))
    assert np.any(np.isfinite(vi["rv_20"]))
    assert np.any(np.isfinite(vi["expected_move_1d"]))
    assert np.all((vi["vol_target_scale"] >= 0.25) & (vi["vol_target_scale"] <= 1.50))


def test_iv_rank_and_percentile_bounds():
    o, h, l, c, iv = _synthetic_ohlc_and_iv(360, seed=21)
    vi = compute_volatility_intelligence(o, h, l, c, iv_pct_points=iv)
    r = vi["iv_rank"][np.isfinite(vi["iv_rank"])]
    p = vi["iv_pct"][np.isfinite(vi["iv_pct"])]
    assert len(r) > 50 and len(p) > 50
    assert np.all((r >= 0.0) & (r <= 1.0))
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_compute_vol_intelligence_alpha_prefix_invariance():
    from types import SimpleNamespace
    from xau_factory.features.volatility_intelligence import (
        VOL_INTEL_ALPHA_FAMILIES,
        compute_vol_intelligence_alpha,
    )

    o, h, l, c, iv = _synthetic_ohlc_and_iv(380, seed=33)
    bars_full = SimpleNamespace(open=o, high=h, low=l, close=c)
    for fam in VOL_INTEL_ALPHA_FAMILIES:
        sig_f, le_f, se_f = compute_vol_intelligence_alpha(bars_full, fam, threshold=1.0, iv_pct_points=iv)
        assert sig_f.dtype == np.int8
        assert set(np.unique(sig_f)).issubset({-1, 0, 1})
        for t in (120, 260):
            bars_p = SimpleNamespace(open=o[:t], high=h[:t], low=l[:t], close=c[:t])
            sig_p, le_p, se_p = compute_vol_intelligence_alpha(bars_p, fam, threshold=1.0, iv_pct_points=iv[:t])
            np.testing.assert_array_equal(sig_f[:t], sig_p, err_msg=f"Alpha leakage in {fam} at t={t}")
            np.testing.assert_array_equal(le_f[:t], le_p, err_msg=f"Long entry leakage in {fam} at t={t}")
            np.testing.assert_array_equal(se_f[:t], se_p, err_msg=f"Short entry leakage in {fam} at t={t}")

