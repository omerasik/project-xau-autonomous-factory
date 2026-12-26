"""Strict future-perturbation causality test across ALL mathematical, technical, session, SL, and regime modules.

Perturbs the final 25% of bars drastically (x3.0 prices, shuffled volume) and asserts
that indices 0..cutoff-1 remain identical (bit-for-bit or NaN==NaN).
"""

from __future__ import annotations

import numpy as np
import pytest

from xau_factory.adaptive.regimes import (
    compute_bocpd_regimes,
    compute_composite_regimes,
    fit_and_filter_causal_hmm,
)
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.exits.stop_loss import SL_MODEL_NAMES, compute_sl_distance
from xau_factory.features.math_features import (
    bipower_jump_ratio,
    bocpd_changepoint_prob,
    causal_fft_features,
    causal_haar_wavelet_features,
    distribution_features,
    first_passage_prob_up,
    hurst_vr_and_er,
    kalman_2d_filter,
    microstructure_features,
    mutual_and_transfer_entropy,
    ornstein_uhlenbeck_features,
    path_geometry_and_nonlinear,
    permutation_entropy_m3,
    rolling_ols_residual_z,
    wasserstein_1d_rolling,
)
from xau_factory.features.tech_features import (
    adx_dmi,
    bollinger_bands,
    causal_ichimoku,
    causal_rsi_divergence,
    donchian,
    ema,
    engulfing_patterns,
    hma,
    macd,
    parabolic_sar,
    prior_day_pivots,
    session_vwap,
    sma,
    stochastic_kd,
    volume_zscore,
    wilder_atr,
    wilder_rsi,
    wma,
)
from xau_factory.sessions import compute_session_masks


def _make_pair(n: int = 800, cutoff: int = 600):
    rng = np.random.default_rng(12345)
    t0 = 1_609_459_200_000_000_000  # 2021-01-01
    ts = t0 + np.arange(n, dtype=np.int64) * 3600_000_000_000
    ret = rng.normal(0.0, 0.004, n)
    c1 = 1800.0 * np.exp(np.cumsum(ret))
    o1 = np.roll(c1, 1); o1[0] = 1800.0
    h1 = np.maximum(o1, c1) * (1.0 + np.abs(rng.normal(0, 0.002, n)))
    l1 = np.minimum(o1, c1) * (1.0 - np.abs(rng.normal(0, 0.002, n)))
    v1 = rng.uniform(10.0, 500.0, n)
    macro1 = 100.0 + np.cumsum(rng.normal(0, 0.2, n))

    # Perturb final 25% massively
    c2 = c1.copy(); o2 = o1.copy(); h2 = h1.copy(); l2 = l1.copy(); v2 = v1.copy(); macro2 = macro1.copy()
    c2[cutoff:] *= 2.7
    o2[cutoff:] *= 2.7
    h2[cutoff:] *= 3.2
    l2[cutoff:] *= 2.1
    v2[cutoff:] *= 15.0
    macro2[cutoff:] += 50.0

    b1 = resample_from_m1(ts, o1, h1, l1, c1, v1, "1H")
    b2 = resample_from_m1(ts, o2, h2, l2, c2, v2, "1H")
    return b1, b2, macro1, macro2, cutoff


def _eq(a: np.ndarray, b: np.ndarray, cutoff: int, name: str) -> None:
    np.testing.assert_allclose(a[:cutoff], b[:cutoff], rtol=0, atol=1e-12, equal_nan=True, err_msg=f"LOOKAHEAD in {name}!")


def test_all_math_features_strictly_causal():
    b1, b2, m1, m2, k = _make_pair()
    for name, fn in [
        ("ou_theta", lambda b: ornstein_uhlenbeck_features(b.close, 40)[0]),
        ("ou_hl", lambda b: ornstein_uhlenbeck_features(b.close, 40)[1]),
        ("ou_z", lambda b: ornstein_uhlenbeck_features(b.close, 40)[2]),
        ("bipower_jr", lambda b: bipower_jump_ratio(b.close, 24)),
        ("dist_skew", lambda b: distribution_features(b.close, 36)[0]),
        ("dist_kurt", lambda b: distribution_features(b.close, 36)[1]),
        ("dist_cfq", lambda b: distribution_features(b.close, 36)[2]),
        ("dist_ecdf", lambda b: distribution_features(b.close, 36)[3]),
        ("fft_low", lambda b: causal_fft_features(b.close, 48)[0]),
        ("fft_dom", lambda b: causal_fft_features(b.close, 48)[1]),
        ("wav_tr", lambda b: causal_haar_wavelet_features(b.close, 32)[0]),
        ("wav_noise", lambda b: causal_haar_wavelet_features(b.close, 32)[2]),
        ("hurst", lambda b: hurst_vr_and_er(b.close, 48)[0]),
        ("hfd", lambda b: hurst_vr_and_er(b.close, 48)[1]),
        ("er", lambda b: hurst_vr_and_er(b.close, 48)[2]),
        ("perm_ent", lambda b: permutation_entropy_m3(b.close, 36)),
        ("kalman_lvl", lambda b: kalman_2d_filter(b.close)[0]),
        ("kalman_vel", lambda b: kalman_2d_filter(b.close)[1]),
        ("kalman_iz", lambda b: kalman_2d_filter(b.close)[2]),
        ("kalman_std", lambda b: kalman_2d_filter(b.close)[3]),
        ("bocpd_cp", lambda b: bocpd_changepoint_prob(b.close, 0.02, 48)[0]),
        ("fpt_up", lambda b: first_passage_prob_up(b.close, 32, 2.0, 1.0)),
        ("curv", lambda b: path_geometry_and_nonlinear(b.close, 24)[0]),
        ("levy_area", lambda b: path_geometry_and_nonlinear(b.close, 24)[1]),
        ("rqa_rr", lambda b: path_geometry_and_nonlinear(b.close, 24)[2]),
        ("lyap", lambda b: path_geometry_and_nonlinear(b.close, 24)[3]),
        ("wasserstein", lambda b: wasserstein_1d_rolling(b.close, 16, 48)),
    ]:
        _eq(fn(b1), fn(b2), k, name)

    mi1, te1 = mutual_and_transfer_entropy(b1.close, m1, 40)
    mi2, te2 = mutual_and_transfer_entropy(b2.close, m2, 40)
    _eq(mi1, mi2, k, "mutual_info")
    _eq(te1, te2, k, "transfer_entropy")

    _eq(rolling_ols_residual_z(b1.close, m1, 40), rolling_ols_residual_z(b2.close, m2, 40), k, "ols_resid_z")

    ms1 = microstructure_features(b1.open, b1.high, b1.low, b1.close, 20)
    ms2 = microstructure_features(b2.open, b2.high, b2.low, b2.close, 20)
    for key in ms1:
        _eq(ms1[key], ms2[key], k, f"micro_{key}")


def test_all_tech_indicators_and_sessions_causal():
    b1, b2, _, _, k = _make_pair()
    for name, fn in [
        ("sma", lambda b: sma(b.close, 20)),
        ("ema", lambda b: ema(b.close, 20)),
        ("wma", lambda b: wma(b.close, 20)),
        ("hma", lambda b: hma(b.close, 20)),
        ("atr", lambda b: wilder_atr(b.high, b.low, b.close, 14)),
        ("rsi", lambda b: wilder_rsi(b.close, 14)),
        ("macd", lambda b: macd(b.close)[2]),
        ("adx", lambda b: adx_dmi(b.high, b.low, b.close, 14)[0]),
        ("donch_hh", lambda b: donchian(b.high, b.low, 20)[0]),
        ("donch_ll", lambda b: donchian(b.high, b.low, 20)[1]),
        ("stoch_k", lambda b: stochastic_kd(b.high, b.low, b.close)[0]),
        ("bb_pctb", lambda b: bollinger_bands(b.close, 20, 2.0)[1]),
        ("ichi_a", lambda b: causal_ichimoku(b.high, b.low)[2]),
        ("ichi_b", lambda b: causal_ichimoku(b.high, b.low)[3]),
        ("psar", lambda b: parabolic_sar(b.high, b.low)[0]),
        ("engulf", lambda b: engulfing_patterns(b.open, b.high, b.low, b.close).astype(float)),
        ("pivot_pp", lambda b: prior_day_pivots(b.high, b.low, b.close, b.day_id)[0]),
        ("vwap", lambda b: session_vwap(b.high, b.low, b.close, b.volume, b.day_id)),
        ("vol_z", lambda b: volume_zscore(b.volume, 24)),
    ]:
        _eq(fn(b1), fn(b2), k, name)

    r1 = wilder_rsi(b1.close, 14); r2 = wilder_rsi(b2.close, 14)
    _eq(causal_rsi_divergence(b1.close, r1, 15).astype(float), causal_rsi_divergence(b2.close, r2, 15).astype(float), k, "rsi_div")

    a1 = wilder_atr(b1.high, b1.low, b1.close, 14); a2 = wilder_atr(b2.high, b2.low, b2.close, 14)
    s1 = compute_session_masks(b1.open_ts_ns, b1.dow, b1.hour_utc, a1)
    s2 = compute_session_masks(b2.open_ts_ns, b2.dow, b2.hour_utc, a2)
    for sk in s1:
        _eq(s1[sk].astype(float), s2[sk].astype(float), k, f"session_{sk}")


def test_all_12_sl_models_and_regimes_causal():
    b1, b2, _, _, k = _make_pair()
    r1 = compute_composite_regimes(b1)
    r2 = compute_composite_regimes(b2)
    _eq(r1["regime_id"].astype(float), r2["regime_id"].astype(float), k, "composite_regime")

    h1, p1 = fit_and_filter_causal_hmm(b1, train_end_idx=400)
    h2, p2 = fit_and_filter_causal_hmm(b2, train_end_idx=400)
    _eq(h1.astype(float), h2.astype(float), k, "forward_hmm_state")
    _eq(p1[:, 0], p2[:, 0], k, "forward_hmm_prob0")

    bc1, bcp1 = compute_bocpd_regimes(b1)
    bc2, bcp2 = compute_bocpd_regimes(b2)
    _eq(bc1.astype(float), bc2.astype(float), k, "bocpd_regime")
    _eq(bcp1, bcp2, k, "bocpd_prob")

    for sl_name in SL_MODEL_NAMES:
        param = 0.80 if sl_name == "statistical_quantile" else (0.5 if sl_name == "fixed_pct" else (5.0 if sl_name == "fixed_usd" else 1.5))
        s1 = compute_sl_distance(b1, sl_name, param, regime_id=r1["regime_id"])
        s2 = compute_sl_distance(b2, sl_name, param, regime_id=r2["regime_id"])
        _eq(s1, s2, k, f"sl_{sl_name}")
