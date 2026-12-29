"""Unit tests for probabilistic 5-regime GARCH/BOCPD/HMM/Online-ML simplex engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.probabilistic_regimes import (
    PROB_REGIME_NAMES,
    CausalOnlineRegimeLearner,
    causal_garch11_filter,
    causal_mahalanobis_anomaly_score,
    compute_daily_portfolio_regime_simplex,
    compute_probabilistic_regime_simplex,
    regime_family_affinity_matrix,
)
from xau_factory.data.timeframes import BarData, resample_from_m1


def _make_bars(n: int = 800, seed: int = 23) -> BarData:
    rng = np.random.default_rng(seed)
    t0 = 1_514_764_800_000_000_000  # 2018-01-01 UTC
    ts = t0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000
    rets = rng.normal(0.0002, 0.004, n)
    rets[450:520] = rng.normal(-0.003, 0.025, 70)
    c = 1500.0 * np.exp(np.cumsum(rets))
    o = np.empty_like(c)
    o[0] = 1500.0
    o[1:] = c[:-1]
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.002, n)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.002, n)))
    v = rng.uniform(20.0, 500.0, n)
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


def _make_days(n: int = 320, start: str = "2018-01-01") -> np.ndarray:
    days = pd.date_range(start, periods=n, freq="D", tz="UTC")
    return (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)


def test_garch_and_mahalanobis_strict_prefix_invariance():
    rng = np.random.default_rng(7)
    r1 = rng.normal(0.0, 0.01, 500)
    r2 = r1.copy()
    cutoff = 300
    r2[cutoff:] = rng.normal(0.0, 0.12, 200)

    g1 = causal_garch11_filter(r1, train_end_idx=200)
    g2 = causal_garch11_filter(r2, train_end_idx=200)
    for k in ("cond_vol", "innov_z", "vol_of_vol_z"):
        assert np.all(np.isfinite(g1[k]))
        np.testing.assert_allclose(g1[k][:cutoff], g2[k][:cutoff], atol=1e-12)

    g_exp1 = causal_garch11_filter(r1, train_end_idx=None)
    g_exp2 = causal_garch11_filter(r2, train_end_idx=None)
    for k in ("cond_vol", "innov_z", "vol_of_vol_z"):
        np.testing.assert_allclose(g_exp1[k][:cutoff], g_exp2[k][:cutoff], atol=1e-12)

    x1 = rng.normal(0.0, 1.0, (350, 4))
    x2 = x1.copy()
    x2[200:] += 15.0
    m1 = causal_mahalanobis_anomaly_score(x1, window=64)
    m2 = causal_mahalanobis_anomaly_score(x2, window=64)
    np.testing.assert_allclose(m1[:200], m2[:200], atol=1e-12)
    assert np.mean(m2[200:220]) > np.mean(m1[200:220])


def test_online_regime_learner_prequential_and_convergence():
    rng = np.random.default_rng(99)
    n_per = 120
    centers = np.array([
        [3.0, 0.0, 0.0],
        [-3.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, -3.0, 0.0],
        [0.0, 0.0, 4.0],
    ])
    X = np.vstack([c + rng.normal(0.0, 0.35, (n_per, 3)) for c in centers])
    y = np.repeat(np.arange(5), n_per)
    perm = rng.permutation(len(y))
    X = X[perm]
    y = y[perm]

    learner = CausalOnlineRegimeLearner(n_regimes=5, feature_dim=3)
    probs = learner.fit_transform_prequential(X, y)
    assert probs.shape == (len(y), 5)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
    assert np.mean(np.argmax(probs[250:], axis=1) == y[250:]) > 0.70

    # Strict prefix invariance: future label change cannot affect past prediction
    y2 = y.copy()
    y2[200:] = (y2[200:] + 1) % 5
    p1 = CausalOnlineRegimeLearner(n_regimes=5, feature_dim=3).fit_transform_prequential(X, y)
    p2 = CausalOnlineRegimeLearner(n_regimes=5, feature_dim=3).fit_transform_prequential(X, y2)
    np.testing.assert_allclose(p1[:200], p2[:200], atol=1e-12)


def test_bar_regime_simplex_invariants_and_causality():
    assert set(PROB_REGIME_NAMES.keys()) == {0, 1, 2, 3, 4}
    bars = _make_bars(n=700, seed=55)
    cutoff = 420
    pert = _slice_bars(bars, len(bars))
    pert.open[cutoff:] *= 3.0
    pert.high[cutoff:] *= 3.5
    pert.low[cutoff:] *= 2.0
    pert.close[cutoff:] *= 3.0

    r1 = compute_probabilistic_regime_simplex(bars, train_end_idx=220)
    r2 = compute_probabilistic_regime_simplex(pert, train_end_idx=220)
    assert r1["probs"].shape == (700, 5)
    assert np.all(r1["probs"] >= 0.0)
    np.testing.assert_allclose(r1["probs"].sum(axis=1), 1.0, atol=1e-9)
    assert np.all((r1["entropy"] >= -1e-9) & (r1["entropy"] <= 1.0 + 1e-9))
    assert np.all((r1["crisis_throttle"] >= 0.0) & (r1["crisis_throttle"] <= 1.0))
    np.testing.assert_allclose(r1["probs"][:cutoff], r2["probs"][:cutoff], atol=1e-12)
    np.testing.assert_allclose(r1["crisis_throttle"][:cutoff], r2["crisis_throttle"][:cutoff], atol=1e-12)


def test_daily_portfolio_simplex_causality_and_crisis_kill_switch():
    rng = np.random.default_rng(123)
    n = 280
    t_cut = 180
    dids = _make_days(n)
    df1 = pd.DataFrame(
        {f"S{i}": rng.normal(0.0005, 0.006, n) for i in range(6)},
        index=dids,
    )
    df2 = df1.copy()
    df2.iloc[t_cut:, :] = -0.10

    m1 = pd.DataFrame({
        "available_ts_ns": dids * 86_400_000_000_000,
        "DTWEXBGS": np.full(n, 95.0),
        "DFII10": np.full(n, 0.5),
        "VIXCLS": np.full(n, 15.0),
    })
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 62.0

    s1 = compute_daily_portfolio_regime_simplex(df1, m1)
    s2 = compute_daily_portfolio_regime_simplex(df2, m2)

    assert s1["probs"].shape == (n, 5)
    np.testing.assert_allclose(s1["probs"].sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(s1["probs"][:t_cut], s2["probs"][:t_cut], atol=1e-12)
    np.testing.assert_allclose(s1["risk_throttle"][:t_cut], s2["risk_throttle"][:t_cut], atol=1e-12)
    # Crisis throttle must drop sharply after sustained shock + VIX 62
    assert np.min(s2["risk_throttle"][t_cut + 2 : t_cut + 15]) < 0.5
    assert np.max(s2["crisis_prob"][t_cut + 2 : t_cut + 15]) > 0.4


def test_affinities_and_empty_inputs():
    aff = regime_family_affinity_matrix()
    assert len(aff) == 7
    for k, vec in aff.items():
        assert vec.shape == (5,)
        assert np.all(vec >= 0.0)
        np.testing.assert_allclose(np.sum(vec), 1.0, atol=1e-9)
    assert np.argmax(aff["mean_reversion"]) == 2  # SIDEWAYS_RANGE
    assert aff["volatility_crisis"][3] + aff["volatility_crisis"][4] > 0.7

    empty_res = compute_daily_portfolio_regime_simplex(pd.DataFrame(), None)
    assert empty_res["probs"].shape == (0, 5)
    assert len(empty_res["risk_throttle"]) == 0

    tiny_g = causal_garch11_filter(np.zeros(0))
    assert len(tiny_g["cond_vol"]) == 0
    tiny_m = causal_mahalanobis_anomaly_score(np.zeros((0, 3)))
    assert len(tiny_m) == 0
