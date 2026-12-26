"""Unit tests for Phase 7 Nested Walk-Forward & Compounding-DD Hard-Truth Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase7_wfo_engine import (
    _comp_dd_multiplier,
    compute_compounding_dd_metrics,
    select_causal_wfo_roster,
    simulate_causal_comp_dd_cov_exp3,
    simulate_causal_wfo_cov_exp3,
    simulate_causal_wfo_hybrid_ensemble,
    simulate_causal_wfo_soft_bandit_cash,
)


def _make_days(n: int = 360, start: str = "2018-01-01") -> np.ndarray:
    days = pd.date_range(start, periods=n, freq="D", tz="UTC")
    return (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)


def _make_macro(dids: np.ndarray, vix_val: float = 16.0) -> pd.DataFrame:
    n = len(dids)
    return pd.DataFrame(
        {
            "available_ts_ns": dids * 86_400_000_000_000,
            "DTWEXBGS": np.linspace(92.0, 100.0, n),
            "DFII10": np.linspace(0.4, 1.1, n),
            "VIXCLS": np.full(n, vix_val, dtype=np.float64),
        }
    )


def test_phase7_all_4_routers_exact_prefix_invariance_across_wfo_switch():
    rng = np.random.default_rng(123)
    n = 320
    switch_idx = 140
    t_cut = 180
    dids = _make_days(n)
    cols = ["S_FX", "S_MET", "S_IDX", "S_CRY", "S_ENE"]
    starts = {c: int(dids[0]) for c in cols}
    s_cls = {"S_FX": "FX_Major", "S_MET": "Metals", "S_IDX": "US_Index", "S_CRY": "Crypto", "S_ENE": "Energy"}

    sched = [
        (int(dids[0]), ["S_FX", "S_MET", "S_IDX"], {"S_FX": 0.34, "S_MET": 0.33, "S_IDX": 0.33}),
        (int(dids[switch_idx]), ["S_MET", "S_IDX", "S_CRY", "S_ENE"], {"S_MET": 0.25, "S_IDX": 0.25, "S_CRY": 0.25, "S_ENE": 0.25}),
    ]

    df1 = pd.DataFrame({c: rng.normal(0.0008, 0.007, n) for c in cols}, index=dids)
    df2 = df1.copy()
    df2.iloc[t_cut:, :] = rng.normal(-0.08, 0.05, (n - t_cut, len(cols)))
    m1 = _make_macro(dids, 16.0)
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 55.0

    # 1. WFO Cov-EXP3
    r1 = simulate_causal_wfo_cov_exp3(df1, sched, starts, m1, s_cls)
    r2 = simulate_causal_wfo_cov_exp3(df2, sched, starts, m2, s_cls)
    assert r1["roster_switches"] == 1
    assert np.allclose(r1["daily_returns"][:t_cut], r2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(r1["scales"][:t_cut], r2["scales"][:t_cut], atol=1e-12)
    assert np.allclose(r1["weight_history"].to_numpy()[:t_cut], r2["weight_history"].to_numpy()[:t_cut], atol=1e-12)
    assert "max_dd_pct_compounding" in r1["summary"] and "worst_180d_dd_pct_comp" in r1["summary"]

    # 2. WFO Soft-Bandit Cash
    b1 = simulate_causal_wfo_soft_bandit_cash(df1, sched, starts, m1, s_cls)
    b2 = simulate_causal_wfo_soft_bandit_cash(df2, sched, starts, m2, s_cls)
    assert b1["roster_switches"] == 1
    assert np.allclose(b1["daily_returns"][:t_cut], b2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(b1["cash_share_history"][:t_cut], b2["cash_share_history"][:t_cut], atol=1e-12)
    assert np.allclose(b1["weight_history"].to_numpy()[:t_cut], b2["weight_history"].to_numpy()[:t_cut], atol=1e-12)

    # 3. Frozen ablation control
    f1 = simulate_causal_comp_dd_cov_exp3(df1, sched[0][1], sched[0][2], starts, m1, s_cls)
    f2 = simulate_causal_comp_dd_cov_exp3(df2, sched[0][1], sched[0][2], starts, m2, s_cls)
    assert f1["roster_switches"] == 0
    assert np.allclose(f1["daily_returns"][:t_cut], f2["daily_returns"][:t_cut], atol=1e-12)

    # 4. Hybrid blend
    h1 = simulate_causal_wfo_hybrid_ensemble(r1, b1, w_a=0.65)
    h2 = simulate_causal_wfo_hybrid_ensemble(r2, b2, w_a=0.65)
    assert np.allclose(h1["daily_returns"][:t_cut], h2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(h1["daily_returns"], 0.65 * r1["daily_returns"] + 0.35 * b1["daily_returns"], atol=1e-12)


def test_phase7_compounding_dd_scale_invariance():
    # Direct unit checks on brake curve
    assert _comp_dd_multiplier(0.01) == 1.0
    assert np.isclose(_comp_dd_multiplier(0.055), 0.35)
    assert _comp_dd_multiplier(0.06) < 0.35
    assert _comp_dd_multiplier(0.10) == 0.15

    # End-to-end scale invariance: grow eq_fixed past +400R, then inject -6% compounding drop
    n = 420
    dids = _make_days(n)
    cols = ["A", "B"]
    starts = {"A": int(dids[0]), "B": int(dids[0])}
    w0 = {"A": 0.5, "B": 0.5}
    s_cls = {"A": "FX_Major", "B": "Metals"}
    macro = _make_macro(dids, 16.0)
    rng = np.random.default_rng(7)
    base = np.full((n, 2), 0.015, dtype=np.float64) + rng.normal(0.0, 0.002, (n, 2))
    # Inject a -6.5% daily shock on day 350 AFTER massive growth (eq_fixed >> 5.0!)
    base[350, :] = -0.065
    df = pd.DataFrame(base, index=dids, columns=cols)

    # Disable next-day pause so we directly inspect the active scale throttle on day 351
    res = simulate_causal_comp_dd_cov_exp3(
        df, cols, w0, starts, macro, s_cls,
        target_ann_vol=0.24, max_scale=1.0, pause_next_day_thresh=None,
    )
    eq_fixed_350 = float(res["equity_fixed"][350] / 100_000.0)
    assert eq_fixed_350 > 4.0, f"Expected massive fixed equity growth, got {eq_fixed_350}"
    assert res["daily_returns"][350] <= -0.05
    # Multiplicative DD >= 5.5% MUST slash scale sharply (< 0.40), unlike additive DD (~1.3% -> 1.0)!
    assert res["scales"][351] < 0.40, f"Compounding DD brake failed to engage: scale={res['scales'][351]}"

    # Metric helper check: 1 - (0.90 * 1.02 * 0.95) = 0.1279 (12.79%)
    dd_m = compute_compounding_dd_metrics(np.array([0.5, -0.10, 0.02, -0.05]))
    assert np.isclose(dd_m["max_dd_pct_compounding"], 12.79, atol=0.01)
    assert np.isclose(dd_m["worst_180d_dd_pct_comp"], 12.79, atol=0.01)


def test_phase7_zero_daily_loss_clipping_and_next_day_pause():
    rng = np.random.default_rng(99)
    n = 160
    t_cut = 100
    dids = _make_days(n)
    cols = ["X1", "X2"]
    starts = {"X1": int(dids[0]), "X2": int(dids[0])}
    w0 = {"X1": 0.5, "X2": 0.5}
    s_cls = {"X1": "FX_Major", "X2": "Metals"}
    macro = _make_macro(dids, 16.0)
    sched = [(int(dids[0]), cols, w0)]

    df = pd.DataFrame({"X1": rng.normal(0.0018, 0.006, n), "X2": rng.normal(0.0018, 0.006, n)}, index=dids)
    df.iloc[t_cut, :] = -0.15

    for fn in (simulate_causal_wfo_cov_exp3, simulate_causal_wfo_soft_bandit_cash):
        res = fn(df, sched, starts, macro, s_cls, pause_next_day_thresh=-0.03)
        assert res["daily_returns"][t_cut] < -0.05
        assert res["daily_returns"][t_cut + 1] == 0.0


def test_phase7_select_causal_wfo_roster_invariance():
    rng = np.random.default_rng(2026)
    dids = _make_days(1500, start="2016-01-01")
    cutoff_day = int(dids[1095])  # ~3 years in
    cutoff_ts = cutoff_day * 86_400_000_000_000 + 86_399_000_000_000

    syms = ["XAUUSD", "EURUSD", "SPXUSD", "BCOUSD", "BTCUSDT", "USDJPY"]
    classes = {"XAUUSD": "Metals", "EURUSD": "FX_Major", "SPXUSD": "US_Index", "BCOUSD": "Energy", "BTCUSDT": "Crypto", "USDJPY": "FX_Carry"}
    cols = [f"{s}_s1" for s in syms]
    s_assets = {f"{s}_s1": s for s in syms}
    s_classes = {f"{s}_s1": classes[s] for s in syms}
    starts = {c: int(dids[0]) for c in cols}

    df1 = pd.DataFrame({c: rng.normal(0.0012, 0.008, len(dids)) for c in cols}, index=dids)
    df2 = df1.copy()
    # Wildly corrupt ALL future returns strictly after cutoff_day
    df2.loc[df2.index > cutoff_day, :] = -0.25

    t1x_1, t15_1 = {}, {}
    t1x_2, t15_2 = {}, {}
    for c in cols:
        pre_trades = [(int(dids[30 + k * 20]) * 86_400_000_000_000, 2017, 1 if k % 2 == 0 else -1, 0.8) for k in range(30)]
        post_bad = [(int(dids[1200 + k * 5]) * 86_400_000_000_000, 2019, 1, -5.0) for k in range(20)]
        t1x_1[c] = pre_trades
        t1x_2[c] = pre_trades + post_bad
        t15_1[c] = [(t[0], 0.5) for t in pre_trades]
        t15_2[c] = [(t[0], 0.5) for t in pre_trades] + [(t[0], -5.0) for t in post_bad]

    sel1, w1, a1 = select_causal_wfo_roster(df1, t1x_1, t15_1, s_assets, s_classes, starts, cutoff_day, cutoff_ts, max_corr=0.95)
    sel2, w2, a2 = select_causal_wfo_roster(df2, t1x_2, t15_2, s_assets, s_classes, starts, cutoff_day, cutoff_ts, max_corr=0.95)
    assert len(sel1) >= 2
    assert sel1 == sel2
    assert all(np.isclose(w1[k], w2[k], atol=1e-12) for k in sel1)
    assert a1["pbo_long"] == a2["pbo_long"]


def test_phase7_soft_bandit_hibernation_and_recovery():
    rng = np.random.default_rng(51)
    n = 340
    dids = _make_days(n)
    cols = ["A", "B"]
    starts = {"A": int(dids[0]), "B": int(dids[0])}
    w0 = {"A": 0.5, "B": 0.5}
    s_cls = {"A": "FX_Major", "B": "Metals"}
    macro = _make_macro(dids, 16.0)
    sched = [(int(dids[0]), cols, w0)]

    # Healthy warm-up (0..30), sustained deep bleed (30..200), strong recovery (200..340)
    data = {}
    for c in cols:
        r = np.empty(n, dtype=np.float64)
        r[:30] = rng.normal(0.0020, 0.003, 30)
        r[30:200] = rng.normal(-0.0040, 0.004, 170)
        r[200:] = rng.normal(0.0050, 0.003, n - 200)
        data[c] = r
    df = pd.DataFrame(data, index=dids)

    res = simulate_causal_wfo_soft_bandit_cash(df, sched, starts, macro, s_cls)
    assert res["summary"]["hibernated_sleeve_days"] > 0
    assert res["summary"]["max_cash_share_pct"] == 100.0
    assert np.allclose(res["cash_share_history"][120:180], 1.0, atol=1e-12)
    assert np.mean(res["cash_share_history"][-30:]) < 0.25
