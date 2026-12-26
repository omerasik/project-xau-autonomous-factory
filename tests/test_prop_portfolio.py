"""Unit tests for causal prop-firm portfolio simulator and rolling challenge engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.portfolio.prop_portfolio import (
    fit_inv_vol_weights_discovery,
    run_rolling_prop_challenge,
    select_uncorrelated_sleeves_discovery,
    simulate_prop_portfolio,
)


def test_uncorrelated_selection_and_weights():
    rng = np.random.default_rng(7)
    idx = np.arange(1000, dtype=np.int64)
    a = rng.normal(0.001, 0.01, size=1000)
    a_dup = a * 0.95 + rng.normal(0.0, 0.001, size=1000)  # corr > 0.98
    b = rng.normal(0.0008, 0.008, size=1000)
    df = pd.DataFrame({"XAU_1": a, "XAU_2": a_dup, "BTC_1": b}, index=idx)
    scores = {"XAU_1": 2.0, "XAU_2": 1.9, "BTC_1": 1.5}
    assets = {"XAU_1": "XAUUSD", "XAU_2": "XAUUSD", "BTC_1": "BTCUSDT"}
    sel = select_uncorrelated_sleeves_discovery(df, scores, assets, max_corr=0.35, max_sleeves=5, max_per_asset=2)
    assert sel == ["XAU_1", "BTC_1"], f"Expected correlated duplicate pruned, got {sel}"
    w = fit_inv_vol_weights_discovery(df, sel)
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert w["BTC_1"] > w["XAU_1"]  # lower vol gets higher inverse-vol weight


def test_no_fake_daily_loss_clipping_and_causal_pause():
    idx = np.arange(5, dtype=np.int64)
    df = pd.DataFrame({"S1": [0.01, -0.06, 0.02, 0.01, 0.01]}, index=idx)
    res = simulate_prop_portfolio(df, ["S1"], {"S1": 1.0}, risk_scale=1.0, pause_next_day_thresh=-0.03)
    # Day 1 (-6%) MUST NOT be clipped! Day 2 MUST be paused (0.0) causally!
    assert abs(res["daily_returns"][1] - (-0.06)) < 1e-12
    assert abs(res["daily_returns"][2] - 0.0) < 1e-12
    assert res["summary"]["days_lt_minus_5pct"] == 1
    assert res["paused_days"] == 1


def test_rolling_prop_challenge_rules():
    # Steady +1%/day easily passes Phase 1 (+10%) & Phase 2 (+5%)
    good = np.full(80, 0.01, dtype=np.float64)
    rg = run_rolling_prop_challenge(good, start_step_days=10)
    assert rg["n_challenges"] > 0
    assert rg["p1_pass_rate_pct"] == 100.0
    assert rg["p1_p2_pass_rate_pct"] == 100.0
    # Single -6% daily loss breaches immediately!
    bad = np.full(60, -0.06, dtype=np.float64)
    rb = run_rolling_prop_challenge(bad, start_step_days=10)
    assert rb["p1_pass_rate_pct"] == 0.0
    assert rb["fail_daily_dd_count"] == rb["n_challenges"]


def test_active_history_vol_and_overlap_corr_no_zero_bias():
    rng = np.random.default_rng(42)
    idx = np.arange(1000, dtype=np.int64)
    old_a = rng.normal(0.0, 0.01, size=1000)
    # Younger asset starts at day 500 with identical daily vol AND identical return stream to old_a
    young_dup = np.full(1000, np.nan, dtype=np.float64)
    young_dup[500:] = old_a[500:] * 0.96 + rng.normal(0.0, 0.001, size=500)
    young_ind = np.full(1000, np.nan, dtype=np.float64)
    young_ind[500:] = rng.normal(0.0, 0.01, size=500)
    df = pd.DataFrame({"OLD_1": old_a, "YNG_DUP": young_dup, "YNG_IND": young_ind}, index=idx)
    scores = {"OLD_1": 2.0, "YNG_DUP": 1.9, "YNG_IND": 1.5}
    assets = {"OLD_1": "XAUUSD", "YNG_DUP": "SPXUSD", "YNG_IND": "BTCUSDT"}
    sel = select_uncorrelated_sleeves_discovery(df, scores, assets, max_corr=0.35, max_sleeves=5, max_per_asset=2)
    # Overlap correlation (~0.99) MUST prune YNG_DUP even though days 0..499 are NaN
    assert sel == ["OLD_1", "YNG_IND"], f"Expected YNG_DUP pruned via overlap corr, got {sel}"
    w = fit_inv_vol_weights_discovery(df, sel)
    assert abs(sum(w.values()) - 1.0) < 1e-12
    # Equal active daily volatility -> nearly equal inverse-vol weights (no 0-fill inflation!)
    assert abs(w["OLD_1"] - w["YNG_IND"]) < 0.06, f"Expected near-equal weights, got {w}"

    # Verify causal active_start_days volatility boost stays capped and exact
    res_boost = simulate_prop_portfolio(
        df, sel, w, risk_scale=1.0, active_start_days={"OLD_1": 0, "YNG_IND": 500}, max_active_boost=1.6
    )
    assert res_boost["summary"]["n_days"] == 1000
    assert abs(res_boost["daily_returns"][600] - (old_a[600] * w["OLD_1"] + young_ind[600] * w["YNG_IND"])) < 1e-12

