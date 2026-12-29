"""Unit tests for Phase 12 recovery-aware engine, class risk cap, and fresh account evaluator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase12_engine import (
    _apply_class_risk_cap,
    _base_comp_dd_multiplier_p12,
    _comp_dd_multiplier_p12,
    evaluate_fresh_account_windows,
    simulate_phase12_recovery_champion_challenger,
)


def _make_synth_panel(n_days: int = 400, seed: int = 12) -> tuple[
    pd.DataFrame, list[tuple[int, list[str], dict[str, float]]], dict[str, int], dict[str, str]
]:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp("2021-06-01", tz="UTC")
    days = pd.date_range(start_ts, periods=n_days, freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    cols = ["S_MET", "S_FXM", "S_FXC", "S_IDX", "S_CRY", "S_CHAL"]
    classes = {
        "S_MET": "Metals",
        "S_FXM": "FX_Major",
        "S_FXC": "FX_Carry",
        "S_IDX": "US_Index",
        "S_CRY": "Crypto",
        "S_CHAL": "Energy",
    }
    data = {c: rng.normal(0.0008, 0.008, n_days) for c in cols}
    # Induce decay on S_MET mid-way so Arena can test swaps
    data["S_MET"][180:310] -= 0.004
    ddf = pd.DataFrame(data, index=dids)
    starts = {c: int(dids[0]) for c in cols}
    init_cols = ["S_MET", "S_FXM", "S_FXC", "S_IDX", "S_CRY"]
    w0 = {c: 1.0 / len(init_cols) for c in init_cols}
    sched = [(int(dids[0]), init_cols, w0)]
    return ddf, sched, starts, classes


def test_phase12_prefix_invariance():
    ddf, sched, starts, classes = _make_synth_panel(n_days=400, seed=1201)
    cut = 260
    reset_did = int(ddf.index[150])

    for rd in (None, reset_did):
        res_full = simulate_phase12_recovery_champion_challenger(
            ddf, sched, starts, macro_df_causal=None, sleeve_classes=classes,
            review_step_days=63, fresh_dd_reset_day_id=rd,
        )
        res_trunc = simulate_phase12_recovery_champion_challenger(
            ddf.iloc[:cut], sched, starts, macro_df_causal=None, sleeve_classes=classes,
            review_step_days=63, fresh_dd_reset_day_id=rd,
        )
        np.testing.assert_allclose(res_full["daily_returns"][:cut], res_trunc["daily_returns"], atol=1e-12)
        np.testing.assert_allclose(res_full["scales"][:cut], res_trunc["scales"], atol=1e-12)
        np.testing.assert_allclose(
            res_full["weight_history"].iloc[:cut].to_numpy(),
            res_trunc["weight_history"].to_numpy(),
            atol=1e-12,
        )


def test_phase12_zero_loss_clipping():
    ddf, sched, starts, classes = _make_synth_panel(n_days=220, seed=1202)
    # Inject a severe -0.09 single-day shock across all active sleeves
    ddf.iloc[100, :] = -0.09
    res = simulate_phase12_recovery_champion_challenger(
        ddf, sched, starts, macro_df_causal=None, sleeve_classes=classes,
        max_scale=1.0, target_ann_vol=0.50, pause_next_day_thresh=-0.03,
    )
    assert float(np.min(res["daily_returns"])) < -0.05


def test_phase12_class_risk_cap_waterfilling():
    w5 = np.array([0.60, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)
    cl5 = ["Metals", "FX_Major", "FX_Carry", "US_Index", "Crypto"]
    capped5 = _apply_class_risk_cap(w5, cl5, max_class_weight=0.32)
    assert abs(float(np.sum(capped5)) - 1.0) < 1e-12
    assert float(capped5[0]) <= 0.32 + 1e-12
    assert np.all(capped5[1:] > 0.10)

    # Fewer than 4 active classes -> unchanged
    w3 = np.array([0.70, 0.20, 0.10], dtype=np.float64)
    cl3 = ["Metals", "FX_Major", "Crypto"]
    capped3 = _apply_class_risk_cap(w3, cl3, max_class_weight=0.32)
    np.testing.assert_allclose(capped3, w3, atol=1e-12)


def test_phase12_recovery_unlock_behavior():
    base = _base_comp_dd_multiplier_p12(0.06)
    unlocked = _comp_dd_multiplier_p12(0.06, trailing_63d_ret=0.02, realized_vol_ratio=0.90, enable_recovery_unlock=True)
    assert unlocked > base + 0.10
    assert unlocked <= 0.82

    # Stays at base when trailing 63d return <= 0, vol ratio high, or DD > 0.082
    assert _comp_dd_multiplier_p12(0.06, trailing_63d_ret=0.0, realized_vol_ratio=0.90) == base
    assert _comp_dd_multiplier_p12(0.06, trailing_63d_ret=0.02, realized_vol_ratio=1.50) == base
    assert _comp_dd_multiplier_p12(0.09, trailing_63d_ret=0.05, realized_vol_ratio=0.80) == _base_comp_dd_multiplier_p12(0.09)


def test_evaluate_fresh_account_windows():
    ddf, sched, starts, classes = _make_synth_panel(n_days=1200, seed=1205)
    # Induce a drawdown before 2022-01-01 so cumulative path enters 2022 in DD
    ddf.iloc[150:210, :] -= 0.008
    out = evaluate_fresh_account_windows(
        ddf,
        sched,
        starts,
        macro_df_causal=None,
        sleeve_classes=classes,
        start_dates=("2022-01-01", "2024-01-01"),
        review_step_days=252,
    )
    assert "2022-01-01" in out and "2024-01-01" in out
    w22 = out["2022-01-01"]
    assert w22["fresh_account"]["n_days"] > 100
    assert "prop_challenge_static" in w22["fresh_account"]
    assert "prop_challenge_trailing" in w22["fresh_account"]
    assert w22["fresh_account"]["mean_scale"] >= w22["cumulative_dd_carried"]["mean_scale"] - 1e-6
