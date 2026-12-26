"""Unit tests for Phase 6 strictly causal Self-Healing Meta-Brain & covariance vol routers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase6_meta_brain import (
    simulate_causal_cov_voltarget_exp3,
    simulate_causal_moe_brain_blend,
    simulate_causal_regime_sharpe_rp,
    simulate_causal_self_healing_meta_brain,
)


def _make_days(n: int = 320, start: str = "2016-01-01") -> np.ndarray:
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


def _make_correlated_pair(
    n: int,
    rho: float,
    mu: float = 0.0018,
    sigma: float = 0.006,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two series with exact sample mean `mu`, sample std `sigma`, and sample correlation `rho`."""
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    z1 = z1 - np.mean(z1)
    z1 = z1 / np.std(z1, ddof=1)
    # Orthogonalize z2 against z1
    z2 = z2 - np.dot(z2, z1) / np.dot(z1, z1) * z1
    z2 = z2 - np.mean(z2)
    z2 = z2 / np.std(z2, ddof=1)

    x1 = mu + sigma * z1
    x2 = mu + sigma * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho * rho)) * z2)
    return x1, x2


def test_phase6_all_4_routers_exact_prefix_invariance():
    rng = np.random.default_rng(42)
    n = 300
    t_cut = 180
    dids = _make_days(n)
    cols = ["S_FX", "S_MET", "S_IDX", "S_CRY"]
    starts = {"S_FX": int(dids[0]), "S_MET": int(dids[0]), "S_IDX": int(dids[15]), "S_CRY": int(dids[40])}
    w0 = {c: 0.25 for c in cols}
    s_cls = {"S_FX": "FX_Major", "S_MET": "Metals", "S_IDX": "US_Index", "S_CRY": "Crypto"}

    df1 = pd.DataFrame({c: rng.normal(0.0008, 0.008, n) for c in cols}, index=dids)
    df2 = df1.copy()
    df2.iloc[t_cut:, 0] = -0.22
    df2.iloc[t_cut:, 1] = 0.25
    df2.iloc[t_cut:, 2] = -0.18
    df2.iloc[t_cut:, 3] = 0.30

    m1 = _make_macro(dids, vix_val=16.0)
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 60.0
    m2.loc[t_cut:, "DTWEXBGS"] = 140.0
    m2.loc[t_cut:, "DFII10"] = 4.0

    # 1. Flagship self-healing meta-brain
    mb1 = simulate_causal_self_healing_meta_brain(df1, cols, starts, w0, m1, s_cls)
    mb2 = simulate_causal_self_healing_meta_brain(df2, cols, starts, w0, m2, s_cls)
    assert np.allclose(mb1["daily_returns"][:t_cut], mb2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(mb1["scales"][:t_cut], mb2["scales"][:t_cut], atol=1e-12)
    assert np.allclose(mb1["cash_share_history"][:t_cut], mb2["cash_share_history"][:t_cut], atol=1e-12)
    assert np.allclose(mb1["weight_history"].to_numpy()[:t_cut], mb2["weight_history"].to_numpy()[:t_cut], atol=1e-12)
    assert mb1["macro_regime_history"][:t_cut] == mb2["macro_regime_history"][:t_cut]

    # 2. Covariance vol-targeted EXP3
    ex1 = simulate_causal_cov_voltarget_exp3(df1, cols, starts, w0, m1, s_cls)
    ex2 = simulate_causal_cov_voltarget_exp3(df2, cols, starts, w0, m2, s_cls)
    assert np.allclose(ex1["daily_returns"][:t_cut], ex2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(ex1["scales"][:t_cut], ex2["scales"][:t_cut], atol=1e-12)
    assert np.allclose(ex1["weight_history"].to_numpy()[:t_cut], ex2["weight_history"].to_numpy()[:t_cut], atol=1e-12)
    assert ex1["macro_regime_history"][:t_cut] == ex2["macro_regime_history"][:t_cut]

    # 3. Regime Sharpe Risk Parity
    rp1 = simulate_causal_regime_sharpe_rp(df1, cols, starts, w0, m1, s_cls)
    rp2 = simulate_causal_regime_sharpe_rp(df2, cols, starts, w0, m2, s_cls)
    assert np.allclose(rp1["daily_returns"][:t_cut], rp2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(rp1["scales"][:t_cut], rp2["scales"][:t_cut], atol=1e-12)
    assert np.allclose(rp1["cash_share_history"][:t_cut], rp2["cash_share_history"][:t_cut], atol=1e-12)
    assert np.allclose(rp1["weight_history"].to_numpy()[:t_cut], rp2["weight_history"].to_numpy()[:t_cut], atol=1e-12)
    assert rp1["macro_regime_history"][:t_cut] == rp2["macro_regime_history"][:t_cut]

    # 4. MoE / Brain Blend
    bl1 = simulate_causal_moe_brain_blend(mb1, ex1, w_a=0.50)
    bl2 = simulate_causal_moe_brain_blend(mb2, ex2, w_a=0.50)
    assert np.allclose(bl1["daily_returns"][:t_cut], bl2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(bl1["daily_returns"], 0.5 * mb1["daily_returns"] + 0.5 * ex1["daily_returns"], atol=1e-12)


def test_phase6_genuine_cash_hibernation_and_recovery():
    rng = np.random.default_rng(11)
    n = 240
    dids = _make_days(n)
    cols = ["A", "B", "C"]
    starts = {c: int(dids[0]) for c in cols}
    w0 = {c: 1.0 / 3.0 for c in cols}
    s_cls = {"A": "FX_Major", "B": "Metals", "C": "Energy"}
    macro = _make_macro(dids, vix_val=16.0)

    # Warm-up healthy (0..25), sustained bleeding (25..135), strong recovery (135..240)
    data = {}
    for c in cols:
        r = np.empty(n, dtype=np.float64)
        r[:25] = rng.normal(0.0015, 0.003, 25)
        r[25:135] = rng.normal(-0.0035, 0.004, 110)
        r[135:] = rng.normal(0.0040, 0.003, n - 135)
        data[c] = r
    df = pd.DataFrame(data, index=dids)

    mb = simulate_causal_self_healing_meta_brain(df, cols, starts, w0, macro, s_cls)
    rp = simulate_causal_regime_sharpe_rp(df, cols, starts, w0, macro, s_cls)

    for name, res in (("meta_brain", mb), ("regime_sharpe_rp", rp)):
        assert res["summary"]["mean_cash_share_pct"] > 20.0, f"{name} did not enter genuine Cash mode"
        assert res["summary"]["max_cash_share_pct"] == 100.0, f"{name} failed to reach 100% Cash when all bled"
        assert res["summary"]["hibernated_sleeve_days"] > 0
        # During peak bleed (days 75..125), strategy stands completely flat in Cash
        assert np.allclose(res["cash_share_history"][75:125], 1.0, atol=1e-12)
        assert np.allclose(res["daily_returns"][75:125], 0.0, atol=1e-12)
        # Automatic recovery once shadow returns turn strongly positive (last 30 days)
        assert np.mean(res["cash_share_history"][-30:]) < 0.25, f"{name} failed to recover from Cash hibernation"
        assert np.any(res["daily_returns"][-30:] != 0.0)


def test_phase6_cash_hibernation_does_not_relever_survivor():
    rng = np.random.default_rng(19)
    n = 120
    dids = _make_days(n)
    cols = ["GOOD", "BAD"]
    starts = {c: int(dids[0]) for c in cols}
    w0 = {"GOOD": 0.5, "BAD": 0.5}
    s_cls = {"GOOD": "FX_Major", "BAD": "Crypto"}
    macro = _make_macro(dids, vix_val=16.0)

    good = rng.normal(0.0020, 0.006, n)
    df_all_good = pd.DataFrame({"GOOD": good, "BAD": rng.normal(0.0020, 0.006, n)}, index=dids)
    df_one_bad = pd.DataFrame({"GOOD": good, "BAD": rng.normal(-0.0050, 0.005, n)}, index=dids)

    mb_one = simulate_causal_self_healing_meta_brain(df_one_bad, cols, starts, w0, macro, s_cls)
    # Once BAD hibernates, GOOD keeps its ~50% (or capped) weight rather than levering to 100% + max_scale
    assert np.mean(mb_one["cash_share_history"][60:]) > 0.15
    assert np.mean(mb_one["weight_history"]["BAD"].to_numpy()[60:]) == 0.0
    # Verify single-sleeve standalone wouldn't have lower exposure than half-cash hibernated state
    mb_solo = simulate_causal_self_healing_meta_brain(df_one_bad[["GOOD"]], ["GOOD"], {"GOOD": starts["GOOD"]}, {"GOOD": 1.0}, macro, {"GOOD": "FX_Major"})
    assert np.mean(mb_one["scales"][60:]) < np.mean(mb_solo["scales"][60:])
    # Sanity check: all-good has lower cash share than one-bad
    mb_good = simulate_causal_self_healing_meta_brain(df_all_good, cols, starts, w0, macro, s_cls)
    assert np.mean(mb_good["cash_share_history"][60:]) < np.mean(mb_one["cash_share_history"][60:])


def test_phase6_zero_daily_loss_clipping_and_next_day_pause():
    rng = np.random.default_rng(77)
    n = 160
    t_cut = 100
    dids = _make_days(n)
    cols = ["X1", "X2"]
    starts = {"X1": int(dids[0]), "X2": int(dids[0])}
    w0 = {"X1": 0.5, "X2": 0.5}
    s_cls = {"X1": "FX_Major", "X2": "Metals"}
    macro = _make_macro(dids, vix_val=16.0)

    df_crash = pd.DataFrame(
        {
            "X1": rng.normal(0.0020, 0.006, n),
            "X2": rng.normal(0.0020, 0.006, n),
        },
        index=dids,
    )
    df_crash.iloc[t_cut, :] = -0.15

    for fn in (
        simulate_causal_self_healing_meta_brain,
        simulate_causal_cov_voltarget_exp3,
        simulate_causal_regime_sharpe_rp,
    ):
        res = fn(df_crash, cols, starts, w0, macro, s_cls, pause_next_day_thresh=-0.03)
        assert res["daily_returns"][t_cut] < -0.05, f"{fn.__name__} artificially clipped crash day"
        assert res["daily_returns"][t_cut + 1] == 0.0, f"{fn.__name__} failed causal next-day pause"
        assert res["summary"]["paused_days"] >= 1


def test_phase6_covariance_spike_reduces_effective_scale():
    n = 140
    dids = _make_days(n)
    cols = ["S1", "S2"]
    starts = {"S1": int(dids[0]), "S2": int(dids[0])}
    w0 = {"S1": 0.5, "S2": 0.5}
    s_cls = {"S1": "FX_Major", "S2": "Metals"}
    macro = _make_macro(dids, vix_val=16.0)

    # Identical marginal mean & std, only pairwise correlation changes: -0.60 vs +0.95
    a_neg, b_neg = _make_correlated_pair(n, rho=-0.60, mu=0.0022, sigma=0.006, seed=101)
    a_pos, b_pos = _make_correlated_pair(n, rho=0.95, mu=0.0022, sigma=0.006, seed=101)

    df_neg = pd.DataFrame({"S1": a_neg, "S2": b_neg}, index=dids)
    df_pos = pd.DataFrame({"S1": a_pos, "S2": b_pos}, index=dids)

    # Also test in-series regime switch from rho=-0.60 (days 0..79) to rho=+0.95 (days 80..139)
    a_sw = np.concatenate([a_neg[:80], a_pos[80:]])
    b_sw = np.concatenate([b_neg[:80], b_pos[80:]])
    # Re-match marginal std across the switch block so vol stays ~0.006
    df_sw = pd.DataFrame({"S1": a_sw, "S2": b_sw}, index=dids)

    t_check = 105
    for fn in (
        simulate_causal_self_healing_meta_brain,
        simulate_causal_cov_voltarget_exp3,
        simulate_causal_regime_sharpe_rp,
    ):
        r_neg = fn(df_neg, cols, starts, w0, macro, s_cls, target_ann_vol=0.21, max_scale=5.2)
        r_pos = fn(df_pos, cols, starts, w0, macro, s_cls, target_ann_vol=0.21, max_scale=5.2)
        assert r_pos["scales"][t_check] < r_neg["scales"][t_check], (
            f"{fn.__name__} did not reduce scale when correlation jumped to +0.95"
        )
        assert np.mean(r_pos["scales"][60:120]) < np.mean(r_neg["scales"][60:120])

        r_sw = fn(df_sw, cols, starts, w0, macro, s_cls, target_ann_vol=0.21, max_scale=5.2)
        assert r_sw["scales"][110] < r_sw["scales"][75], (
            f"{fn.__name__} did not reduce scale after in-series correlation spike"
        )


def test_phase6_empty_and_single_sleeve_edge_cases():
    empty_df = pd.DataFrame()
    for fn in (
        simulate_causal_self_healing_meta_brain,
        simulate_causal_cov_voltarget_exp3,
        simulate_causal_regime_sharpe_rp,
    ):
        out = fn(empty_df, [], {}, {}, None, {})
        assert len(out["daily_returns"]) == 0
        assert out["summary"] == {}

    dids = _make_days(60)
    rng = np.random.default_rng(5)
    df1 = pd.DataFrame({"ONLY": rng.normal(0.002, 0.005, 60)}, index=dids)
    for fn in (
        simulate_causal_self_healing_meta_brain,
        simulate_causal_cov_voltarget_exp3,
        simulate_causal_regime_sharpe_rp,
    ):
        out = fn(df1, ["ONLY"], {"ONLY": int(dids[0])}, {"ONLY": 1.0}, None, {"ONLY": "Metals"})
        assert len(out["daily_returns"]) == 60
        assert np.all(np.isfinite(out["daily_returns"]))
        assert np.all(np.isfinite(out["scales"]))

    empty_blend = simulate_causal_moe_brain_blend(
        {"day_ids": np.zeros(0, dtype=np.int64), "daily_returns": np.zeros(0, dtype=np.float64)},
        {"day_ids": np.zeros(0, dtype=np.int64), "daily_returns": np.zeros(0, dtype=np.float64)},
    )
    assert len(empty_blend["daily_returns"]) == 0
