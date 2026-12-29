"""Unit tests for Phase 11 institutional metrics, governance, causality, and Champion-Challenger Arena."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xau_factory.adaptive.phase11_engine import (
    CADENCE_OPERATING_MODEL,
    ChampionChallengerGovernance,
    REQUIRED_LIVE_GATES,
    _comp_dd_multiplier_p11,
    run_switching_mechanism_meta_backtest,
    simulate_phase11_champion_challenger_exp3,
)
from xau_factory.validation.institutional_metrics import (
    compute_five_edges_scorecard,
    compute_institutional_13_metrics,
)


def _make_days(n: int = 280, start: str = "2018-01-01") -> np.ndarray:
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


def test_phase11_prefix_invariance_and_zero_daily_loss_clipping():
    assert set(CADENCE_OPERATING_MODEL.keys()) == {
        "realtime",
        "hourly",
        "daily",
        "weekly",
        "monthly",
        "quarterly",
    }
    assert _comp_dd_multiplier_p11(0.02) == 1.0
    assert np.isclose(_comp_dd_multiplier_p11(0.058), 0.38)
    assert np.isclose(_comp_dd_multiplier_p11(0.09), 0.18)

    rng = np.random.default_rng(1111)
    n = 280
    t_cut = 160
    dids = _make_days(n)
    cols = ["S_FX", "S_MET", "S_IDX", "S_CRY"]
    starts = {c: int(dids[0]) for c in cols}
    s_cls = {"S_FX": "FX_Major", "S_MET": "Metals", "S_IDX": "US_Index", "S_CRY": "Crypto"}
    sched = [
        (int(dids[0]), ["S_FX", "S_MET"], {"S_FX": 0.5, "S_MET": 0.5}),
        (int(dids[120]), ["S_MET", "S_IDX", "S_CRY"], {"S_MET": 0.34, "S_IDX": 0.33, "S_CRY": 0.33}),
    ]
    df1 = pd.DataFrame({c: rng.normal(0.001, 0.007, n) for c in cols}, index=dids)
    df2 = df1.copy()
    df2.iloc[t_cut:, :] = -0.18
    m1 = _make_macro(dids, 16.0)
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 55.0

    r1 = simulate_phase11_champion_challenger_exp3(df1, sched, starts, m1, s_cls, daily_df_cost15x=df1)
    r2 = simulate_phase11_champion_challenger_exp3(df2, sched, starts, m2, s_cls, daily_df_cost15x=df2)

    assert np.allclose(r1["daily_returns"][:t_cut], r2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(r1["scales"][:t_cut], r2["scales"][:t_cut], atol=1e-12)
    assert np.allclose(r1["decay_hazard_mean_history"][:t_cut], r2["decay_hazard_mean_history"][:t_cut], atol=1e-12)
    assert np.allclose(r1["regime_prob_history"][:t_cut], r2["regime_prob_history"][:t_cut], atol=1e-12)
    assert r1["regime_prob_history"].shape == (n, 5)

    # Zero artificial daily loss clipping on shock day t_cut; pause applies strictly on t_cut + 1
    assert r2["daily_returns"][t_cut] < -0.05
    assert r2["daily_returns"][t_cut + 1] == 0.0


def test_champion_challenger_governance_invariants_and_approval():
    gov = ChampionChallengerGovernance()
    assert gov.mode == "PAPER_ONLY"
    assert gov.allow_autonomous_live_code_mutation is False

    with pytest.raises(PermissionError):
        ChampionChallengerGovernance(allow_autonomous_live_code_mutation=True)

    with pytest.raises(PermissionError):
        ChampionChallengerGovernance(mode="LIVE")

    prop = gov.evaluate_shadow_promotion(
        day_id=19000,
        demoted_champion="OLD_CHAMP",
        promoted_challenger="NEW_CHALL",
        champion_decay_hazard=0.88,
        champion_t126_sharpe=-1.2,
        challenger_t63_sharpe=1.5,
        challenger_exp_sharpe=1.8,
        challenger_max_corr=0.14,
        challenger_cost15_ok=True,
        challenger_decay_hazard=0.12,
    )
    assert prop.status == "SHADOW_PROMOTED_PAPER_ONLY"
    assert prop.human_approved is False
    assert len(prop.proposal_id) == 16

    all_gates_ok = {g: True for g in REQUIRED_LIVE_GATES}

    # Missing or blank token must always raise PermissionError
    with pytest.raises(PermissionError):
        gov.request_live_deployment(prop, all_gates_ok, human_approval_token=None)
    with pytest.raises(PermissionError):
        gov.request_live_deployment(prop, all_gates_ok, human_approval_token="   ")

    # Every single required gate must be strictly True
    for g_fail in REQUIRED_LIVE_GATES:
        bad_gates = dict(all_gates_ok)
        bad_gates[g_fail] = False
        with pytest.raises(PermissionError):
            gov.request_live_deployment(prop, bad_gates, human_approval_token="OP-APPROVED-123")

    receipt = gov.request_live_deployment(prop, all_gates_ok, human_approval_token="OP-APPROVED-123")
    assert receipt["status"] == "APPROVED_FOR_CONTROLLED_LIVE_TRANSITION"
    assert receipt["human_approved"] is True
    assert receipt["proposal_id"] == prop.proposal_id
    assert receipt["mode"] == "PAPER_ONLY"


def test_institutional_13_metrics_and_five_edges_scorecard():
    rng = np.random.default_rng(42)
    n = 400
    dids = _make_days(n, "2020-01-01")

    # Build 4 strictly orthogonal unit-variance series (eigenvalues = [1, 1, 1, 1] -> Neff = 4.0)
    raw = rng.standard_normal((n, 4))
    raw -= raw.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(raw)
    orth_df = pd.DataFrame(q * 0.1, index=dids, columns=["A", "B", "C", "D"])

    # Build 4 identical series (eigenvalues = [4, 0, 0, 0] -> Neff = 1.0)
    base_s = q[:, 0] * 0.1
    ident_df = pd.DataFrame({c: base_s for c in ["A", "B", "C", "D"]}, index=dids)

    port_ret = rng.normal(0.0012, 0.008, n)
    m_orth = compute_institutional_13_metrics(
        daily_returns=port_ret,
        day_ids=dids,
        n_trials=50,
        active_sleeve_returns=orth_df,
        pbo_val=0.18,
        capacity_summary={
            "estimated_portfolio_capacity_usd": 12_500_000.0,
            "small_cap_advantage_score": 0.82,
        },
        trade_r_values=np.array([0.4, -0.2, 0.8, 0.1, 0.5]),
    )
    m_ident = compute_institutional_13_metrics(
        daily_returns=port_ret,
        day_ids=dids,
        n_trials=50,
        active_sleeve_returns=ident_df,
    )

    required_keys = {
        "cagr_comp_pct",
        "mean_annual_return_fixed_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_comp",
        "calmar_fixed",
        "max_dd_fixed_pct",
        "max_dd_compounding_pct",
        "worst_180d_dd_pct_comp",
        "profit_factor",
        "expectancy_daily_pct",
        "expectancy_trade_r",
        "cvar_95_daily_pct",
        "cvar_99_daily_pct",
        "deflated_sharpe_ratio",
        "psr",
        "sr_star_ann",
        "pbo",
        "mean_pairwise_sleeve_corr",
        "max_pairwise_sleeve_corr",
        "effective_n_uncorrelated_bets",
        "estimated_portfolio_capacity_usd",
        "small_cap_advantage_score",
        "alpha_half_life_days",
        "rolling_sharpe_decay_slope",
        "performance_decay_alert",
        "obs_per_year",
        "elapsed_years",
        "n_days",
        "n_trials",
    }
    assert required_keys.issubset(m_orth.keys())
    assert np.isclose(m_orth["effective_n_uncorrelated_bets"], 4.0, atol=1e-2)
    assert np.isclose(m_orth["mean_pairwise_sleeve_corr"], 0.0, atol=1e-2)
    assert np.isclose(m_ident["effective_n_uncorrelated_bets"], 1.0, atol=1e-2)
    assert np.isclose(m_ident["mean_pairwise_sleeve_corr"], 1.0, atol=1e-2)
    assert m_orth["cvar_99_daily_pct"] <= m_orth["cvar_95_daily_pct"] < 0.0
    assert m_orth["expectancy_trade_r"] == pytest.approx(0.32, abs=1e-4)
    assert m_orth["pbo"] == pytest.approx(0.18, abs=1e-4)

    card = compute_five_edges_scorecard(
        m_orth,
        n_data_sources=16,
        n_strategy_families=43,
        n_causal_drivers_verified=7,
        meta_uplift_sharpe=0.35,
        challenger_win_rate=0.75,
        adversarial_survival_score=0.90,
    )
    edge_keys = [
        "information_edge",
        "analytical_edge",
        "structural_edge",
        "capacity_edge",
        "adaptive_edge",
    ]
    for ek in edge_keys:
        assert ek in card
        assert 0.0 <= card[ek]["score"] <= 100.0
        assert isinstance(card[ek]["evidence"], str) and len(card[ek]["evidence"]) > 0
    assert np.isclose(card["composite_edge_score"], np.mean([card[ek]["score"] for ek in edge_keys]), atol=0.02)


def test_meta_backtest_synthetic_decaying_champion_rising_challenger():
    rng = np.random.default_rng(202611)
    n = 420
    dids = _make_days(n, "2019-01-01")
    macro = _make_macro(dids, 15.0)

    data: dict[str, np.ndarray] = {}
    # Decaying champions: strong early (0..145) so long window stays positive, then bleed sharply
    for name in ("CHAMP_DECAY_1", "CHAMP_DECAY_2"):
        r = np.empty(n, dtype=np.float64)
        r[:145] = rng.normal(0.007, 0.004, 145)
        r[145:] = rng.normal(-0.006, 0.004, n - 145)
        data[name] = r

    # Steady orthogonal anchor champions
    for name in ("ANCHOR_1", "ANCHOR_2"):
        data[name] = rng.normal(0.0018, 0.0045, n)

    # Strong orthogonal rising challengers (positive purged expanding & cost15x, low decay hazard)
    for name in ("CHALL_RISE_1", "CHALL_RISE_2"):
        r = np.empty(n, dtype=np.float64)
        r[:120] = rng.normal(0.0020, 0.0045, 120)
        r[120:] = rng.normal(0.0050, 0.0045, n - 120)
        data[name] = r

    # Correlated whipsaw trap sleeves that flip sign right after every 21d greedy rebalance
    base_phase = np.where((np.arange(n) // 21) % 2 == 0, 0.011, -0.014)
    for i in range(6):
        data[f"WHIP_{i}"] = base_phase + rng.normal(0.0, 0.002, n)

    daily_df = pd.DataFrame(data, index=dids)
    # Slightly higher cost drag on whipsaw sleeves ensures cost 1.5x stays positive only for real edge
    c15_df = daily_df - 0.0004
    starts = {c: int(dids[0]) for c in daily_df.columns}
    s_cls = {
        "CHAMP_DECAY_1": "Metals",
        "CHAMP_DECAY_2": "FX_Major",
        "ANCHOR_1": "Energy",
        "ANCHOR_2": "US_Index",
        "CHALL_RISE_1": "FX_Carry",
        "CHALL_RISE_2": "Crypto",
    }
    for i in range(6):
        s_cls[f"WHIP_{i}"] = "Other"

    init_cols = ["CHAMP_DECAY_1", "CHAMP_DECAY_2", "ANCHOR_1", "ANCHOR_2"]
    init_w0 = {c: 0.25 for c in init_cols}
    sched = [(int(dids[0]), init_cols, init_w0)]

    meta = run_switching_mechanism_meta_backtest(
        daily_df=daily_df,
        roster_schedule=sched,
        active_start_days=starts,
        macro_df_causal=macro,
        sleeve_classes=s_cls,
        daily_df_cost15x=c15_df,
        frozen_cols=init_cols,
        frozen_w0=init_w0,
        review_step_days=63,
    )

    p11 = meta["variants"]["PHASE11_CHAMPION_CHALLENGER_EXP3"]
    assert p11["challenger_swaps"] >= 1
    assert len(p11["promotion_proposals"]) == p11["challenger_swaps"]
    assert all(p["status"] == "SHADOW_PROMOTED_PAPER_ONLY" for p in p11["promotion_proposals"])

    assert meta["uplift_vs_frozen"]["sharpe_delta"] > 0.0
    assert meta["uplift_vs_naive_switcher"]["sharpe_delta"] > 0.0
    assert meta["meta_verdict"] == "PASS_CHAMPION_CHALLENGER_DOMINATES"
    if meta["challenger_promotion_evaluated"] > 0:
        assert meta["challenger_promotion_win_rate"] is not None
        assert meta["challenger_promotion_win_rate"] >= 0.5
