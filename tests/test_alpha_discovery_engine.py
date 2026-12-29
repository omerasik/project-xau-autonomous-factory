"""Unit tests for Phase 11 Alpha Discovery Engine (decay, capacity, Double-ML, symbolic causal, ABM, adversarial)."""

from __future__ import annotations

import numpy as np

from xau_factory.discovery import (
    adversarial_game_theory_stress_test,
    causal_double_ml_attribution,
    discover_symbolic_causal_formulas,
    estimate_causal_alpha_decay,
    estimate_strategy_capacity_and_small_cap_edge,
    rolling_causal_decay_hazard,
    simulate_participant_abm,
)


def test_rolling_causal_decay_hazard_strict_prefix_and_detection():
    rng = np.random.default_rng(17)
    t_len = 500
    t_cut = 300
    healthy = rng.normal(0.0020, 0.006, t_len)
    collapsing = np.concatenate([
        rng.normal(0.0025, 0.006, 280),
        rng.normal(-0.0040, 0.008, t_len - 280),
    ])
    mat1 = np.column_stack([healthy, collapsing])
    mat2 = mat1.copy()
    mat2[t_cut:, :] = -0.15

    active_mask = np.ones_like(mat1, dtype=bool)
    active_mask[:40, 0] = False

    h1 = rolling_causal_decay_hazard(mat1, active_mask=active_mask)
    h2 = rolling_causal_decay_hazard(mat2, active_mask=active_mask)

    assert h1.shape == mat1.shape
    assert np.all((h1 >= 0.0) & (h1 <= 1.0))
    # Strictly causal: day t uses only 0..t-1, so perturbation at t_cut leaves [:t_cut+1] untouched
    np.testing.assert_allclose(h1[: t_cut + 1], h2[: t_cut + 1], atol=1e-12)
    assert np.mean(h1[380:, 1]) > np.mean(h1[380:, 0]) + 0.25

    d_decay = estimate_causal_alpha_decay(collapsing)
    d_grow = estimate_causal_alpha_decay(healthy)
    assert d_decay["is_decaying"] is True
    assert d_grow["is_decaying"] is False


def test_capacity_monotonicity_and_small_cap_edge():
    cap = estimate_strategy_capacity_and_small_cap_edge(
        net_r_total=120.0,
        n_trades=400,
        elapsed_years=10.0,
        symbol="BTCUSDT",
        asset_class="Crypto",
        avg_hold_bars=8.0,
        tf_minutes=60,
    )
    assert cap["impact_at_25k_bps"] < cap["impact_at_100k_bps"]
    assert cap["impact_at_100k_bps"] < cap["impact_at_1m_bps"]
    assert cap["impact_at_1m_bps"] < cap["impact_at_10m_bps"]
    assert cap["impact_at_10m_bps"] < cap["impact_at_50m_bps"]
    assert cap["impact_at_50m_bps"] < cap["impact_at_500m_bps"]
    assert 0.0 <= cap["small_cap_advantage_score"] <= 1.0
    assert cap["max_capacity_usd"] > 0.0


def test_causal_double_ml_distinguishes_confounded_vs_genuine():
    rng = np.random.default_rng(42)
    n = 1200
    w = rng.normal(0.0, 1.0, (n, 2))
    # (a) Pure confounding: T = W0 + noise, Y = W0 + noise
    t_conf = 1.2 * w[:, 0] + 0.2 * rng.normal(0.0, 1.0, n)
    y_conf = 1.2 * w[:, 0] + 0.5 * rng.normal(0.0, 1.0, n)
    res_conf = causal_double_ml_attribution(t_conf, y_conf, w, confounder_names=["w0", "w1"])
    assert res_conf["causal_mechanism"] == "CONFOUNDED_BY_REGIME"
    assert res_conf["retention_ratio"] < 0.35

    # (b) Genuine structural driver independent of W
    t_true = rng.normal(0.0, 1.0, n)
    y_true = 0.8 * t_true + 0.5 * w[:, 0] + 0.4 * rng.normal(0.0, 1.0, n)
    res_true = causal_double_ml_attribution(t_true, y_true, w, confounder_names=["w0", "w1"])
    assert res_true["causal_mechanism"] == "GENUINE_STRUCTURAL_DRIVER"
    assert res_true["t_stat"] > 5.0
    assert res_true["env_invariance_score"] > 0.7


def test_discover_symbolic_causal_formulas_recovers_signal():
    rng = np.random.default_rng(2026)
    n = 800
    x = rng.normal(0.0, 1.0, n)
    y = rng.normal(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    target = 0.7 * (x - y) + 0.25 * rng.normal(0.0, 1.0, n)
    feats = {"x": x, "y": y, "z": z}
    found = discover_symbolic_causal_formulas(
        feats, target, pop_size=32, generations=5, parsimony_coeff=0.01, seed=123
    )
    assert len(found) > 0
    best = found[0]
    assert abs(best["mean_ic"]) > 0.45
    assert best["t_stat"] != 0.0
    assert "formula" in best and "expr_dict" in best


def test_abm_reproducibility_and_adversarial_stress():
    b1, gt1 = simulate_participant_abm(n_bars=600, tf="1H", seed=19, initial_price=2000.0)
    b2, gt2 = simulate_participant_abm(n_bars=600, tf="1H", seed=19, initial_price=2000.0)
    np.testing.assert_array_equal(b1.close, b2.close)
    np.testing.assert_array_equal(gt1["forced_liquidation_flow"], gt2["forced_liquidation_flow"])
    assert len(b1) == 600
    assert np.all(b1.high >= np.maximum(b1.open, b1.close))
    assert np.all(b1.low <= np.minimum(b1.open, b1.close))
    assert np.all(b1.low > 0.0)
    assert np.sum(np.abs(gt1["forced_liquidation_flow"]) > 0.0) > 0

    rng = np.random.default_rng(77)
    strong = rng.normal(0.0020, 0.007, 600)
    fragile = rng.normal(-0.0005, 0.012, 600)
    s_strong = adversarial_game_theory_stress_test(strong, n_draws=60, seed=5)
    s_fragile = adversarial_game_theory_stress_test(fragile, n_draws=60, seed=5)
    assert s_strong["adversarial_survival_score"] > s_fragile["adversarial_survival_score"]
    assert s_strong["nash_equilibrium_sharpe"] > 0.0
    assert s_fragile["passed_adversarial_gate"] is False
