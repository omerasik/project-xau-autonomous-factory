"""Unit tests confirming random-walk null strategies FAIL DSR/PBO/FDR while synthetic known-edge strategies PASS."""

from __future__ import annotations

import numpy as np

from xau_factory.validation.scientific_suite import (
    benjamini_hochberg_fdr,
    block_bootstrap_ci,
    cpcv_pbo,
    max_t_null_pvalue,
    monte_carlo_trade_order,
    psr_and_dsr,
)


def test_random_walk_fails_dsr_and_pbo():
    rng = np.random.default_rng(42)
    t_days = 2500
    n_strats = 30
    mat = rng.normal(0.0, 0.006, size=(t_days, n_strats))
    # Pick luckiest in-sample strategy
    sr_is = mat.mean(axis=0) / mat.std(axis=0, ddof=1)
    best = mat[:, int(np.argmax(sr_is))]

    res_dsr = psr_and_dsr(best, n_trials=100_000)
    assert res_dsr["dsr"] < 0.5, f"Null strategy should fail DSR under 100k trials, got {res_dsr}"

    res_pbo = cpcv_pbo(mat, n_splits=8, purge_days=5)
    assert res_pbo["pbo"] >= 0.30, f"Pure noise pool should have elevated PBO, got {res_pbo}"

    pval = max_t_null_pvalue(best, mat, n_blocks=32, n_draws=500, seed=7)
    assert pval > 0.05, f"Noise best should not beat MaxT null p<=0.05, got {pval}"


def test_strong_known_edge_passes_dsr_pbo_mc_fdr():
    rng = np.random.default_rng(99)
    t_days = 2500
    # Synthetic strong positive-edge daily stream (~Sharpe 3.0) + weaker noise competitors
    edge = rng.normal(0.0018, 0.0095, size=t_days)
    noise = rng.normal(0.0, 0.0095, size=(t_days, 19))
    mat = np.column_stack([edge, noise])

    res_dsr = psr_and_dsr(edge, n_trials=1000)
    assert res_dsr["dsr"] > 0.90, f"Strong edge should pass DSR, got {res_dsr}"

    res_pbo = cpcv_pbo(mat, n_splits=8, purge_days=5)
    assert res_pbo["pbo"] < 0.15, f"Strong edge should have very low PBO, got {res_pbo}"

    ci = block_bootstrap_ci(edge, n_draws=500, block_len=20, seed=1)
    assert ci["sharpe_ci95"][0] > 1.0

    r_trades = rng.normal(0.45, 1.3, size=800)
    mc = monte_carlo_trade_order(r_trades, n_draws=1000, ruin_threshold_r=30.0)
    assert mc["prob_dd_ge_ruin"] < 0.05

    fdr = benjamini_hochberg_fdr([0.001, 0.004, 0.45, 0.80], alpha=0.05)
    assert fdr["rejected"] == [True, True, False, False]
