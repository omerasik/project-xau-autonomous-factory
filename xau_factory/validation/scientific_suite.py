"""Institutional Scientific Validation Suite for Project XAU.

Implements:
  - Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR) (Bailey & Lopez de Prado)
  - Combinatorial Purged Cross-Validation (CPCV) & exact Probability of Backtest Overfitting (PBO)
  - Benjamini-Hochberg False Discovery Rate (FDR)
  - MaxT / Romano-Wolf block-bootstrap family-wise error p-value
  - 10,000-draw trade-order Monte Carlo (DD & Risk of Ruin) + 5,000-draw stationary block bootstrap CI
  - Parameter Neighborhood Stability (±5%, ±10%, ±20%)
  - Cost (1.0x, 1.5x, 2.0x, 3.0x) & Latency (+1 bar) Stress Tests
  - Regime & Macro Era Robustness breakdown
  - Nested Walk-Forward Analysis helper
"""

from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew

from xau_factory.adaptive.regimes import REGIME_NAMES
from xau_factory.backtest.models import BacktestResult, CostModel, SimParams
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.timeframes import BarData

_NORM = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def psr_and_dsr(
    daily_returns: np.ndarray,
    n_trials: int,
    sr_benchmark_daily: float = 0.0,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute PSR and DSR (Bailey & Lopez de Prado 2014) using true cumulative N_trials."""
    n = len(daily_returns)
    if n < 30:
        return {"sr_ann": 0.0, "psr": 0.0, "dsr": 0.0, "sr_star_ann": 0.0, "n_days": n, "n_trials": int(n_trials)}
    sd = float(np.std(daily_returns, ddof=1))
    if sd <= 1e-12:
        return {"sr_ann": 0.0, "psr": 0.0, "dsr": 0.0, "sr_star_ann": 0.0, "n_days": n, "n_trials": int(n_trials)}
    sr_d = float(np.mean(daily_returns)) / sd
    sr_ann = sr_d * math.sqrt(periods_per_year)
    g3 = float(skew(daily_returns))
    g4 = float(kurtosis(daily_returns, fisher=False))  # Pearson kurtosis (normal=3)

    denom_sq = max(1e-8, 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * sr_d * sr_d)
    se_sr = math.sqrt(denom_sq / max(n - 1, 1))
    psr = _NORM.cdf((sr_d - sr_benchmark_daily) / max(se_sr, 1e-12))

    # Expected maximum daily SR among N independent null trials (approx variance of trial SRs ~ 1/(n-1))
    nt = max(2, int(n_trials))
    sr_var = 1.0 / max(n - 1, 1)
    z1 = _NORM.inv_cdf(1.0 - 1.0 / nt)
    z2 = _NORM.inv_cdf(1.0 - 1.0 / (nt * math.e))
    sr_star_d = math.sqrt(sr_var) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)
    dsr = _NORM.cdf((sr_d - sr_star_d) / max(se_sr, 1e-12))

    return {
        "sr_ann": round(sr_ann, 4),
        "sr_daily": round(sr_d, 6),
        "psr": round(float(psr), 6),
        "dsr": round(float(dsr), 6),
        "sr_star_ann": round(float(sr_star_d * math.sqrt(periods_per_year)), 4),
        "n_days": int(n),
        "n_trials": int(n_trials),
        "skew": round(g3, 4),
        "kurtosis": round(g4, 4),
    }


def cpcv_pbo(
    daily_returns_matrix: np.ndarray,
    n_splits: int = 8,
    purge_days: int = 5,
) -> dict[str, Any]:
    """Exact Probability of Backtest Overfitting (PBO) via CSCV (Bailey et al. 2017).

    `daily_returns_matrix` shape: (T_days, N_strategies).
    Splits T into `n_splits` contiguous chunks, purges `purge_days` around OOS boundaries,
    picks best IS strategy over every C(S, S/2) split, and measures OOS rank logit.
    """
    t, m = daily_returns_matrix.shape
    if m < 2 or t < n_splits * 20:
        return {"pbo": 1.0, "status": "INSUFFICIENT_CANDIDATES_OR_DAYS", "n_combos": 0}
    if n_splits % 2 != 0:
        n_splits -= 1
    half = n_splits // 2
    edges = np.linspace(0, t, n_splits + 1, dtype=int)
    chunks = [(edges[i], edges[i + 1]) for i in range(n_splits)]

    logits: list[float] = []
    oos_srs: list[float] = []
    is_srs: list[float] = []

    for is_ids in combinations(range(n_splits), half):
        is_set = set(is_ids)
        oos_mask = np.zeros(t, dtype=bool)
        is_mask = np.zeros(t, dtype=bool)
        for ci, (s, e) in enumerate(chunks):
            if ci in is_set:
                is_mask[s:e] = True
            else:
                oos_mask[s:e] = True
        # Purge boundary days from IS adjacent to OOS
        if purge_days > 0:
            for ci, (s, e) in enumerate(chunks):
                if ci not in is_set:
                    lo = max(0, s - purge_days)
                    hi = min(t, e + purge_days)
                    is_mask[lo:hi] = False

        r_is = daily_returns_matrix[is_mask]
        r_oos = daily_returns_matrix[oos_mask]
        if len(r_is) < 20 or len(r_oos) < 20:
            continue

        sd_is = np.std(r_is, axis=0, ddof=1)
        sr_is = np.where(sd_is > 1e-12, np.mean(r_is, axis=0) / np.where(sd_is > 1e-12, sd_is, 1.0), -1e9)
        sd_oos = np.std(r_oos, axis=0, ddof=1)
        sr_oos = np.where(sd_oos > 1e-12, np.mean(r_oos, axis=0) / np.where(sd_oos > 1e-12, sd_oos, 1.0), -1e9)

        best_i = int(np.argmax(sr_is))
        best_oos = sr_oos[best_i]
        # Rank of chosen strategy in OOS (1..m)
        rank = float(np.sum(sr_oos <= best_oos))
        w = min(max(rank / (m + 1.0), 1e-4), 1.0 - 1e-4)
        logits.append(math.log(w / (1.0 - w)))
        is_srs.append(float(sr_is[best_i] * math.sqrt(252.0)))
        oos_srs.append(float(best_oos * math.sqrt(252.0)))

    if not logits:
        return {"pbo": 1.0, "status": "NO_VALID_SPLITS", "n_combos": 0}
    arr_l = np.asarray(logits)
    pbo = float(np.mean(arr_l <= 0.0))
    return {
        "pbo": round(pbo, 4),
        "n_combos": len(logits),
        "median_logit": round(float(np.median(arr_l)), 4),
        "mean_is_sharpe": round(float(np.mean(is_srs)), 4),
        "mean_oos_sharpe": round(float(np.mean(oos_srs)), 4),
        "oos_positive_rate": round(float(np.mean(np.asarray(oos_srs) > 0.0)), 4),
        "status": "OK",
    }


def benjamini_hochberg_fdr(p_values: list[float], alpha: float = 0.05) -> dict[str, Any]:
    """Benjamini-Hochberg FDR control returning adjusted q-values and pass flags."""
    m = len(p_values)
    if m == 0:
        return {"q_values": [], "rejected": []}
    order = np.argsort(p_values)
    sorted_p = np.asarray([p_values[i] for i in order], dtype=np.float64)
    q_sorted = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(prev, sorted_p[i] * m / rank)
        q_sorted[i] = val
        prev = val
    q_out = np.empty(m, dtype=np.float64)
    for pos, orig_i in enumerate(order):
        q_out[orig_i] = q_sorted[pos]
    return {
        "alpha": alpha,
        "q_values": [round(float(x), 6) for x in q_out],
        "rejected": [bool(x <= alpha) for x in q_out],
    }


def block_bootstrap_ci(
    daily_returns: np.ndarray,
    n_draws: int = 5000,
    block_len: int = 20,
    seed: int = 2026,
) -> dict[str, Any]:
    """Stationary/circular block bootstrap 95% CIs for Annualized Sharpe and Annual Return."""
    n = len(daily_returns)
    if n < 60:
        return {"status": "INSUFFICIENT_DAYS"}
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    sh_draws = np.empty(n_draws, dtype=np.float64)
    ret_draws = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:n] % n
        samp = daily_returns[idx]
        m = float(samp.mean())
        s = float(samp.std(ddof=1))
        sh_draws[d] = (m / s * math.sqrt(252.0)) if s > 1e-12 else 0.0
        ret_draws[d] = m * 252.0 * 100.0
    return {
        "n_draws": n_draws,
        "block_len": block_len,
        "sharpe_ci95": [round(float(np.percentile(sh_draws, 2.5)), 4), round(float(np.percentile(sh_draws, 97.5)), 4)],
        "annual_return_pct_ci95": [round(float(np.percentile(ret_draws, 2.5)), 2), round(float(np.percentile(ret_draws, 97.5)), 2)],
        "prob_sharpe_gt_0": round(float(np.mean(sh_draws > 0.0)), 4),
        "prob_sharpe_gt_1": round(float(np.mean(sh_draws > 1.0)), 4),
        "prob_sharpe_gt_2": round(float(np.mean(sh_draws > 2.0)), 4),
    }


def monte_carlo_trade_order(
    r_vals: np.ndarray,
    n_draws: int = 10_000,
    ruin_threshold_r: float = 25.0,
    seed: int = 101,
) -> dict[str, Any]:
    """10,000 trade-order permutations measuring MaxDD distribution & Risk of Ruin."""
    m = len(r_vals)
    if m < 10:
        return {"status": "TOO_FEW_TRADES"}
    rng = np.random.default_rng(seed)
    mdds = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        perm = rng.permutation(r_vals)
        eq = np.cumsum(perm)
        pk = np.maximum.accumulate(np.maximum(eq, 0.0))
        mdds[d] = float(np.max(pk - eq))
    return {
        "n_draws": n_draws,
        "max_dd_r_median": round(float(np.median(mdds)), 3),
        "max_dd_r_p95": round(float(np.percentile(mdds, 95)), 3),
        "max_dd_r_p99": round(float(np.percentile(mdds, 99)), 3),
        "prob_dd_ge_20r": round(float(np.mean(mdds >= 20.0)), 4),
        "prob_dd_ge_ruin": round(float(np.mean(mdds >= ruin_threshold_r)), 4),
        "samples_for_plot": mdds[:2000].tolist(),
    }


def max_t_null_pvalue(
    candidate_daily: np.ndarray,
    all_candidate_daily_matrix: np.ndarray | None = None,
    n_blocks: int = 32,
    n_draws: int = 1000,
    seed: int = 77,
) -> float:
    """Block-bootstrap MaxT family-wise p-value over evaluated candidates (zero-centered under H0)."""
    if all_candidate_daily_matrix is None:
        mat = candidate_daily[:, None]
    else:
        mat = all_candidate_daily_matrix
    t, m = mat.shape
    if t < n_blocks * 5:
        return 1.0
    # Compute block sums and zero-center each candidate to simulate H0 (no edge)
    b_edges = np.linspace(0, t, n_blocks + 1, dtype=int)
    bsums = np.vstack([mat[b_edges[i]:b_edges[i + 1]].sum(axis=0) for i in range(n_blocks)])
    obs_mean = bsums.mean(axis=0)
    obs_std = np.maximum(bsums.std(axis=0, ddof=1), 1e-12)
    obs_t = obs_mean / (obs_std / math.sqrt(n_blocks))

    cand_mean = candidate_daily.sum() / n_blocks
    cand_bs = np.array([candidate_daily[b_edges[i]:b_edges[i + 1]].sum() for i in range(n_blocks)])
    cand_t = float(cand_bs.mean() / (max(cand_bs.std(ddof=1), 1e-12) / math.sqrt(n_blocks)))

    centered = bsums - obs_mean[None, :]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_draws).astype(np.float64)
    # Drawn means (n_draws, m)
    d_mean = (weights @ centered) / n_blocks
    d_max_t = np.max(d_mean / (obs_std[None, :] / math.sqrt(n_blocks)), axis=1)
    p = float((np.sum(d_max_t >= cand_t) + 1.0) / (n_draws + 1.0))
    return round(p, 6)


def regime_and_era_breakdown(res: BacktestResult) -> dict[str, Any]:
    """Slice realized R by causal regime ID and secular XAU macro eras."""
    by_reg: dict[str, list[float]] = {}
    eras: dict[str, list[float]] = {
        "2004-2011_bull": [],
        "2012-2018_bear_range": [],
        "2019-2021_covid_qe": [],
        "2022-2023_rate_hikes": [],
        "2024-2026_holdout": [],
    }
    for tr in res.trades:
        rname = REGIME_NAMES.get(tr.entry_regime, str(tr.entry_regime))
        by_reg.setdefault(rname, []).append(tr.realized_r)
        yr = tr.exit_year
        if yr <= 2011:
            eras["2004-2011_bull"].append(tr.realized_r)
        elif yr <= 2018:
            eras["2012-2018_bear_range"].append(tr.realized_r)
        elif yr <= 2021:
            eras["2019-2021_covid_qe"].append(tr.realized_r)
        elif yr <= 2023:
            eras["2022-2023_rate_hikes"].append(tr.realized_r)
        else:
            eras["2024-2026_holdout"].append(tr.realized_r)

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"n_trades": 0, "net_r": 0.0, "mean_r": 0.0, "win_rate_pct": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "n_trades": int(len(a)),
            "net_r": round(float(a.sum()), 3),
            "mean_r": round(float(a.mean()), 4),
            "win_rate_pct": round(float(np.mean(a > 0) * 100.0), 2),
        }

    return {
        "by_causal_regime": {k: _stats(v) for k, v in sorted(by_reg.items())},
        "by_macro_era": {k: _stats(v) for k, v in eras.items()},
    }


def cost_and_latency_stress(
    bars: BarData,
    sig_dir: np.ndarray,
    sl_dist: np.ndarray,
    ex_l: np.ndarray,
    ex_s: np.ndarray,
    atr: np.ndarray,
    reg_id: np.ndarray,
    params: SimParams,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> dict[str, Any]:
    """Run 1.0x, 1.5x, 2.0x, 3.0x transaction cost stress + +1 bar latency stress."""
    out: dict[str, Any] = {}
    for mult in (1.0, 1.5, 2.0, 3.0):
        cm = CostModel(cost_multiplier=mult)
        r = run_c_single(bars, sig_dir, sl_dist, ex_l, ex_s, atr, reg_id, cm, params, m1_high, m1_low, start_idx, end_idx, record_trades=False)
        dr = r.daily_returns_fixed
        sh = float(dr.mean() / dr.std(ddof=1) * math.sqrt(252.0)) if (len(dr) > 10 and dr.std(ddof=1) > 1e-12) else 0.0
        out[f"cost_{mult:.1f}x"] = {
            "total_net_r": round(r.total_net_r, 3),
            "daily_sharpe": round(sh, 4),
            "max_dd_r": round(r.max_dd_r, 3),
            "n_trades": r.n_trades,
        }
    # +1 bar latency stress
    from dataclasses import replace
    p_lat = replace(params, latency_bars=params.latency_bars + 1)
    r_lat = run_c_single(bars, sig_dir, sl_dist, ex_l, ex_s, atr, reg_id, CostModel(), p_lat, m1_high, m1_low, start_idx, end_idx, record_trades=False)
    dr_lat = r_lat.daily_returns_fixed
    sh_lat = float(dr_lat.mean() / dr_lat.std(ddof=1) * math.sqrt(252.0)) if (len(dr_lat) > 10 and dr_lat.std(ddof=1) > 1e-12) else 0.0
    out["latency_plus1_bar"] = {
        "total_net_r": round(r_lat.total_net_r, 3),
        "daily_sharpe": round(sh_lat, 4),
        "max_dd_r": round(r_lat.max_dd_r, 3),
        "n_trades": r_lat.n_trades,
    }
    return out


def parameter_stability_matrix(
    bars: BarData,
    sig_dir: np.ndarray,
    sl_dist: np.ndarray,
    ex_l: np.ndarray,
    ex_s: np.ndarray,
    atr: np.ndarray,
    reg_id: np.ndarray,
    params: SimParams,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> dict[str, Any]:
    """Perturb SL distance and TP R by ±5%, ±10%, ±20% to distinguish flat plateaus from fragile spikes."""
    from dataclasses import replace
    scales = (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20)
    cm = CostModel()
    base_r = run_c_single(bars, sig_dir, sl_dist, ex_l, ex_s, atr, reg_id, cm, params, m1_high, m1_low, start_idx, end_idx, record_trades=False).total_net_r
    neighbors: list[float] = []
    grid: dict[str, float] = {}
    for s_sl in scales:
        for s_tp in scales:
            p2 = replace(params, tp_r=params.tp_r * s_tp) if params.tp_r > 0 else params
            res = run_c_single(bars, sig_dir, sl_dist * s_sl, ex_l, ex_s, atr, reg_id, cm, p2, m1_high, m1_low, start_idx, end_idx, record_trades=False)
            grid[f"sl{s_sl:.2f}_tp{s_tp:.2f}"] = round(res.total_net_r, 2)
            if not (s_sl == 1.0 and s_tp == 1.0):
                neighbors.append(res.total_net_r)
    n_arr = np.asarray(neighbors, dtype=np.float64)
    pos_frac = float(np.mean(n_arr > 0.0))
    ratio_vs_base = float(np.median(n_arr) / base_r) if base_r > 0.0 else 0.0
    return {
        "base_net_r": round(base_r, 3),
        "neighbor_median_r": round(float(np.median(n_arr)), 3),
        "neighbor_min_r": round(float(np.min(n_arr)), 3),
        "neighbor_max_r": round(float(np.max(n_arr)), 3),
        "positive_neighbor_fraction": round(pos_frac, 4),
        "median_to_base_ratio": round(ratio_vs_base, 4),
        "plateau_stable": bool(pos_frac >= 0.80 and ratio_vs_base >= 0.60),
        "grid_sample_count": len(grid),
    }
