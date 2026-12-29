"""Institutional 13-Metric Suite & 5 Structural Edges Scorecard (Phase 11).

Implements Section 10 of the Hedge Fund Blueprint:
  - Fixed & compounding return, Sharpe, Sortino, Calmar, MaxDD, worst 180d DD
  - Profit Factor, daily & trade-R expectancy, CVaR 95/99
  - PSR / DSR (true cumulative n_trials) & PBO pass-through
  - Active sleeve correlation & effective number of uncorrelated bets
    (eigenvalue participation ratio `(sum(lam))^2 / sum(lam^2)`)
  - Capacity & small-cap advantage pass-through
  - Causal alpha decay slope, half-life, and performance decay alert
  - Calibrated [0, 100] Five Structural Edges Scorecard
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase7_wfo_engine import compute_compounding_dd_metrics
from xau_factory.discovery.alpha_decay_capacity import estimate_causal_alpha_decay
from xau_factory.validation.scientific_suite import psr_and_dsr


def _finite_float_or_none(val: Any, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _sleeve_diversification_stats(
    active_sleeve_returns: pd.DataFrame | None,
) -> tuple[float | None, float | None, float]:
    """Compute pairwise correlation summary and eigenvalue participation ratio.

    Returns `(mean_pairwise_sleeve_corr, max_pairwise_sleeve_corr, effective_n_uncorrelated_bets)`
    where `max_pairwise_sleeve_corr` is the maximum absolute off-diagonal correlation.
    """
    if (
        active_sleeve_returns is None
        or not isinstance(active_sleeve_returns, pd.DataFrame)
        or active_sleeve_returns.empty
    ):
        return None, None, 0.0

    df = active_sleeve_returns.dropna(how="all")
    if df.shape[0] < 2:
        return None, None, 0.0

    valid_cols: list[Any] = []
    for col in df.columns:
        s = df[col].dropna().to_numpy(dtype=np.float64)
        if s.size >= 2 and float(np.std(s, ddof=1)) > 1e-12:
            valid_cols.append(col)

    m = len(valid_cols)
    if m == 0:
        return None, None, 0.0
    if m == 1:
        return 1.0, 1.0, 1.0

    sub = df[valid_cols]
    if sub.isna().any().any():
        corr_df = sub.corr(min_periods=5)
        corr_m = corr_df.to_numpy(dtype=np.float64, copy=True)
        corr_m = np.where(np.isfinite(corr_m), corr_m, 0.0)
    else:
        arr = sub.to_numpy(dtype=np.float64)
        corr_m = np.corrcoef(arr, rowvar=False)
        corr_m = np.where(np.isfinite(corr_m), corr_m, 0.0)

    corr_m = 0.5 * (corr_m + corr_m.T)
    np.fill_diagonal(corr_m, 1.0)
    corr_m = np.clip(corr_m, -1.0, 1.0)

    triu_i = np.triu_indices(m, k=1)
    off = corr_m[triu_i]
    mean_corr = float(np.mean(off))
    max_corr = float(np.max(np.abs(off)))

    eigvals = np.linalg.eigvalsh(corr_m)
    eigvals = np.maximum(eigvals, 0.0)
    sum_lam = float(np.sum(eigvals))
    sum_lam2 = float(np.sum(eigvals * eigvals))
    eff_n = (sum_lam * sum_lam) / sum_lam2 if sum_lam2 > 1e-12 else 0.0

    return round(mean_corr, 4), round(max_corr, 4), round(float(eff_n), 4)


def compute_institutional_13_metrics(
    daily_returns: np.ndarray,
    day_ids: np.ndarray,
    n_trials: int,
    active_sleeve_returns: pd.DataFrame | None = None,
    pbo_val: float | None = None,
    capacity_summary: dict[str, Any] | None = None,
    trade_r_values: np.ndarray | None = None,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Compute all 13 institutional metrics from Section 10 of the Hedge Fund Blueprint."""
    r = np.asarray(daily_returns, dtype=np.float64)
    dids = np.asarray(day_ids, dtype=np.int64)
    n_days = int(len(r))
    nt = int(max(n_trials, 0))

    mean_corr, max_corr, eff_n_bets = _sleeve_diversification_stats(active_sleeve_returns)
    cap_usd = None
    small_cap = None
    if isinstance(capacity_summary, dict):
        cap_usd = _finite_float_or_none(capacity_summary.get("estimated_portfolio_capacity_usd"), ndigits=2)
        small_cap = _finite_float_or_none(capacity_summary.get("small_cap_advantage_score"), ndigits=4)

    exp_trade_r = None
    if trade_r_values is not None:
        tr = np.asarray(trade_r_values, dtype=np.float64)
        tr = tr[np.isfinite(tr)]
        if tr.size > 0:
            exp_trade_r = round(float(np.mean(tr)), 4)

    pbo_out = _finite_float_or_none(pbo_val, ndigits=4)

    if n_days == 0 or len(dids) == 0:
        return {
            "cagr_comp_pct": 0.0,
            "mean_annual_return_fixed_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_comp": 0.0,
            "calmar_fixed": 0.0,
            "max_dd_fixed_pct": 0.0,
            "max_dd_compounding_pct": 0.0,
            "worst_180d_dd_pct_comp": 0.0,
            "profit_factor": 0.0,
            "expectancy_daily_pct": 0.0,
            "expectancy_trade_r": exp_trade_r,
            "cvar_95_daily_pct": 0.0,
            "cvar_99_daily_pct": 0.0,
            "deflated_sharpe_ratio": 0.0,
            "psr": 0.0,
            "sr_star_ann": 0.0,
            "pbo": pbo_out,
            "mean_pairwise_sleeve_corr": mean_corr,
            "max_pairwise_sleeve_corr": max_corr,
            "effective_n_uncorrelated_bets": eff_n_bets,
            "estimated_portfolio_capacity_usd": cap_usd,
            "small_cap_advantage_score": small_cap,
            "alpha_half_life_days": None,
            "rolling_sharpe_decay_slope": 0.0,
            "performance_decay_alert": False,
            "obs_per_year": 0.0,
            "elapsed_years": 0.0,
            "n_days": 0,
            "n_trials": nt,
        }

    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    elapsed_years = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 1.0 / 365.25)
    obs_per_year = float(n_days / elapsed_years)

    # 1. Fixed & compounding returns
    eq_fix = initial_cap * (1.0 + np.cumsum(r))
    eq_cmp = initial_cap * np.cumprod(np.maximum(1.0 + r, 1e-6))
    tot_ret_pct = float(np.sum(r) * 100.0)
    mean_annual_return_fixed_pct = float(tot_ret_pct / elapsed_years)
    cagr_comp_pct = float(((max(float(eq_cmp[-1]), 1.0) / initial_cap) ** (1.0 / elapsed_years) - 1.0) * 100.0)

    # 2. Drawdowns
    pk_fix = np.maximum.accumulate(np.maximum(eq_fix, initial_cap))
    max_dd_fixed_pct = float(np.max((pk_fix - eq_fix) / np.maximum(pk_fix, 1e-9) * 100.0))
    dd_cmp_info = compute_compounding_dd_metrics(r)
    max_dd_compounding_pct = float(dd_cmp_info["max_dd_pct_compounding"])
    worst_180d_dd_pct_comp = float(dd_cmp_info["worst_180d_dd_pct_comp"])

    # 3. Sharpe, Sortino (downside deviation below 0), Calmar
    mean_d = float(np.mean(r))
    sd_d = float(np.std(r, ddof=1)) if n_days > 1 else 0.0
    sharpe_ratio = float(mean_d / sd_d * math.sqrt(obs_per_year)) if sd_d > 1e-12 else 0.0

    down_sq = np.minimum(r, 0.0) ** 2
    down_dev = math.sqrt(float(np.mean(down_sq)))
    if down_dev > 1e-12:
        sortino_ratio = float(mean_d / down_dev * math.sqrt(obs_per_year))
    else:
        sortino_ratio = 99.0 if mean_d > 0.0 else 0.0

    if max_dd_compounding_pct > 1e-6:
        calmar_comp = float(cagr_comp_pct / max_dd_compounding_pct)
    else:
        calmar_comp = 99.0 if cagr_comp_pct > 0.0 else 0.0

    if max_dd_fixed_pct > 1e-6:
        calmar_fixed = float(mean_annual_return_fixed_pct / max_dd_fixed_pct)
    else:
        calmar_fixed = 99.0 if mean_annual_return_fixed_pct > 0.0 else 0.0

    # 4. Profit Factor & Expectancy
    pos_sum = float(np.sum(r[r > 0.0]))
    neg_sum_abs = float(abs(np.sum(r[r < 0.0])))
    if neg_sum_abs > 1e-12:
        profit_factor = float(pos_sum / neg_sum_abs)
    else:
        profit_factor = 99.0 if pos_sum > 0.0 else 0.0
    expectancy_daily_pct = float(mean_d * 100.0)

    # 5. Tail Risk (CVaR 95% and 99%, negative %)
    srtd = np.sort(r)
    k95 = max(1, int(math.ceil(0.05 * n_days)))
    k99 = max(1, int(math.ceil(0.01 * n_days)))
    cvar_95_daily_pct = float(np.mean(srtd[:k95]) * 100.0)
    cvar_99_daily_pct = float(np.mean(srtd[:k99]) * 100.0)

    # 6. Deflated Sharpe Ratio & PSR using true cumulative n_trials
    dsr_info = psr_and_dsr(
        r,
        n_trials=max(nt, 1),
        sr_benchmark_daily=0.0,
        periods_per_year=obs_per_year,
    )

    # 7. Causal Alpha Decay
    decay_info = estimate_causal_alpha_decay(r)
    alpha_half_life_days = _finite_float_or_none(decay_info.get("half_life_days"), ndigits=2)
    decay_slope = _finite_float_or_none(decay_info.get("rolling_sharpe_decay_slope"), ndigits=6)
    decay_alert = bool(decay_info.get("is_decaying", False))

    return {
        "cagr_comp_pct": round(cagr_comp_pct, 2),
        "mean_annual_return_fixed_pct": round(mean_annual_return_fixed_pct, 2),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "sortino_ratio": round(sortino_ratio, 4),
        "calmar_comp": round(calmar_comp, 4),
        "calmar_fixed": round(calmar_fixed, 4),
        "max_dd_fixed_pct": round(max_dd_fixed_pct, 2),
        "max_dd_compounding_pct": round(max_dd_compounding_pct, 2),
        "worst_180d_dd_pct_comp": round(worst_180d_dd_pct_comp, 2),
        "profit_factor": round(profit_factor, 4),
        "expectancy_daily_pct": round(expectancy_daily_pct, 4),
        "expectancy_trade_r": exp_trade_r,
        "cvar_95_daily_pct": round(cvar_95_daily_pct, 4),
        "cvar_99_daily_pct": round(cvar_99_daily_pct, 4),
        "deflated_sharpe_ratio": round(float(dsr_info["dsr"]), 6),
        "psr": round(float(dsr_info["psr"]), 6),
        "sr_star_ann": round(float(dsr_info["sr_star_ann"]), 4),
        "pbo": pbo_out,
        "mean_pairwise_sleeve_corr": mean_corr,
        "max_pairwise_sleeve_corr": max_corr,
        "effective_n_uncorrelated_bets": eff_n_bets,
        "estimated_portfolio_capacity_usd": cap_usd,
        "small_cap_advantage_score": small_cap,
        "alpha_half_life_days": alpha_half_life_days,
        "rolling_sharpe_decay_slope": 0.0 if decay_slope is None else decay_slope,
        "performance_decay_alert": decay_alert,
        "obs_per_year": round(obs_per_year, 2),
        "elapsed_years": round(elapsed_years, 3),
        "n_days": n_days,
        "n_trials": nt,
    }


def _norm_01(val: float) -> float:
    return float(np.clip(val / 100.0 if val > 1.0 else val, 0.0, 1.0))


def _clamp_100(val: float) -> float:
    return round(float(np.clip(val, 0.0, 100.0)), 2)


def compute_five_edges_scorecard(
    metrics_13: dict[str, Any],
    n_data_sources: int = 16,
    n_strategy_families: int = 43,
    n_causal_drivers_verified: int = 0,
    small_cap_advantage_score: float | None = None,
    meta_uplift_sharpe: float = 0.0,
    challenger_win_rate: float | None = None,
    adversarial_survival_score: float | None = None,
    n_uncorrelated_bets: float | None = None,
) -> dict[str, Any]:
    """Compute calibrated [0, 100] scores and concise factual evidence for the 5 Structural Edges."""
    # 1. Information Edge
    src_pts = min(60.0, (max(n_data_sources, 0) / 16.0) * 50.0)
    drv_pts = min(40.0, (max(n_causal_drivers_verified, 0) / 10.0) * 40.0)
    info_score = _clamp_100(src_pts + drv_pts)
    info_ev = f"{n_data_sources} verified data streams, {n_causal_drivers_verified} causal drivers confirmed"

    # 2. Analytical Edge
    dsr_val = float(metrics_13.get("deflated_sharpe_ratio") or 0.0)
    sr_val = float(metrics_13.get("sharpe_ratio") or 0.0)
    pbo_val = metrics_13.get("pbo")
    fam_pts = min(25.0, (max(n_strategy_families, 0) / 43.0) * 25.0)
    dsr_pts = float(np.clip(dsr_val, 0.0, 1.0)) * 35.0
    sr_pts = float(np.clip(sr_val / 3.0, 0.0, 1.0)) * 20.0
    if pbo_val is not None:
        pbo_f = float(np.clip(float(pbo_val), 0.0, 1.0))
        pbo_pts = (1.0 - pbo_f) * 20.0
        pbo_str = f"{pbo_f:.3f}"
    else:
        pbo_pts = 10.0
        pbo_str = "N/A"
    anal_score = _clamp_100(fam_pts + dsr_pts + sr_pts + pbo_pts)
    anal_ev = f"{n_strategy_families} families, DSR={dsr_val:.3f}, Sharpe={sr_val:.2f}, PBO={pbo_str}"

    # 3. Structural Edge
    bets_raw = n_uncorrelated_bets if n_uncorrelated_bets is not None else metrics_13.get("effective_n_uncorrelated_bets")
    bets_f = max(float(bets_raw or 0.0), 0.0)
    dd_cmp = float(metrics_13.get("max_dd_compounding_pct") if metrics_13.get("max_dd_compounding_pct") is not None else 100.0)
    pf_val = float(metrics_13.get("profit_factor") or 0.0)

    bets_pts = min(35.0, (bets_f / 10.0) * 35.0)
    dd_pts = float(np.clip((20.0 - dd_cmp) / 15.0, 0.0, 1.0)) * 25.0
    pf_pts = float(np.clip((pf_val - 1.0) / 1.0, 0.0, 1.0)) * 20.0
    if adversarial_survival_score is not None:
        adv_01 = _norm_01(float(adversarial_survival_score))
        adv_pts = adv_01 * 20.0
        struct_score = _clamp_100(bets_pts + dd_pts + pf_pts + adv_pts)
        adv_str = f"{adv_01 * 100.0:.1f}%"
    else:
        struct_score = _clamp_100((bets_pts + dd_pts + pf_pts) / 80.0 * 100.0)
        adv_str = "N/A"
    struct_ev = f"Neff={bets_f:.2f} bets, CompDD={dd_cmp:.2f}%, PF={pf_val:.2f}, adv_survival={adv_str}"

    # 4. Capacity Edge
    sc_raw = small_cap_advantage_score if small_cap_advantage_score is not None else metrics_13.get("small_cap_advantage_score")
    cap_usd = metrics_13.get("estimated_portfolio_capacity_usd")
    if sc_raw is None and cap_usd is None:
        cap_score = 0.0
        cap_ev = "Capacity telemetry not provided"
    else:
        cap_pts = 0.0
        cap_str = "N/A"
        if cap_usd is not None and float(cap_usd) > 0.0:
            cu = float(cap_usd)
            cap_str = f"${cu:,.0f}"
            if 500_000.0 <= cu <= 50_000_000.0:
                cap_pts = 30.0
            elif cu < 500_000.0:
                cap_pts = (cu / 500_000.0) * 30.0
            elif cu <= 250_000_000.0:
                cap_pts = 30.0 - ((cu - 50_000_000.0) / 200_000_000.0) * 15.0
            else:
                cap_pts = 15.0
        if sc_raw is not None:
            sc_01 = _norm_01(float(sc_raw))
            if cap_usd is not None and float(cap_usd) > 0.0:
                cap_score = _clamp_100(sc_01 * 70.0 + cap_pts)
            else:
                cap_score = _clamp_100(sc_01 * 100.0)
            sc_str = f"{sc_01:.2f}"
        else:
            cap_score = _clamp_100((cap_pts / 30.0) * 100.0)
            sc_str = "N/A"
        cap_ev = f"small_cap_adv={sc_str}, est_capacity={cap_str}"

    # 5. Adaptive Edge
    decay_alert = bool(metrics_13.get("performance_decay_alert", False))
    uplift_pts = float(np.clip((float(meta_uplift_sharpe) + 0.1) / 0.9, 0.0, 1.0)) * 35.0
    decay_pts = 10.0 if decay_alert else 35.0
    if challenger_win_rate is not None:
        wr_01 = _norm_01(float(challenger_win_rate))
        wr_pts = wr_01 * 30.0
        adapt_score = _clamp_100(uplift_pts + decay_pts + wr_pts)
        wr_str = f"{wr_01 * 100.0:.1f}%"
    else:
        adapt_score = _clamp_100((uplift_pts + decay_pts) / 70.0 * 100.0)
        wr_str = "N/A"
    adapt_ev = (
        f"meta_sharpe_uplift={float(meta_uplift_sharpe):+.2f}, "
        f"challenger_win_rate={wr_str}, decay_alert={decay_alert}"
    )

    scores = [info_score, anal_score, struct_score, cap_score, adapt_score]
    return {
        "information_edge": {"score": info_score, "evidence": info_ev},
        "analytical_edge": {"score": anal_score, "evidence": anal_ev},
        "structural_edge": {"score": struct_score, "evidence": struct_ev},
        "capacity_edge": {"score": cap_score, "evidence": cap_ev},
        "adaptive_edge": {"score": adapt_score, "evidence": adapt_ev},
        "composite_edge_score": round(float(np.mean(scores)), 2),
    }
