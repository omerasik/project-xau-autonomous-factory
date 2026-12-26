"""Causal Multi-Asset Prop-Firm Portfolio Engine & Rolling Challenge Simulator.

Strictly enforces zero lookahead and zero artificial loss clipping:
  - Sleeve selection, pairwise correlation filtering, inverse-vol weights, and
    risk scaling factors are ALL fit strictly inside Discovery (<= 2021-12-31).
  - Daily returns are exact uncapped sums of Exact Decimal sleeve MtM returns
    (never artificially clipped at a circuit-breaker threshold!).
  - Rolling Prop-Firm Challenge Simulator evaluates BOTH static (FTMO) and
    trailing overall drawdown rules across Phase 1 (+10%) and Phase 2 (+5%).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.backtest.models import BacktestResult


def get_sleeve_start_days(sleeve_results: dict[str, BacktestResult]) -> dict[str, int]:
    """Return earliest active UTC epoch day_id for each sleeve with daily data."""
    out: dict[str, int] = {}
    for name, res in sleeve_results.items():
        if len(res.daily_day_ids) == 0:
            continue
        out[name] = int(np.min(res.daily_day_ids))
    return out


def align_sleeve_daily_returns(
    sleeve_results: dict[str, BacktestResult],
    mask_pre_start: bool = False,
) -> pd.DataFrame:
    """Align daily fixed-base (1% risk/trade) MtM returns by UTC epoch day_id.

    When `mask_pre_start=True`, days strictly before a sleeve's first active day
    are set to NaN (so volatility & correlation aren't diluted by pre-history zeros),
    while days on/after its first active day are filled with 0.0.
    """
    frames: dict[str, pd.Series] = {}
    starts: dict[str, int] = {}
    for name, res in sleeve_results.items():
        if len(res.daily_day_ids) == 0:
            continue
        dids = res.daily_day_ids.astype(np.int64)
        s = pd.Series(res.daily_returns_fixed, index=dids, name=name)
        s = s.groupby(level=0).sum()
        frames[name] = s
        starts[name] = int(s.index.min())
    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(frames).sort_index()
    if mask_pre_start:
        idx_vals = df.index.to_numpy(np.int64)
        for name in df.columns:
            col = df[name].to_numpy(np.float64, copy=True)
            pre_mask = idx_vals < starts[name]
            active_mask = ~pre_mask
            col[active_mask & np.isnan(col)] = 0.0
            col[pre_mask] = np.nan
            df[name] = col
    else:
        df = df.fillna(0.0)
    return df


def select_uncorrelated_sleeves_discovery(
    disc_daily: pd.DataFrame,
    sleeve_scores: dict[str, float],
    sleeve_assets: dict[str, str],
    max_corr: float = 0.35,
    max_sleeves: int = 12,
    max_per_asset: int = 2,
) -> list[str]:
    """Greedy diversification selector strictly on Discovery daily returns."""
    ranked = sorted(
        [
            c for c in disc_daily.columns
            if c in sleeve_scores and disc_daily[c].dropna().std(ddof=1) > 1e-12
        ],
        key=lambda c: sleeve_scores[c],
        reverse=True,
    )
    corr = disc_daily[ranked].corr(min_periods=60).fillna(0.0)
    selected: list[str] = []
    asset_cnt: dict[str, int] = {}
    for cand in ranked:
        asset = sleeve_assets.get(cand, cand.split("_")[0])
        if asset_cnt.get(asset, 0) >= max_per_asset:
            continue
        if any(abs(float(corr.loc[cand, sel])) >= max_corr for sel in selected):
            continue
        selected.append(cand)
        asset_cnt[asset] = asset_cnt.get(asset, 0) + 1
        if len(selected) >= max_sleeves:
            break
    return selected


def fit_inv_vol_weights_discovery(disc_daily: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """Annualized inverse-volatility weights fit strictly on active Discovery daily returns."""
    inv: dict[str, float] = {}
    for c in cols:
        s = disc_daily[c].dropna()
        if len(s) < 20:
            inv[c] = 0.0
            continue
        elapsed_yrs = max((int(s.index[-1]) - int(s.index[0]) + 1) / 365.25, 0.25)
        obs_per_yr = len(s) / elapsed_yrs
        ann_vol = float(s.std(ddof=1)) * math.sqrt(obs_per_yr)
        inv[c] = (1.0 / ann_vol) if ann_vol > 1e-9 else 0.0
    tot = sum(inv.values())
    if tot <= 0.0:
        return {c: 1.0 / max(len(cols), 1) for c in cols}
    return {c: v / tot for c, v in inv.items()}


def _compute_dd_metrics(daily_ret: np.ndarray, init_cap: float = 100_000.0) -> tuple[float, float, float]:
    """Return (max_dd_static_pct, max_dd_trailing_pct, worst_day_pct) on fixed-base equity."""
    if len(daily_ret) == 0:
        return 0.0, 0.0, 0.0
    eq = init_cap * (1.0 + np.cumsum(daily_ret))
    # Static drawdown relative to initial capital (FTMO-style floor)
    min_eq = float(np.min(eq))
    static_dd = max(0.0, (init_cap - min_eq) / init_cap * 100.0)
    # Trailing drawdown relative to running high-water mark (relative to initial_cap for fixed risk)
    pk = np.maximum.accumulate(np.maximum(eq, init_cap))
    trail_dd = float(np.max((pk - eq) / init_cap * 100.0))
    worst_day = float(np.min(daily_ret) * 100.0)
    return static_dd, trail_dd, worst_day


def simulate_prop_portfolio(
    daily_df: pd.DataFrame,
    cols: list[str],
    weights: dict[str, float],
    risk_scale: float = 1.0,
    pause_next_day_thresh: float | None = None,
    initial_cap: float = 100_000.0,
    active_start_days: dict[str, int] | None = None,
    max_active_boost: float = 1.6,
) -> dict[str, Any]:
    """Exact uncapped portfolio simulation (never fake-clips intraday losses!).

    If `pause_next_day_thresh` (e.g. -0.025) is set, after a day closes <= threshold
    we strictly stand flat on the *following* day (100% causal cooldown, zero fake capping!).
    If `active_start_days` is provided, day-t active sleeve weights are scaled by
    `min(max_active_boost, sqrt(sum_all_w2 / sum_active_w2))` (100% causal availability scaling).
    """
    if daily_df.empty or not cols:
        return {"daily_returns": np.zeros(0), "day_ids": np.zeros(0, dtype=np.int64), "summary": {}, "annual_years": []}

    day_ids = daily_df.index.to_numpy(np.int64)
    w_vec = np.array([weights[c] for c in cols], dtype=np.float64) * float(risk_scale)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    if active_start_days is not None:
        start_arr = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
        active_mat = (day_ids[:, None] >= start_arr[None, :]).astype(np.float64)
        w2 = w_vec ** 2
        sum_all_w2 = float(np.sum(w2))
        sum_act_w2 = active_mat @ w2
        boost = np.zeros(len(day_ids), dtype=np.float64)
        nz = sum_act_w2 > 1e-18
        boost[nz] = np.minimum(float(max_active_boost), np.sqrt(sum_all_w2 / sum_act_w2[nz]))
        raw_port = ((mat * active_mat) @ w_vec) * boost
    else:
        raw_port = mat @ w_vec

    # Apply strictly causal next-day pause if requested (never clips day t itself!)
    port_ret = raw_port.copy()
    paused_days = 0
    if pause_next_day_thresh is not None:
        skip_next = False
        for i in range(len(port_ret)):
            if skip_next:
                port_ret[i] = 0.0
                paused_days += 1
                skip_next = False
            elif port_ret[i] <= pause_next_day_thresh:
                skip_next = True

    dt = pd.to_datetime(day_ids * 86400, unit="s", utc=True)
    years = dt.year.to_numpy()
    uniq_yrs = sorted(set(years.tolist()))
    annual_rows: list[dict[str, Any]] = []
    for yr in uniq_yrs:
        m = years == yr
        ry = port_ret[m]
        yr_days = day_ids[m]
        elapsed_y = max((int(yr_days[-1]) - int(yr_days[0]) + 1) / 365.25, 0.1)
        obs_per_yr_y = len(ry) / elapsed_y
        sd = float(np.std(ry, ddof=1)) if len(ry) > 1 else 0.0
        sh = float(np.mean(ry) / sd * math.sqrt(obs_per_yr_y)) if sd > 1e-12 else 0.0
        eq_y = np.cumsum(ry)
        pk_y = np.maximum.accumulate(np.maximum(eq_y, 0.0))
        dd_y = float(np.max(pk_y - eq_y) * 100.0) if len(ry) > 0 else 0.0
        ret_fix = float(np.sum(ry) * 100.0)
        ret_cmp = float((np.prod(np.maximum(1.0 + ry, 0.0)) - 1.0) * 100.0)
        annual_rows.append({
            "year": int(yr),
            "fixed_return_pct": round(ret_fix, 2),
            "comp_return_pct": round(ret_cmp, 2),
            "sharpe_ddof1": round(sh, 3),
            "max_dd_fixed_pct": round(dd_y, 2),
            "worst_day_pct": round(float(np.min(ry) * 100.0), 2),
            "met_25pct": bool(ret_fix >= 25.0),
        })

    elapsed_yrs = max((int(day_ids[-1]) - int(day_ids[0]) + 1) / 365.25, 1.0 / 365.25)
    obs_per_yr = len(port_ret) / elapsed_yrs
    sd_all = float(np.std(port_ret, ddof=1)) if len(port_ret) > 1 else 0.0
    sh_all = float(np.mean(port_ret) / sd_all * math.sqrt(obs_per_yr)) if sd_all > 1e-12 else 0.0
    eq_fix = initial_cap * (1.0 + np.cumsum(port_ret))
    eq_cmp = initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0))
    pk_fix = np.maximum.accumulate(np.maximum(eq_fix, initial_cap))
    mdd_trail_pct = float(np.max((pk_fix - eq_fix) / pk_fix * 100.0))
    mdd_static_pct, mdd_trail_init_pct, worst_day = _compute_dd_metrics(port_ret, initial_cap)
    n_yrs = max(len(uniq_yrs), 1)
    tot_ret_pct = float(np.sum(port_ret) * 100.0)
    mean_ann_pct = tot_ret_pct / elapsed_yrs
    cagr_pct = float(((max(float(eq_cmp[-1]), 1.0) / initial_cap) ** (1.0 / elapsed_yrs) - 1.0) * 100.0)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": eq_fix,
        "equity_comp": eq_cmp,
        "paused_days": paused_days,
        "annual_years": annual_rows,
        "summary": {
            "n_days": int(len(port_ret)),
            "n_years": int(n_yrs),
            "elapsed_years": round(elapsed_yrs, 3),
            "obs_per_year": round(obs_per_yr, 2),
            "total_return_fixed_pct": round(tot_ret_pct, 2),
            "mean_annual_return_fixed_pct": round(mean_ann_pct, 2),
            "cagr_comp_pct": round(cagr_pct, 2),
            "final_equity_fixed": round(float(eq_fix[-1]), 2),
            "final_equity_comp": round(float(eq_cmp[-1]), 2),
            "sharpe_ddof1": round(sh_all, 4),
            "max_dd_pct_peak_to_trough": round(mdd_trail_pct, 2),
            "max_dd_pct_init_scaled_trail": round(mdd_trail_init_pct, 2),
            "max_dd_pct_static_from_start": round(mdd_static_pct, 2),
            "worst_day_pct": round(worst_day, 2),
            "days_lt_minus_5pct": int(np.sum(port_ret <= -0.05)),
            "years_ge_25pct": int(sum(1 for r in annual_rows if r["met_25pct"])),
            "years_positive": int(sum(1 for r in annual_rows if r["fixed_return_pct"] > 0.0)),
            "paused_days": paused_days,
        },
    }


def run_rolling_prop_challenge(
    daily_rets: np.ndarray,
    target_p1: float = 0.10,
    target_p2: float = 0.05,
    max_daily_dd: float = 0.05,
    max_overall_dd: float = 0.10,
    trailing: bool = False,
    start_step_days: int = 10,
    max_days_per_phase: int = 180,
) -> dict[str, Any]:
    """Simulate rolling $100k prop-firm evaluations (FTMO/FundedNext rules).

    Each challenge starts on index `s` in `range(0, n - 30, start_step_days)`:
      - Phase 1: reach +target_p1 before daily loss <= -max_daily_dd OR overall DD >= max_overall_dd.
      - Phase 2 (immediately after Phase 1 pass): fresh balance, reach +target_p2 under same rules.
    """
    n = len(daily_rets)
    if n < 30:
        return {"n_challenges": 0, "p1_pass_rate_pct": 0.0, "p1_p2_pass_rate_pct": 0.0}

    def _run_phase(start_i: int, target: float) -> tuple[str, int]:
        eq = 1.0
        peak = 1.0
        limit_i = min(n, start_i + max_days_per_phase)
        for i in range(start_i, limit_i):
            r = float(daily_rets[i])
            if r <= -max_daily_dd:
                return "FAIL_DAILY", i + 1
            eq += r
            if eq > peak:
                peak = eq
            dd = (peak - eq) if trailing else (1.0 - eq)
            if dd >= max_overall_dd:
                return "FAIL_OVERALL", i + 1
            if (eq - 1.0) >= target:
                return "PASS", i + 1
        return "TIMEOUT", limit_i

    p1_pass = p12_pass = fail_daily = fail_overall = timeout = 0
    days_p1: list[int] = []
    days_tot: list[int] = []
    n_ch = 0
    for s in range(0, n - 30, start_step_days):
        n_ch += 1
        st1, e1 = _run_phase(s, target_p1)
        if st1 == "PASS":
            p1_pass += 1
            days_p1.append(e1 - s)
            st2, e2 = _run_phase(e1, target_p2)
            if st2 == "PASS":
                p12_pass += 1
                days_tot.append(e2 - s)
            elif st2 == "FAIL_DAILY":
                fail_daily += 1
            elif st2 == "FAIL_OVERALL":
                fail_overall += 1
            else:
                timeout += 1
        elif st1 == "FAIL_DAILY":
            fail_daily += 1
        elif st1 == "FAIL_OVERALL":
            fail_overall += 1
        else:
            timeout += 1

    return {
        "mode": "TRAILING_DD" if trailing else "STATIC_DD",
        "n_challenges": n_ch,
        "p1_pass_rate_pct": round(100.0 * p1_pass / max(n_ch, 1), 2),
        "p1_p2_pass_rate_pct": round(100.0 * p12_pass / max(n_ch, 1), 2),
        "fail_daily_dd_count": fail_daily,
        "fail_overall_dd_count": fail_overall,
        "timeout_count": timeout,
        "median_days_p1_pass": int(np.median(days_p1)) if days_p1 else None,
        "median_days_p1_p2_pass": int(np.median(days_tot)) if days_tot else None,
    }
