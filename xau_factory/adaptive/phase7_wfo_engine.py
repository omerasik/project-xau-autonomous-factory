"""Phase 7 Nested Walk-Forward Self-Rebuilding Portfolio & Compounding-DD Hard-Truth Engine.

Fixes BOTH structural weaknesses exposed by the Phase 6 audit:
  1. Scale-invariant multiplicative (compounding) drawdown control:
     - Tracks `eq_comp *= max(1.0 + port_ret[t], 1e-6)` and throttles on TRUE
       `(pk_comp - eq_comp) / pk_comp`, so a -6% drop after +600R growth triggers
       the exact same risk brake as a -6% drop on day 1!
     - Reports BOTH fixed-base `max_dd_pct_peak_to_trough` AND honest
       `max_dd_pct_compounding` + `worst_180d_dd_pct_comp`.
  2. Annual Nested Walk-Forward causal roster rebuilding (5-day purge before Y-01-01):
     - Eliminates frozen 2004-2021 roster decay by rotating out structurally broken
       sleeves using ONLY expanding/trailing data strictly `<= cutoff`.

Strictly causal (exact prefix invariance `atol=1e-12`), ZERO artificial daily loss clipping.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase3_router import _summarize_daily_series
from xau_factory.adaptive.phase4_engine import _build_causal_macro_states
from xau_factory.adaptive.phase6_meta_brain import (
    _EXP3_MACRO_TILTS,
    _FLAGSHIP_MACRO_TILTS,
    _cov_portfolio_vol,
)
from xau_factory.portfolio.prop_portfolio import fit_inv_vol_weights_discovery
from xau_factory.search.pbo_optimizer import select_balanced_low_pbo_sleeves_discovery


def compute_compounding_dd_metrics(port_ret: np.ndarray) -> dict[str, float]:
    """Compute true multiplicative compounding max drawdown and worst 180-day fresh-account DD."""
    if len(port_ret) == 0:
        return {"max_dd_pct_compounding": 0.0, "worst_180d_dd_pct_comp": 0.0}
    r = np.asarray(port_ret, dtype=np.float64)
    eq_comp = np.cumprod(np.maximum(1.0 + r, 1e-6))
    pk_comp = np.maximum.accumulate(np.maximum(eq_comp, 1.0))
    max_dd = float(np.max((pk_comp - eq_comp) / pk_comp * 100.0))

    eq0 = np.concatenate(([1.0], eq_comp))
    n = len(r)
    win = 180
    if n <= win:
        worst_180 = max_dd
    else:
        worst_180 = 0.0
        for s in range(0, n - win + 1):
            base = eq0[s]
            if base <= 1e-12:
                continue
            sub = eq0[s : s + win + 1] / base
            pk = np.maximum.accumulate(sub)
            dd = float(np.max((pk - sub) / pk * 100.0))
            if dd > worst_180:
                worst_180 = dd
    return {
        "max_dd_pct_compounding": round(max_dd, 2),
        "worst_180d_dd_pct_comp": round(worst_180, 2),
    }


def _comp_dd_multiplier(cur_dd: float) -> float:
    """Strictly causal smooth proportional throttle on multiplicative compounding DD."""
    if cur_dd <= 0.025:
        return 1.0
    if cur_dd <= 0.055:
        return 1.0 - (cur_dd - 0.025) / 0.030 * 0.65
    if cur_dd <= 0.075:
        return 0.35 - (cur_dd - 0.055) / 0.020 * 0.20
    return 0.15


def _empty_p7_result(include_cash: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "daily_returns": np.zeros(0, dtype=np.float64),
        "day_ids": np.zeros(0, dtype=np.int64),
        "equity_fixed": np.zeros(0, dtype=np.float64),
        "equity_comp": np.zeros(0, dtype=np.float64),
        "scales": np.zeros(0, dtype=np.float64),
        "weight_history": pd.DataFrame(),
        "macro_regime_history": [],
        "roster_switches": 0,
        "summary": {},
        "annual_years": [],
    }
    if include_cash:
        out["cash_share_history"] = np.zeros(0, dtype=np.float64)
    return out


def select_causal_wfo_roster(
    full_daily_active: pd.DataFrame,
    sleeve_trades_1x: dict[str, list[tuple[int, int, int, float]]],
    sleeve_trades_c15: dict[str, list[tuple[int, float]]],
    sleeve_assets: dict[str, str],
    sleeve_classes: dict[str, str],
    active_start_days: dict[str, int],
    cutoff_day_id: int,
    cutoff_ts_ns: int,
    max_corr: float = 0.28,
    max_sleeves: int = 16,
    max_per_asset: int = 2,
    target_pbo: float = 0.25,
) -> tuple[list[str], dict[str, float], dict[str, Any]]:
    """Strictly causal annual walk-forward roster selector operating ONLY on `<= cutoff`."""
    sub_daily = full_daily_active.loc[full_daily_active.index <= int(cutoff_day_id)]
    if sub_daily.empty:
        return [], {}, {"n_eligible": 0, "pbo_long": 1.0, "pbo_overlap": 1.0, "class_distribution": {}}

    eligible: list[str] = []
    scores: dict[str, float] = {}
    t12_cut = int(cutoff_day_id) - 365
    t24_cut = int(cutoff_day_id) - 730

    for sid in sub_daily.columns:
        tr1 = [t for t in sleeve_trades_1x.get(sid, ()) if int(t[0]) <= int(cutoff_ts_ns)]
        if len(tr1) < 20:
            continue
        exp_net_r = float(sum(t[3] for t in tr1))
        if exp_net_r <= 0.0:
            continue
        tr15 = [t for t in sleeve_trades_c15.get(sid, ()) if int(t[0]) <= int(cutoff_ts_ns)]
        c15_net_r = float(sum(t[1] for t in tr15))
        if c15_net_r <= 0.0:
            continue

        s_act = sub_daily[sid].dropna()
        if len(s_act) < 20:
            continue

        # Trailing 12-month Sharpe gate: rotate out structurally broken sleeves
        s_t12 = s_act.loc[s_act.index > t12_cut]
        if len(s_t12) >= 30:
            sd12 = float(s_t12.std(ddof=1))
            if sd12 > 1e-12:
                elapsed12 = max((int(s_t12.index[-1]) - int(s_t12.index[0]) + 1) / 365.25, 0.25)
                sr12 = float(s_t12.mean() / sd12 * math.sqrt(len(s_t12) / elapsed12))
            else:
                sr12 = 0.0 if float(s_t12.mean()) <= 0.0 else 1.0
            if sr12 <= -0.35:
                continue

        # Expanding Sharpe & annualized R strictly <= cutoff
        sd_exp = float(s_act.std(ddof=1))
        if sd_exp <= 1e-12:
            continue
        elapsed_yrs = max((int(s_act.index[-1]) - int(s_act.index[0]) + 1) / 365.25, 0.25)
        obs_per_yr = len(s_act) / elapsed_yrs
        exp_sr = float(s_act.mean() / sd_exp * math.sqrt(obs_per_yr))
        exp_ann_r = exp_net_r / elapsed_yrs

        # Trailing 24-month Sharpe (falls back to expanding Sharpe if < 90 active days)
        s_t24 = s_act.loc[s_act.index > t24_cut]
        if len(s_t24) >= 90:
            sd24 = float(s_t24.std(ddof=1))
            if sd24 > 1e-12:
                elapsed24 = max((int(s_t24.index[-1]) - int(s_t24.index[0]) + 1) / 365.25, 0.25)
                t24_sr = float(s_t24.mean() / sd24 * math.sqrt(len(s_t24) / elapsed24))
            else:
                t24_sr = exp_sr
        else:
            t24_sr = exp_sr

        # Causal L/S balance strictly <= cutoff_ts_ns
        l_r = float(sum(t[3] for t in tr1 if int(t[2]) == 1))
        s_r = float(sum(t[3] for t in tr1 if int(t[2]) == -1))
        ls_bal = (min(l_r, s_r) / max(l_r, s_r)) if (l_r > 0.0 and s_r > 0.0) else 0.0

        score = (
            0.40 * exp_sr
            + 0.35 * float(np.clip(t24_sr, -1.5, 3.0))
            + 0.15 * min(max(exp_ann_r, 0.0), 35.0) / 35.0
            + 0.10 * ls_bal
        )
        eligible.append(sid)
        scores[sid] = float(score)

    if len(eligible) < 2:
        return [], {}, {"n_eligible": len(eligible), "pbo_long": 1.0, "pbo_overlap": 1.0, "class_distribution": {}}

    selected, pbo_audit = select_balanced_low_pbo_sleeves_discovery(
        sub_daily[eligible],
        scores,
        sleeve_assets,
        sleeve_classes,
        active_start_days,
        max_corr=max_corr,
        max_sleeves=max_sleeves,
        max_per_asset=max_per_asset,
        target_pbo=target_pbo,
    )
    init_weights = fit_inv_vol_weights_discovery(sub_daily, selected)
    audit = {
        "cutoff_day_id": int(cutoff_day_id),
        "n_eligible": len(eligible),
        "n_selected": len(selected),
        "pbo_long": pbo_audit["final_pbo_long"],
        "pbo_overlap": pbo_audit["final_pbo_overlap"],
        "initial_pbo_long": pbo_audit["initial_pbo_long"],
        "final_mean_oos_sr_long": pbo_audit["final_mean_oos_sr_long"],
        "class_distribution": pbo_audit["class_distribution"],
        "pbo_steps": pbo_audit["steps"],
    }
    return selected, init_weights, audit


def _normalize_schedule(
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    col_to_idx: dict[str, int],
    n_cols: int,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    sched = sorted(roster_schedule, key=lambda x: int(x[0]))
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    for start_d, r_cols, r_w0 in sched:
        mask = np.zeros(n_cols, dtype=bool)
        w0_vec = np.zeros(n_cols, dtype=np.float64)
        for c in r_cols:
            if c in col_to_idx:
                j = col_to_idx[c]
                mask[j] = True
                w0_vec[j] = max(float(r_w0.get(c, 0.0)), 1e-6)
        s = float(np.sum(w0_vec))
        if s > 0.0:
            w0_vec /= s
        out.append((int(start_d), mask, w0_vec))
    return out


def simulate_causal_wfo_cov_exp3(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 5.0,
    target_ann_vol: float = 0.24,
    max_scale: float = 5.8,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.30,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 7 router: annual WFO roster rotation + covariance vol targeting + compounding-DD brake."""
    cols = list(daily_df.columns)
    if daily_df.empty or not cols or not roster_schedule:
        return _empty_p7_result(include_cash=False)

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]

    sched = _normalize_schedule(roster_schedule, col_to_idx, n_cols)
    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)

    cur_sched_idx = -1
    roster_mask = np.zeros(n_cols, dtype=bool)
    w0_cur = np.zeros(n_cols, dtype=np.float64)
    w_state = np.zeros(n_cols, dtype=np.float64)
    roster_switches = 0

    eq_comp = 1.0
    pk_comp = 1.0
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)

    for t in range(n_days):
        # Strictly causal update of EXP3 weights from closed day t-1 (before switching roster on day t)
        if t > 0 and cur_sched_idx >= 0 and np.any(roster_mask):
            prev_active = roster_mask & (day_ids[t - 1] >= starts)
            r_prev = np.clip(mat[t - 1], -0.04, 0.04)
            w_state = np.where(
                roster_mask,
                w_state * np.where(prev_active, np.exp(eta * r_prev), 1.0),
                0.0,
            )
            sw_s = float(np.sum(w_state))
            if sw_s > 1e-12:
                w_state /= sw_s
            w_state = np.where(
                roster_mask,
                (1.0 - reversion_alpha) * w_state + reversion_alpha * w0_cur,
                0.0,
            )
            w_state = np.where(roster_mask, np.clip(w_state, min_w_floor, max_w_cap), 0.0)
            sw_s = float(np.sum(w_state))
            if sw_s > 1e-12:
                w_state /= sw_s

        # Advance schedule strictly when `start_day_id <= day_ids[t]`
        next_idx = cur_sched_idx
        while next_idx + 1 < len(sched) and sched[next_idx + 1][0] <= int(day_ids[t]):
            next_idx += 1
        if next_idx != cur_sched_idx:
            _, new_mask, new_w0 = sched[next_idx]
            if cur_sched_idx < 0:
                w_state = new_w0.copy()
            else:
                # Smooth blend: retained 50/50, newly added new_w0, dropped 0.0
                retained = roster_mask & new_mask
                added = (~roster_mask) & new_mask
                w_new = np.zeros(n_cols, dtype=np.float64)
                w_new = np.where(retained, 0.50 * w_state + 0.50 * new_w0, w_new)
                w_new = np.where(added, new_w0, w_new)
                sw_n = float(np.sum(w_new))
                w_state = (w_new / sw_n) if sw_n > 1e-12 else new_w0.copy()
                roster_switches += 1
            roster_mask = new_mask
            w0_cur = new_w0
            cur_sched_idx = next_idx

        m_st = str(macro_states[t])
        active_t = roster_mask & (day_ids[t] >= starts)
        tmap = _EXP3_MACRO_TILTS.get(m_st, {})
        tilt_vec = np.array([tmap.get(cl, 1.0) for cl in classes], dtype=np.float64)
        w_eff = np.where(active_t, w_state * tilt_vec, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        if sw <= 1e-12:
            scales[t] = 0.0
            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = 0.0
        else:
            base_r_t = float(np.dot(w_eff, mat[t]))
            if t >= 15:
                port_vol_est = _cov_portfolio_vol(mat, t, w_eff, target_daily_vol)
                vol_scale = float(np.clip(target_daily_vol / port_vol_est, 0.25, max_scale))
            else:
                vol_scale = 1.0

            macro_mult = 0.70 if m_st == "HIGH_VIX_STRESS" else 1.0
            cur_dd_comp = max(0.0, (pk_comp - eq_comp) / max(pk_comp, 1e-9))
            dd_mult = _comp_dd_multiplier(cur_dd_comp)
            eff_scale = vol_scale * macro_mult * dd_mult
            scales[t] = eff_scale

            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                # ZERO artificial daily loss clipping
                port_ret[t] = base_r_t * eff_scale
                if pause_next_day_thresh is not None and port_ret[t] <= pause_next_day_thresh:
                    skip_next = True

        eq_comp *= max(1.0 + port_ret[t], 1e-6)
        if eq_comp > pk_comp:
            pk_comp = eq_comp

    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap)
    summary.update(compute_compounding_dd_metrics(port_ret))
    summary["roster_switches"] = int(roster_switches)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 1e-6)),
        "scales": scales,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "roster_switches": int(roster_switches),
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_comp_dd_cov_exp3(
    daily_df: pd.DataFrame,
    frozen_cols: list[str],
    frozen_w0: dict[str, float],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 5.0,
    target_ann_vol: float = 0.24,
    max_scale: float = 5.8,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.30,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Clean ablation control: identical math to WFO Cov-EXP3, but frozen Discovery roster."""
    if daily_df.empty or not frozen_cols:
        return _empty_p7_result(include_cash=False)
    sched = [(int(daily_df.index[0]), list(frozen_cols), dict(frozen_w0))]
    return simulate_causal_wfo_cov_exp3(
        daily_df=daily_df,
        roster_schedule=sched,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        sleeve_classes=sleeve_classes,
        eta=eta,
        target_ann_vol=target_ann_vol,
        max_scale=max_scale,
        obs_per_year_est=obs_per_year_est,
        min_w_floor=min_w_floor,
        max_w_cap=max_w_cap,
        reversion_alpha=reversion_alpha,
        pause_next_day_thresh=pause_next_day_thresh,
        initial_cap=initial_cap,
    )


def simulate_causal_wfo_soft_bandit_cash(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    target_ann_vol: float = 0.24,
    max_scale: float = 5.8,
    obs_per_year_est: float = 330.0,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """WFO annual roster rotation + continuous sigmoid 90d soft-gating + deep-bleed Cash hibernation."""
    cols = list(daily_df.columns)
    if daily_df.empty or not cols or not roster_schedule:
        return _empty_p7_result(include_cash=True)

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]

    sched = _normalize_schedule(roster_schedule, col_to_idx, n_cols)
    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    decay = 0.96
    ctx_sum: dict[tuple[int, str], float] = {}
    ctx_w: dict[tuple[int, str], float] = {}
    ctx_count: dict[tuple[int, str], int] = {}

    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    cash_hist = np.zeros(n_days, dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)

    cur_sched_idx = -1
    roster_mask = np.zeros(n_cols, dtype=bool)
    w0_cur = np.zeros(n_cols, dtype=np.float64)
    roster_switches = 0

    eq_comp = 1.0
    pk_comp = 1.0
    paused_days = 0
    hibernated_sleeve_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)

    for t in range(n_days):
        if t > 0:
            m_prev = str(macro_states[t - 1])
            d_prev = day_ids[t - 1]
            for j in range(n_cols):
                if d_prev >= starts[j]:
                    key = (j, m_prev)
                    ctx_sum[key] = ctx_sum.get(key, 0.0) * decay + float(mat[t - 1, j])
                    ctx_w[key] = ctx_w.get(key, 0.0) * decay + 1.0
                    ctx_count[key] = ctx_count.get(key, 0) + 1

        next_idx = cur_sched_idx
        while next_idx + 1 < len(sched) and sched[next_idx + 1][0] <= int(day_ids[t]):
            next_idx += 1
        if next_idx != cur_sched_idx:
            if cur_sched_idx >= 0:
                roster_switches += 1
            _, roster_mask, w0_cur = sched[next_idx]
            cur_sched_idx = next_idx

        m_st = str(macro_states[t])
        tmap = _FLAGSHIP_MACRO_TILTS.get(m_st, {})
        active_t = roster_mask & (day_ids[t] >= starts)
        w_raw = np.zeros(n_cols, dtype=np.float64)

        w0_act_sum = float(np.sum(np.where(active_t, w0_cur, 0.0)))
        if w0_act_sum > 1e-12:
            lb90 = max(0, t - 90)
            for j in range(n_cols):
                if not active_t[j]:
                    continue
                w0_j = w0_cur[j] / w0_act_sum
                active_lb = day_ids[lb90:t] >= starts[j]
                r90 = mat[lb90:t, j][active_lb]
                if len(r90) >= 20:
                    mu90 = float(np.mean(r90))
                    sd90 = float(np.std(r90, ddof=1))
                    if sd90 > 1e-12:
                        sr90: float | None = mu90 / sd90 * math.sqrt(obs_per_year_est)
                    else:
                        sr90 = 0.0 if mu90 <= 0.0 else 1.0
                else:
                    sr90 = None

                key = (j, m_st)
                c_obs = ctx_count.get(key, 0)
                ewma_mean = (ctx_sum[key] / max(ctx_w[key], 1e-12)) if c_obs > 0 else 0.0

                deep_bleed = (
                    (sr90 is not None and sr90 <= -0.60)
                    and (c_obs >= 10 and ewma_mean <= -0.0004)
                )
                if deep_bleed:
                    gate = 0.0
                    hibernated_sleeve_days += 1
                elif sr90 is None:
                    gate = 1.0
                else:
                    z = max(-20.0, min(20.0, 2.2 * sr90))
                    gate = min(0.25 + 0.95 / (1.0 + math.exp(-z)), 1.20)

                w_raw[j] = w0_j * gate * tmap.get(classes[j], 1.0)

        sw_raw = float(np.sum(w_raw))
        if sw_raw > 1.0:
            w_eff = w_raw / sw_raw
            sw = 1.0
        else:
            w_eff = w_raw
            sw = sw_raw

        cash_share_t = max(0.0, min(1.0, 1.0 - sw))
        w_hist[t] = w_eff
        cash_hist[t] = cash_share_t

        if sw <= 1e-12:
            scales[t] = 0.0
            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = 0.0
        else:
            w_norm = w_eff / sw
            base_r_t = float(np.dot(w_norm, mat[t]))
            if t >= 15:
                port_vol_est = _cov_portfolio_vol(mat, t, w_norm, target_daily_vol)
                vol_scale = float(np.clip(target_daily_vol / port_vol_est, 0.25, max_scale))
            else:
                vol_scale = 1.0

            cur_dd_comp = max(0.0, (pk_comp - eq_comp) / max(pk_comp, 1e-9))
            dd_mult = _comp_dd_multiplier(cur_dd_comp)
            eff_scale = vol_scale * sw * dd_mult
            scales[t] = eff_scale

            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = base_r_t * eff_scale
                if pause_next_day_thresh is not None and port_ret[t] <= pause_next_day_thresh:
                    skip_next = True

        eq_comp *= max(1.0 + port_ret[t], 1e-6)
        if eq_comp > pk_comp:
            pk_comp = eq_comp

    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap)
    summary.update(compute_compounding_dd_metrics(port_ret))
    summary["mean_cash_share_pct"] = round(float(np.mean(cash_hist) * 100.0), 2)
    summary["max_cash_share_pct"] = round(float(np.max(cash_hist) * 100.0), 2)
    summary["hibernated_sleeve_days"] = int(hibernated_sleeve_days)
    summary["roster_switches"] = int(roster_switches)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 1e-6)),
        "scales": scales,
        "cash_share_history": cash_hist,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "roster_switches": int(roster_switches),
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_wfo_hybrid_ensemble(
    res_exp3: dict[str, Any],
    res_bandit: dict[str, Any],
    w_a: float = 0.65,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Strictly causal daily return blend of two aligned Phase 7 WFO routers."""
    day_ids = res_exp3["day_ids"]
    r_a = res_exp3["daily_returns"]
    r_b = res_bandit["daily_returns"]
    if len(day_ids) == 0:
        return _empty_p7_result(include_cash=False)
    if not np.array_equal(day_ids, res_bandit["day_ids"]):
        sb = pd.Series(r_b, index=res_bandit["day_ids"]).reindex(day_ids, fill_value=0.0).to_numpy(np.float64)
    else:
        sb = r_b
    wa = float(w_a)
    port_ret = wa * r_a + (1.0 - wa) * sb
    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=0, initial_cap=initial_cap)
    summary.update(compute_compounding_dd_metrics(port_ret))
    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 1e-6)),
        "summary": summary,
        "annual_years": annual_rows,
    }
