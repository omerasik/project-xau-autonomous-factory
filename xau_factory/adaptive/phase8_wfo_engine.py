"""Phase 8 Recovery-Aware Nested Walk-Forward & Compounding-DD Hard-Truth Engine.

Builds on Phase 7's 10/11 breakthrough + Colab v6's 4.32B GPU plateaus:
  - Uses scale-invariant multiplicative compounding-DD tracking (`_comp_dd_multiplier_p8`)
    with recovery headroom (`0.22` floor above 8% DD, `0.42` at 6% DD) so WFO-rotated
    fresh sleeves are not starved after a prior-year drawdown while still guarding `< 10%` CompDD.
  - Higher-diversification WFO roster (`max_corr=0.26, max_sleeves=18`) + `target_ann_vol=0.285`
    (`max_scale=6.8`) targeting `>= 30R/yr` with `CompDD <= 10%` and `WD > -5%`.
  - Strictly causal (exact prefix invariance `atol=1e-12`), ZERO daily loss clipping.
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
from xau_factory.adaptive.phase7_wfo_engine import (
    _empty_p7_result,
    _normalize_schedule,
    compute_compounding_dd_metrics,
)


def _comp_dd_multiplier_p8(cur_dd: float) -> float:
    """Strictly causal recovery-aware smooth proportional compounding-DD brake."""
    if cur_dd <= 0.030:
        return 1.0
    if cur_dd <= 0.060:
        return 1.0 - (cur_dd - 0.030) / 0.030 * 0.58  # 1.00 -> 0.42
    if cur_dd <= 0.080:
        return 0.42 - (cur_dd - 0.060) / 0.020 * 0.20  # 0.42 -> 0.22
    return 0.22


def simulate_causal_wfo_cov_exp3_p8(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 5.0,
    target_ann_vol: float = 0.285,
    max_scale: float = 6.8,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 8 router: WFO roster rotation + covariance vol targeting + recovery-aware CompDD brake."""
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

        next_idx = cur_sched_idx
        while next_idx + 1 < len(sched) and sched[next_idx + 1][0] <= int(day_ids[t]):
            next_idx += 1
        if next_idx != cur_sched_idx:
            _, new_mask, new_w0 = sched[next_idx]
            if cur_sched_idx < 0:
                w_state = new_w0.copy()
            else:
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

            macro_mult = 0.72 if m_st == "HIGH_VIX_STRESS" else 1.0
            cur_dd_comp = max(0.0, (pk_comp - eq_comp) / max(pk_comp, 1e-9))
            dd_mult = _comp_dd_multiplier_p8(cur_dd_comp)
            eff_scale = vol_scale * macro_mult * dd_mult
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


def simulate_causal_comp_dd_cov_exp3_p8(
    daily_df: pd.DataFrame,
    frozen_cols: list[str],
    frozen_w0: dict[str, float],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 5.0,
    target_ann_vol: float = 0.285,
    max_scale: float = 6.8,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Clean ablation control for Phase 8: frozen Discovery roster, identical math."""
    if daily_df.empty or not frozen_cols:
        return _empty_p7_result(include_cash=False)
    sched = [(int(daily_df.index[0]), list(frozen_cols), dict(frozen_w0))]
    return simulate_causal_wfo_cov_exp3_p8(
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


def simulate_causal_wfo_soft_bandit_cash_p8(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    target_ann_vol: float = 0.285,
    max_scale: float = 6.8,
    obs_per_year_est: float = 330.0,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Phase 8 WFO Soft-Bandit Cash router with recovery-aware CompDD brake."""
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
            dd_mult = _comp_dd_multiplier_p8(cur_dd_comp)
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
