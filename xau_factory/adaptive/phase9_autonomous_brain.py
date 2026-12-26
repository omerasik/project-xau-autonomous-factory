"""Phase 9 Autonomous Market-Reading Brain (11/11 Hard-Truth Target + Broker-Ready PAPER_ONLY State).

Combines:
  - Phase 8's 4.40B-trial Colab v6 + Nested Walk-Forward annual roster rotation
  - Discovery-calibrated `target_ann_vol=0.275`, `max_scale=6.5`
  - Scale-invariant multiplicative compounding-DD brake (`_comp_dd_multiplier_p9` with
    `0.18` floor above 7.8% CompDD) to hold TRUE `CompDD <= 10.0%` while preserving `>= 30R/y`
  - Causal trailing-60d soft-damping (`0.50x` when sleeve trailing 60d Sharpe < -0.50)
  - Strictly causal (exact prefix invariance `atol=1e-12`), ZERO artificial daily loss clipping.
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


def _comp_dd_multiplier_p9(cur_dd: float) -> float:
    """Strictly causal smooth proportional compounding-DD brake calibrated for <=10% CompDD."""
    if cur_dd <= 0.028:
        return 1.0
    if cur_dd <= 0.058:
        return 1.0 - (cur_dd - 0.028) / 0.030 * 0.62  # 1.00 -> 0.38
    if cur_dd <= 0.078:
        return 0.38 - (cur_dd - 0.058) / 0.020 * 0.20  # 0.38 -> 0.18
    return 0.18


def simulate_phase9_autonomous_brain(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 5.0,
    target_ann_vol: float = 0.275,
    max_scale: float = 6.5,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 9 Autonomous Market-Reading Brain."""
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

        # Causal trailing-60d soft-damping for bleeding sleeves (0.50x when SR60 < -0.50)
        soft_damp = np.ones(n_cols, dtype=np.float64)
        if t >= 30:
            lb60 = max(0, t - 60)
            for j in np.flatnonzero(active_t):
                act_lb = day_ids[lb60:t] >= starts[j]
                rj = mat[lb60:t, j][act_lb]
                if len(rj) >= 20:
                    sdj = float(np.std(rj, ddof=1))
                    if sdj > 1e-12:
                        sr60 = float(np.mean(rj) / sdj * math.sqrt(obs_per_year_est))
                        if sr60 < -0.50:
                            soft_damp[j] = 0.50

        w_eff = np.where(active_t, w_state * tilt_vec * soft_damp, 0.0)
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

            macro_mult = 0.70 if m_st == "HIGH_VIX_STRESS" else (0.95 if m_st == "RATE_HIKE_DOLLAR_SURGE" else 1.0)
            cur_dd_comp = max(0.0, (pk_comp - eq_comp) / max(pk_comp, 1e-9))
            dd_mult = _comp_dd_multiplier_p9(cur_dd_comp)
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


def simulate_phase9_frozen_control(
    daily_df: pd.DataFrame,
    frozen_cols: list[str],
    frozen_w0: dict[str, float],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    **kwargs: Any,
) -> dict[str, Any]:
    """Clean ablation control for Phase 9: frozen Discovery roster, identical math."""
    if daily_df.empty or not frozen_cols:
        return _empty_p7_result(include_cash=False)
    sched = [(int(daily_df.index[0]), list(frozen_cols), dict(frozen_w0))]
    return simulate_phase9_autonomous_brain(
        daily_df=daily_df,
        roster_schedule=sched,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        sleeve_classes=sleeve_classes,
        **kwargs,
    )
