"""Phase 6 Strictly Causal Self-Healing Meta-Brain & Covariance Vol-Targeted Routers.

Every strategy in this module obeys strict prefix-invariance causality:
  - Day `t` weights, shadow hibernation states, contextual EWMA skill estimates,
    macro regime tilts, 20d/60d covariance volatility forecasts, and drawdown /
    equity-slope throttles use ONLY observations strictly from days `0..t-1`
    and macro records with `available_ts_ns < day_ids[t]`.
  - Genuine Cash mode: hibernated sleeves drop to `0.0` (no forced floor) and
    unallocated weight remains in Cash (`cash_share_t = max(0.0, 1.0 - sum(w_eff))`).
  - Portfolio volatility is estimated on the normalized active shape `w_norm`
    so Cash hibernation genuinely reduces realized risk instead of re-levering
    surviving sleeves to `max_scale`.
  - ZERO artificial daily loss clipping (`pause_next_day_thresh` only stands flat on day `t+1`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase3_router import _summarize_daily_series
from xau_factory.adaptive.phase4_engine import _build_causal_macro_states
from xau_factory.adaptive.phase5_engine import _smooth_dd_multiplier

_FLAGSHIP_MACRO_TILTS: dict[str, dict[str, float]] = {
    "RATE_HIKE_DOLLAR_SURGE": {
        "FX_Major": 1.25,
        "Energy": 1.20,
        "Metals": 1.15,
        "FX_Carry": 0.85,
        "US_Index": 0.70,
        "Crypto": 0.70,
    },
    "HIGH_VIX_STRESS": {
        "FX_Major": 1.20,
        "Metals": 1.20,
        "Energy": 1.10,
        "FX_Carry": 0.80,
        "US_Index": 0.65,
        "Crypto": 0.65,
    },
    "RISK_ON_EXPANSION": {
        "Crypto": 1.15,
        "US_Index": 1.10,
        "Energy": 1.05,
        "FX_Carry": 1.05,
        "Metals": 0.95,
        "FX_Major": 0.95,
    },
    "NEUTRAL": {},
}

_EXP3_MACRO_TILTS: dict[str, dict[str, float]] = {
    "RATE_HIKE_DOLLAR_SURGE": {
        "FX_Major": 1.35,
        "Energy": 1.25,
        "Metals": 1.15,
        "FX_Carry": 0.80,
        "US_Index": 0.65,
        "Crypto": 0.65,
    },
    "HIGH_VIX_STRESS": {
        "FX_Major": 1.25,
        "Metals": 1.25,
        "Energy": 1.10,
        "FX_Carry": 0.75,
        "US_Index": 0.65,
        "Crypto": 0.65,
    },
    "RISK_ON_EXPANSION": {
        "Crypto": 1.20,
        "US_Index": 1.15,
        "Energy": 1.10,
        "FX_Carry": 1.05,
        "Metals": 0.95,
        "FX_Major": 0.90,
    },
    "NEUTRAL": {},
}


def _cov_portfolio_vol(
    mat: np.ndarray,
    t: int,
    w_norm: np.ndarray,
    target_daily_vol: float,
) -> float:
    """Strictly causal max(20d, 60d) covariance-based daily portfolio volatility forecast.

    Uses ONLY returns strictly prior to day `t` (`mat[max(0, t - win):t]`).
    """
    if t < 15:
        return target_daily_vol
    idx = np.flatnonzero(w_norm > 0.0)
    if len(idx) == 0:
        return 1e-4
    w_sub = w_norm[idx]

    vols: list[float] = []
    for win in (20, 60):
        lb = max(0, t - win)
        x = mat[lb:t, idx]
        m = x.shape[0]
        if m > 5:
            xc = x - np.mean(x, axis=0, keepdims=True)
            cov = (xc.T @ xc) / float(m - 1)
            var = float(w_sub @ cov @ w_sub)
            vols.append(math.sqrt(max(var, 0.0)))
        else:
            vols.append(target_daily_vol)
    return max(vols[0], vols[1], 1e-4)


def _empty_router_result(include_cash: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "daily_returns": np.zeros(0, dtype=np.float64),
        "day_ids": np.zeros(0, dtype=np.int64),
        "equity_fixed": np.zeros(0, dtype=np.float64),
        "equity_comp": np.zeros(0, dtype=np.float64),
        "scales": np.zeros(0, dtype=np.float64),
        "weight_history": pd.DataFrame(),
        "macro_regime_history": [],
        "summary": {},
        "annual_years": [],
    }
    if include_cash:
        out["cash_share_history"] = np.zeros(0, dtype=np.float64)
    return out


def simulate_causal_self_healing_meta_brain(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    target_ann_vol: float = 0.21,
    max_scale: float = 5.2,
    obs_per_year_est: float = 330.0,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 6 router: contextual EWMA shadow hibernation, genuine Cash mode,
    gentle FRED macro tilts, 20d/60d covariance vol targeting, and smooth DD + EMA25 throttle.
    """
    if daily_df.empty or not cols:
        return _empty_router_result(include_cash=True)

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    w0 = np.array([max(init_weights.get(c, 1.0 / n_cols), 1e-6) for c in cols], dtype=np.float64)
    w0 /= np.sum(w0)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]

    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    decay = 0.96
    ctx_sum: dict[tuple[int, str], float] = {}
    ctx_sum2: dict[tuple[int, str], float] = {}
    ctx_w: dict[tuple[int, str], float] = {}
    ctx_count: dict[tuple[int, str], int] = {}

    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    cash_hist = np.zeros(n_days, dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)

    eq_track = 1.0
    pk_track = 1.0
    eq_ema25 = 1.0
    alpha_ema25 = 2.0 / (25.0 + 1.0)
    paused_days = 0
    hibernated_sleeve_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)

    for t in range(n_days):
        # Strictly causal contextual EWMA update from closed day t-1 returns
        if t > 0:
            m_prev = str(macro_states[t - 1])
            d_prev = day_ids[t - 1]
            for j in range(n_cols):
                if d_prev >= starts[j]:
                    key = (j, m_prev)
                    r_prev = float(mat[t - 1, j])
                    ctx_sum[key] = ctx_sum.get(key, 0.0) * decay + r_prev
                    ctx_sum2[key] = ctx_sum2.get(key, 0.0) * decay + r_prev * r_prev
                    ctx_w[key] = ctx_w.get(key, 0.0) * decay + 1.0
                    ctx_count[key] = ctx_count.get(key, 0) + 1

        m_st = str(macro_states[t])
        tmap = _FLAGSHIP_MACRO_TILTS.get(m_st, {})
        active_t = day_ids[t] >= starts
        w_raw = np.zeros(n_cols, dtype=np.float64)

        # Normalize prior across currently active sleeves so unborn sleeves don't create false cash drag
        w0_act_sum = float(np.sum(np.where(active_t, w0, 0.0)))
        if w0_act_sum > 1e-12:
            lb45 = max(0, t - 45)
            for j in range(n_cols):
                if not active_t[j]:
                    continue
                w0_j = w0[j] / w0_act_sum

                # Strictly causal rolling 45d Sharpe over active prior days [lb45:t)
                active_lb = day_ids[lb45:t] >= starts[j]
                r45 = mat[lb45:t, j][active_lb]
                n45 = len(r45)
                if n45 >= 15:
                    mu45 = float(np.mean(r45))
                    sd45 = float(np.std(r45, ddof=1))
                    if sd45 > 1e-12:
                        sr45 = mu45 / sd45 * math.sqrt(obs_per_year_est)
                    else:
                        sr45 = 0.0 if mu45 <= 0.0 else 1.0
                else:
                    sr45 = None

                # Contextual (sleeve_idx, macro_state[t]) EWMA mean/std strictly from days 0..t-1
                key = (j, m_st)
                c_obs = ctx_count.get(key, 0)
                if c_obs > 0:
                    w_tot = max(ctx_w[key], 1e-12)
                    ewma_mean = ctx_sum[key] / w_tot
                    ewma_var = max(ctx_sum2[key] / w_tot - ewma_mean * ewma_mean, 0.0)
                    ewma_std = math.sqrt(ewma_var)
                else:
                    ewma_mean = 0.0
                    ewma_std = 0.0

                bleed_45 = (sr45 is not None) and (sr45 <= 0.0)
                bleed_ctx = (c_obs >= 10) and (ewma_mean <= -0.0003)

                if bleed_45 or bleed_ctx:
                    edge_mult = 0.0
                    hibernated_sleeve_days += 1
                else:
                    sr_mult = 1.0 if sr45 is None else float(np.clip(0.60 + 0.40 * sr45, 0.25, 1.25))
                    if c_obs >= 10:
                        ctx_tstat = (ewma_mean / max(ewma_std, 1e-4)) if ewma_std > 1e-12 else (1.0 if ewma_mean > 0.0 else 0.0)
                        ctx_mult = float(np.clip(1.0 + 0.30 * ctx_tstat, 0.60, 1.15))
                    else:
                        ctx_mult = 1.0
                    edge_mult = min(sr_mult * ctx_mult, 1.25)

                macro_tilt = tmap.get(classes[j], 1.0)
                w_raw[j] = w0_j * max(0.0, edge_mult) * macro_tilt

        # Normalize ONLY when sum > 1.0; otherwise hold genuine Cash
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
            # Estimate portfolio vol on normalized active shape so Cash genuinely de-risks
            w_norm = w_eff / sw
            base_r_t = float(np.dot(w_norm, mat[t]))
            if t >= 15:
                port_vol_est = _cov_portfolio_vol(mat, t, w_norm, target_daily_vol)
                vol_scale = float(np.clip(target_daily_vol / port_vol_est, 0.25, max_scale))
            else:
                vol_scale = 1.0

            cur_dd = max(0.0, (pk_track - eq_track) / max(pk_track, 1e-9))
            dd_mult = _smooth_dd_multiplier(cur_dd)
            slope_mult = 0.70 if eq_track < eq_ema25 else 1.0
            eff_scale = vol_scale * sw * dd_mult * slope_mult
            scales[t] = eff_scale

            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                # Zero artificial daily loss clipping
                port_ret[t] = base_r_t * eff_scale
                if pause_next_day_thresh is not None and port_ret[t] <= pause_next_day_thresh:
                    skip_next = True

        eq_track += port_ret[t]
        if eq_track > pk_track:
            pk_track = eq_track
        eq_ema25 = alpha_ema25 * eq_track + (1.0 - alpha_ema25) * eq_ema25

    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap)
    summary["mean_cash_share_pct"] = round(float(np.mean(cash_hist) * 100.0), 2)
    summary["max_cash_share_pct"] = round(float(np.max(cash_hist) * 100.0), 2)
    summary["hibernated_sleeve_days"] = int(hibernated_sleeve_days)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0)),
        "scales": scales,
        "cash_share_history": cash_hist,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_cov_voltarget_exp3(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 4.5,
    target_ann_vol: float = 0.22,
    max_scale: float = 5.2,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.02,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.015,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Phase 5 macro-crisis EXP3 upgraded with rolling 20d/60d covariance portfolio vol targeting."""
    if daily_df.empty or not cols:
        return _empty_router_result(include_cash=False)

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    w0 = np.array([max(init_weights.get(c, 1.0 / n_cols), 1e-6) for c in cols], dtype=np.float64)
    w0 /= np.sum(w0)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]

    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    w_state = w0.copy()
    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)

    eq_track = 1.0
    pk_track = 1.0
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)

    for t in range(n_days):
        if t > 0:
            prev_active = day_ids[t - 1] >= starts
            r_prev = np.clip(mat[t - 1], -0.04, 0.04)
            w_state = w_state * np.where(prev_active, np.exp(eta * r_prev), 1.0)
            w_state /= max(float(np.sum(w_state)), 1e-12)
            w_state = (1.0 - reversion_alpha) * w_state + reversion_alpha * w0
            w_state = np.clip(w_state, min_w_floor, max_w_cap)
            w_state /= max(float(np.sum(w_state)), 1e-12)

        m_st = str(macro_states[t])
        active_t = day_ids[t] >= starts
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
            cur_dd = max(0.0, (pk_track - eq_track) / max(pk_track, 1e-9))
            dd_mult = _smooth_dd_multiplier(cur_dd)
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

        eq_track += port_ret[t]
        if eq_track > pk_track:
            pk_track = eq_track

    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap)
    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0)),
        "scales": scales,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_regime_sharpe_rp(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    lookback: int = 60,
    target_ann_vol: float = 0.21,
    max_scale: float = 5.2,
    obs_per_year_est: float = 330.0,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Rolling positive-Sharpe inverse-vol risk parity with genuine shadow hibernation to Cash
    and rolling 20d/60d covariance portfolio volatility targeting.
    """
    if daily_df.empty or not cols:
        return _empty_router_result(include_cash=True)

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    w0 = np.array([max(init_weights.get(c, 1.0 / n_cols), 1e-6) for c in cols], dtype=np.float64)
    w0 /= np.sum(w0)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]

    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    cash_hist = np.zeros(n_days, dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)

    eq_track = 1.0
    pk_track = 1.0
    paused_days = 0
    hibernated_sleeve_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)

    for t in range(n_days):
        m_st = str(macro_states[t])
        tmap = _FLAGSHIP_MACRO_TILTS.get(m_st, {})
        active_t = day_ids[t] >= starts
        n_active = int(np.sum(active_t))
        w_eff = np.zeros(n_cols, dtype=np.float64)

        if n_active > 0:
            lb = max(0, t - lookback)
            warm_scores = np.zeros(n_cols, dtype=np.float64)
            pos_scores = np.zeros(n_cols, dtype=np.float64)
            n_warm = 0
            n_pos = 0

            for j in range(n_cols):
                if not active_t[j]:
                    continue
                active_lb = day_ids[lb:t] >= starts[j]
                rj = mat[lb:t, j][active_lb]
                if len(rj) < 15:
                    warm_scores[j] = w0[j] * tmap.get(classes[j], 1.0)
                    n_warm += 1
                    continue
                mu = float(np.mean(rj))
                sd = float(np.std(rj, ddof=1))
                if sd > 1e-12:
                    sr = mu / sd * math.sqrt(obs_per_year_est)
                else:
                    sr = 0.0 if mu <= 0.0 else 1.0
                if sr <= 0.0:
                    hibernated_sleeve_days += 1
                else:
                    inv_vol = 1.0 / max(sd, 1e-4)
                    pos_scores[j] = sr * inv_vol * tmap.get(classes[j], 1.0)
                    n_pos += 1

            warm_sum = float(np.sum(warm_scores))
            pos_sum = float(np.sum(pos_scores))
            if n_warm > 0 and warm_sum > 1e-12:
                w_eff += (warm_scores / warm_sum) * (float(n_warm) / float(n_active))
            if n_pos > 0 and pos_sum > 1e-12:
                w_eff += (pos_scores / pos_sum) * (float(n_pos) / float(n_active))

        sw = float(np.sum(w_eff))
        if sw > 1.0:
            w_eff = w_eff / sw
            sw = 1.0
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

            cur_dd = max(0.0, (pk_track - eq_track) / max(pk_track, 1e-9))
            dd_mult = _smooth_dd_multiplier(cur_dd)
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

        eq_track += port_ret[t]
        if eq_track > pk_track:
            pk_track = eq_track

    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap)
    summary["mean_cash_share_pct"] = round(float(np.mean(cash_hist) * 100.0), 2)
    summary["max_cash_share_pct"] = round(float(np.max(cash_hist) * 100.0), 2)
    summary["hibernated_sleeve_days"] = int(hibernated_sleeve_days)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0)),
        "scales": scales,
        "cash_share_history": cash_hist,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_moe_brain_blend(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    w_a: float = 0.50,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Strictly causal daily return blend of two aligned causal router outputs."""
    day_ids = res_a["day_ids"]
    r_a = res_a["daily_returns"]
    r_b = res_b["daily_returns"]
    if len(day_ids) == 0:
        return {
            "daily_returns": np.zeros(0, dtype=np.float64),
            "day_ids": np.zeros(0, dtype=np.int64),
            "equity_fixed": np.zeros(0, dtype=np.float64),
            "equity_comp": np.zeros(0, dtype=np.float64),
            "summary": {},
            "annual_years": [],
        }
    if not np.array_equal(day_ids, res_b["day_ids"]):
        sb = pd.Series(r_b, index=res_b["day_ids"]).reindex(day_ids, fill_value=0.0).to_numpy(np.float64)
    else:
        sb = r_b
    wa = float(w_a)
    wb = 1.0 - wa
    port_ret = wa * r_a + wb * sb
    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=0, initial_cap=initial_cap)
    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0)),
        "summary": summary,
        "annual_years": annual_rows,
    }
