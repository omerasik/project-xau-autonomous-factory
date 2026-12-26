"""Phase 5 Strictly Causal Risk-Budgeted MoE & Unbottlenecked Macro-Crisis EXP3 Routers.

Addresses Phase 4's two remaining unrelaxed gaps:
  1. Unbottlenecking realized-vol scaling (`max_scale=7.5`, true active-calendar `sqrt(330)`)
     so high-Sharpe portfolios actually realize ~20–22% annual volatility instead of 9.5%.
  2. Taming `PHASE4_MOE_VOLPARITY_1PCT` tail risk (`DD 10.41%`, `WD -5.98%`) using strictly
     causal per-asset-class concurrent risk caps (`max_class_risk=0.018`), smooth proportional
     closed-equity DD throttling, and prior-day FRED macro-state risk tilts.

ZERO lookahead, ZERO daily loss clipping, exact bit-for-bit prefix invariance.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase3_router import _summarize_daily_series
from xau_factory.adaptive.phase4_engine import _build_causal_macro_states
from xau_factory.backtest.models import TradeRecord


def _smooth_dd_multiplier(cur_dd: float) -> float:
    """Strictly causal smooth proportional drawdown throttle (zero clipping)."""
    if cur_dd <= 0.025:
        return 1.0
    if cur_dd <= 0.055:
        return 1.0 - (cur_dd - 0.025) / 0.030 * 0.60  # 1.00 -> 0.40
    if cur_dd <= 0.075:
        return 0.40 - (cur_dd - 0.055) / 0.020 * 0.20  # 0.40 -> 0.20
    return 0.20


def _build_macro_lookup(macro_df_causal: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted `(avail_ts_ns, state_codes)` where state is usable strictly if `ts < entry_ts_ns`."""
    if macro_df_causal is None or macro_df_causal.empty:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object)
    mdf = macro_df_causal.copy()
    if "available_ts_ns" in mdf.columns:
        ts_arr = mdf["available_ts_ns"].to_numpy(np.int64)
    elif "ts_ns" in mdf.columns:
        ts_arr = mdf["ts_ns"].to_numpy(np.int64)
    elif "date" in mdf.columns:
        ts_arr = pd.to_datetime(mdf["date"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    else:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object)

    order = np.argsort(ts_arr)
    ts_arr = ts_arr[order]
    mdf = mdf.iloc[order].reset_index(drop=True)
    dxy = pd.Series(mdf["DTWEXBGS"].to_numpy(np.float64) if "DTWEXBGS" in mdf.columns else np.full(len(mdf), np.nan)).ffill()
    dfii = pd.Series(mdf["DFII10"].to_numpy(np.float64) if "DFII10" in mdf.columns else np.full(len(mdf), np.nan)).ffill()
    vix = pd.Series(mdf["VIXCLS"].to_numpy(np.float64) if "VIXCLS" in mdf.columns else np.full(len(mdf), np.nan)).ffill()
    dxy_m60 = (dxy / dxy.shift(60) - 1.0).to_numpy(np.float64)
    dfii_c60 = (dfii - dfii.shift(60)).to_numpy(np.float64)
    vix_arr = vix.to_numpy(np.float64)

    states = np.full(len(ts_arr), "NEUTRAL", dtype=object)
    for i in range(len(ts_arr)):
        vx = vix_arr[i]; dm = dxy_m60[i]; yc = dfii_c60[i]
        if np.isfinite(vx) and vx >= 26.0:
            states[i] = "HIGH_VIX_STRESS"
        elif (np.isfinite(dm) and dm >= 0.03) or (np.isfinite(yc) and yc >= 0.35):
            states[i] = "RATE_HIKE_DOLLAR_SURGE"
        elif np.isfinite(vx) and vx <= 17.5 and (not np.isfinite(dm) or dm <= 0.015):
            states[i] = "RISK_ON_EXPANSION"
    return ts_arr, states


def simulate_causal_risk_budget_moe(
    sleeve_trades: dict[str, list[TradeRecord]],
    all_day_ids: np.ndarray,
    sleeve_disc_vols: dict[str, float],
    sleeve_classes: dict[str, str],
    macro_df_causal: pd.DataFrame | None = None,
    target_sleeve_ann_vol: float = 0.12,
    base_risk: float = 0.009,
    max_class_risk: float = 0.018,
    max_concurrent_risk: float = 0.036,
    decay: float = 0.94,
    min_obs: int = 6,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 5: Trade-level causal MoE with class & global risk caps, macro tilts, and smooth DD throttle."""
    events: list[tuple[int, int, str, TradeRecord]] = []
    for name, trs in sleeve_trades.items():
        for tr in trs:
            events.append((int(tr.entry_ts_ns), int(tr.exit_ts_ns), name, tr))
    events.sort(key=lambda x: (x[0], x[1], x[2]))

    m_ts, m_states = _build_macro_lookup(macro_df_causal)
    macro_risk_mult: dict[str, dict[str, float]] = {
        "RATE_HIKE_DOLLAR_SURGE": {"FX_Major": 1.15, "Metals": 1.15, "Energy": 1.15, "Crypto": 0.65, "US_Index": 0.65, "FX_Carry": 0.65},
        "HIGH_VIX_STRESS": {"FX_Major": 1.15, "Metals": 1.15, "Energy": 1.15, "Crypto": 0.65, "US_Index": 0.65, "FX_Carry": 0.65},
        "RISK_ON_EXPANSION": {"Crypto": 1.05, "US_Index": 1.05, "Energy": 1.05, "FX_Carry": 1.05, "Metals": 1.00, "FX_Major": 0.95},
        "NEUTRAL": {},
    }

    base_risk_by_sleeve: dict[str, float] = {}
    for name in sleeve_trades:
        v = max(float(sleeve_disc_vols.get(name, target_sleeve_ann_vol)), 0.04)
        base_risk_by_sleeve[name] = float(np.clip(base_risk * (target_sleeve_ann_vol / v), 0.005, 0.014))

    close_heap: list[tuple[int, str, int, float, float]] = []
    active_heap: list[tuple[int, str, float]] = []
    open_risk = 0.0
    class_open_risk: dict[str, float] = {}
    closed_eq = 1.0
    closed_peak = 1.0

    ewma_sum: dict[tuple[str, int], float] = {}
    ewma_w: dict[tuple[str, int], float] = {}
    counts: dict[tuple[str, int], int] = {}

    taken: list[tuple[str, TradeRecord, float]] = []
    skipped_cash = 0
    skipped_class_cap = 0
    skipped_global_cap = 0
    peak_class_risk_obs = 0.0
    peak_global_risk_obs = 0.0

    for ent_ts, ext_ts, name, tr in events:
        while close_heap and close_heap[0][0] <= ent_ts:
            _, s_name, s_reg, s_r, s_pnl_frac = heapq.heappop(close_heap)
            key = (s_name, s_reg)
            ewma_sum[key] = ewma_sum.get(key, 0.0) * decay + s_r
            ewma_w[key] = ewma_w.get(key, 0.0) * decay + 1.0
            counts[key] = counts.get(key, 0) + 1
            if s_pnl_frac != 0.0:
                closed_eq += s_pnl_frac
                if closed_eq > closed_peak:
                    closed_peak = closed_eq

        while active_heap and active_heap[0][0] <= ent_ts:
            _, r_cls, r_rel = heapq.heappop(active_heap)
            open_risk = max(0.0, open_risk - r_rel)
            class_open_risk[r_cls] = max(0.0, class_open_risk.get(r_cls, 0.0) - r_rel)

        rg = int(tr.entry_regime)
        key = (name, rg)
        if counts.get(key, 0) >= min_obs and (ewma_sum[key] / max(ewma_w[key], 1e-12)) <= 0.0:
            skipped_cash += 1
            heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r), 0.0))
            continue

        cls = sleeve_classes.get(name, "Other")
        m_st = "NEUTRAL"
        if len(m_ts) > 0:
            j = int(np.searchsorted(m_ts, ent_ts, side="left")) - 1
            if j >= 0:
                m_st = str(m_states[j])
        m_mult = macro_risk_mult.get(m_st, {}).get(cls, 1.0)

        cur_dd = max(0.0, (closed_peak - closed_eq) / max(closed_peak, 1e-9))
        dd_mult = _smooth_dd_multiplier(cur_dd)
        r_alloc = base_risk_by_sleeve[name] * m_mult * dd_mult

        if class_open_risk.get(cls, 0.0) + r_alloc > max_class_risk + 1e-12:
            skipped_class_cap += 1
            heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r), 0.0))
            continue
        if open_risk + r_alloc > max_concurrent_risk + 1e-12:
            skipped_global_cap += 1
            heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r), 0.0))
            continue

        pnl_frac = float(tr.realized_r) * r_alloc
        taken.append((name, tr, r_alloc))
        open_risk += r_alloc
        class_open_risk[cls] = class_open_risk.get(cls, 0.0) + r_alloc
        if class_open_risk[cls] > peak_class_risk_obs:
            peak_class_risk_obs = class_open_risk[cls]
        if open_risk > peak_global_risk_obs:
            peak_global_risk_obs = open_risk
        heapq.heappush(active_heap, (ext_ts, cls, r_alloc))
        heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r), pnl_frac))

    day_idx = np.sort(np.unique(all_day_ids.astype(np.int64)))
    daily_pnl = np.zeros(len(day_idx), dtype=np.float64)
    day_pos = {int(d): i for i, d in enumerate(day_idx)}
    for _, tr, r_alloc in taken:
        d_exit = int(tr.exit_ts_ns // 86_400_000_000_000)
        pos = day_pos.get(d_exit)
        if pos is None:
            pos = min(int(np.searchsorted(day_idx, d_exit, side="left")), len(day_idx) - 1)
        daily_pnl[pos] += float(tr.realized_r) * r_alloc

    summary, annual_rows = _summarize_daily_series(daily_pnl, day_idx, paused_days=0, initial_cap=initial_cap)
    summary["n_trades_taken"] = len(taken)
    summary["n_skipped_cash"] = skipped_cash
    summary["n_skipped_class_cap"] = skipped_class_cap
    summary["n_skipped_global_cap"] = skipped_global_cap
    summary["peak_class_risk_obs"] = round(peak_class_risk_obs, 6)
    summary["peak_global_risk_obs"] = round(peak_global_risk_obs, 6)
    return {
        "daily_returns": daily_pnl,
        "day_ids": day_idx,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(daily_pnl)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + daily_pnl, 0.0)),
        "summary": summary,
        "annual_years": annual_rows,
    }


def _run_unbottlenecked_exp3_core(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    macro_df_causal: pd.DataFrame | None = None,
    sleeve_classes: dict[str, str] | None = None,
    use_macro_tilts: bool = False,
    eta: float = 4.5,
    target_ann_vol: float = 0.22,
    max_scale: float = 7.5,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.02,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.015,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    if daily_df.empty or not cols:
        return {"daily_returns": np.zeros(0), "day_ids": np.zeros(0, dtype=np.int64), "summary": {}, "annual_years": [], "weight_history": pd.DataFrame(), "macro_regime_history": []}

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    w0 = np.array([max(init_weights.get(c, 1.0 / n_cols), 1e-6) for c in cols], dtype=np.float64)
    w0 /= np.sum(w0)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]

    macro_states = _build_causal_macro_states(day_ids, macro_df_causal) if use_macro_tilts else np.full(n_days, "NEUTRAL", dtype=object)
    tilt_table: dict[str, dict[str, float]] = {
        "RATE_HIKE_DOLLAR_SURGE": {"FX_Major": 1.35, "Energy": 1.25, "Metals": 1.15, "FX_Carry": 0.80, "US_Index": 0.65, "Crypto": 0.65},
        "HIGH_VIX_STRESS": {"FX_Major": 1.25, "Metals": 1.25, "Energy": 1.10, "FX_Carry": 0.75, "US_Index": 0.65, "Crypto": 0.65},
        "RISK_ON_EXPANSION": {"Crypto": 1.20, "US_Index": 1.15, "Energy": 1.10, "FX_Carry": 1.05, "Metals": 0.95, "FX_Major": 0.90},
        "NEUTRAL": {},
    }

    w_state = w0.copy()
    port_ret = np.zeros(n_days, dtype=np.float64)
    raw_hist = np.zeros(n_days, dtype=np.float64)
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
        if use_macro_tilts:
            tmap = tilt_table.get(m_st, {})
            tilt_vec = np.array([tmap.get(cl, 1.0) for cl in classes], dtype=np.float64)
            w_eff = np.where(active_t, w_state * tilt_vec, 0.0)
        else:
            w_eff = np.where(active_t, w_state, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        base_r_t = float(np.dot(w_eff, mat[t]))
        # Fast (20d) vs slow (60d) conservative max realized vol strictly from days 0..t-1
        if t >= 15:
            h20 = raw_hist[max(0, t - 20):t]
            h60 = raw_hist[max(0, t - 60):t]
            v20 = float(np.std(h20, ddof=1)) if len(h20) > 5 else target_daily_vol
            v60 = float(np.std(h60, ddof=1)) if len(h60) > 5 else target_daily_vol
            r_vol = max(v20, v60, 1e-4)
            vol_scale = float(np.clip(target_daily_vol / r_vol, 0.25, max_scale))
        else:
            vol_scale = 1.0

        macro_mult = 0.70 if (use_macro_tilts and m_st == "HIGH_VIX_STRESS") else 1.0
        cur_dd = max(0.0, (pk_track - eq_track) / max(pk_track, 1e-9))
        dd_mult = _smooth_dd_multiplier(cur_dd)
        eff_scale = vol_scale * macro_mult * dd_mult
        scales[t] = eff_scale
        raw_hist[t] = base_r_t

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


def simulate_causal_adaptive_voltarget_exp3(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    eta: float = 4.5,
    target_ann_vol: float = 0.22,
    max_scale: float = 7.5,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Unbottlenecked causal EXP3 using max(20d, 60d) vol targeting (`sqrt(330)`) + smooth DD throttle."""
    return _run_unbottlenecked_exp3_core(
        daily_df, cols, active_start_days, init_weights,
        use_macro_tilts=False, eta=eta, target_ann_vol=target_ann_vol, max_scale=max_scale,
        pause_next_day_thresh=pause_next_day_thresh, initial_cap=initial_cap,
    )


def simulate_causal_macro_crisis_exp3(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 4.5,
    target_ann_vol: float = 0.22,
    max_scale: float = 7.5,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Unbottlenecked causal EXP3 + prior-day FRED crisis/rate-hike class tilts + smooth DD throttle."""
    return _run_unbottlenecked_exp3_core(
        daily_df, cols, active_start_days, init_weights,
        macro_df_causal=macro_df_causal, sleeve_classes=sleeve_classes, use_macro_tilts=True,
        eta=eta, target_ann_vol=target_ann_vol, max_scale=max_scale,
        pause_next_day_thresh=pause_next_day_thresh, initial_cap=initial_cap,
    )


def simulate_causal_ensemble_blend(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    w_a: float = 0.50,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Strictly causal daily return blend of two aligned causal routers (zero lookahead)."""
    day_ids = res_a["day_ids"]
    r_a = res_a["daily_returns"]
    r_b = res_b["daily_returns"]
    if len(day_ids) == 0:
        return {"daily_returns": np.zeros(0), "day_ids": np.zeros(0, dtype=np.int64), "summary": {}, "annual_years": []}
    if not np.array_equal(day_ids, res_b["day_ids"]):
        sb = pd.Series(r_b, index=res_b["day_ids"]).reindex(day_ids, fill_value=0.0).to_numpy(np.float64)
    else:
        sb = r_b
    wb = 1.0 - float(w_a)
    port_ret = float(w_a) * r_a + wb * sb
    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=0, initial_cap=initial_cap)
    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0)),
        "summary": summary,
        "annual_years": annual_rows,
    }
