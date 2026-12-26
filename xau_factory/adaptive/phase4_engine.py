"""Phase 4 Strictly Causal Adaptive Engines targeting >=30R/yr & Sharpe 1.5–5.

Every component obeys exact bit-for-bit prefix-invariance causality:
  - Day `t` weights, volatility scaling, macro regime tilts, and drawdown throttles
    use ONLY observations strictly from days `0..t-1` (and macro data released before day `t`).
  - Trade-level MoE updates flush ONLY trades closed strictly at `exit_ts_ns <= entry_ts_ns`.
  - ZERO artificial daily loss clipping (`pause_next_day_thresh` only stands flat on day `t+1`).
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase3_router import _summarize_daily_series
from xau_factory.backtest.models import TradeRecord


def simulate_causal_dd_throttled_moe(
    sleeve_trades: dict[str, list[TradeRecord]],
    all_day_ids: np.ndarray,
    sleeve_disc_vols: dict[str, float],
    target_sleeve_ann_vol: float = 0.14,
    base_risk: float = 0.01,
    max_concurrent_risk: float = 0.045,
    decay: float = 0.94,
    min_obs: int = 6,
    dd_tier1: float = 0.03,
    dd_tier2: float = 0.06,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Trade-level causal Mixture-of-Experts with Discovery vol-parity & closed-equity DD throttle."""
    events: list[tuple[int, int, str, TradeRecord]] = []
    for name, trs in sleeve_trades.items():
        for tr in trs:
            events.append((int(tr.entry_ts_ns), int(tr.exit_ts_ns), name, tr))
    events.sort(key=lambda x: (x[0], x[1], x[2]))

    # Vol-parity per-trade risk sized strictly from Discovery annualized vols
    base_risk_by_sleeve: dict[str, float] = {}
    for name in sleeve_trades:
        v = max(float(sleeve_disc_vols.get(name, target_sleeve_ann_vol)), 0.04)
        base_risk_by_sleeve[name] = float(np.clip(base_risk * (target_sleeve_ann_vol / v), 0.004, 0.018))

    close_heap: list[tuple[int, str, int, float, float]] = []  # (exit_ts, sleeve, reg, realized_r, pnl_frac)
    active_heap: list[tuple[int, float]] = []
    open_risk = 0.0
    closed_eq = 1.0
    closed_peak = 1.0

    ewma_sum: dict[tuple[str, int], float] = {}
    ewma_w: dict[tuple[str, int], float] = {}
    counts: dict[tuple[str, int], int] = {}

    taken: list[tuple[str, TradeRecord, float]] = []
    skipped_cash = 0
    skipped_risk_cap = 0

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
            _, r_rel = heapq.heappop(active_heap)
            open_risk = max(0.0, open_risk - r_rel)

        rg = int(tr.entry_regime)
        key = (name, rg)
        c_obs = counts.get(key, 0)
        # Shadow skill check strictly prior to entry
        skip_cash = (c_obs >= min_obs) and ((ewma_sum[key] / max(ewma_w[key], 1e-12)) <= 0.0)
        if skip_cash:
            skipped_cash += 1
            heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r), 0.0))
            continue

        # Strictly causal closed-equity drawdown throttle
        cur_dd = max(0.0, (closed_peak - closed_eq) / max(closed_peak, 1e-9))
        dd_mult = 0.25 if cur_dd >= dd_tier2 else (0.55 if cur_dd >= dd_tier1 else 1.0)
        r_alloc = base_risk_by_sleeve[name] * dd_mult

        if open_risk + r_alloc > max_concurrent_risk + 1e-12:
            skipped_risk_cap += 1
            heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r), 0.0))
            continue

        pnl_frac = float(tr.realized_r) * r_alloc
        taken.append((name, tr, r_alloc))
        open_risk += r_alloc
        heapq.heappush(active_heap, (ext_ts, r_alloc))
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
    summary["n_skipped_risk_cap"] = skipped_risk_cap
    summary["total_realized_r_eq_pct"] = round(float(np.sum(daily_pnl) * 100.0), 2)
    return {
        "daily_returns": daily_pnl,
        "day_ids": day_idx,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(daily_pnl)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + daily_pnl, 0.0)),
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_exp3_30r_throttle(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    eta: float = 4.5,
    vol_window: int = 60,
    target_ann_vol: float = 0.20,
    max_scale: float = 3.2,
    dd_tier1: float = 0.035,
    dd_tier2: float = 0.065,
    min_w_floor: float = 0.02,
    max_w_cap: float = 0.30,
    reversion_alpha: float = 0.015,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Strictly causal EXP3 + 60d realized-vol targeting + day-(t-1) DD throttle."""
    if daily_df.empty or not cols:
        return {"daily_returns": np.zeros(0), "day_ids": np.zeros(0, dtype=np.int64), "summary": {}, "annual_years": [], "weight_history": pd.DataFrame()}

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    w0 = np.array([max(init_weights.get(c, 1.0 / n_cols), 1e-6) for c in cols], dtype=np.float64)
    w0 /= np.sum(w0)

    w_state = w0.copy()
    port_ret = np.zeros(n_days, dtype=np.float64)
    raw_unscaled_hist = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)

    eq_track = 1.0
    pk_track = 1.0
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(252.0)

    for t in range(n_days):
        if t > 0:
            prev_active = day_ids[t - 1] >= starts
            r_prev = np.clip(mat[t - 1], -0.04, 0.04)
            w_state = w_state * np.where(prev_active, np.exp(eta * r_prev), 1.0)
            w_state /= max(float(np.sum(w_state)), 1e-12)
            w_state = (1.0 - reversion_alpha) * w_state + reversion_alpha * w0
            w_state = np.clip(w_state, min_w_floor, max_w_cap)
            w_state /= max(float(np.sum(w_state)), 1e-12)

        active_t = day_ids[t] >= starts
        w_eff = np.where(active_t, w_state, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        base_r_t = float(np.dot(w_eff, mat[t]))
        if t >= 15:
            lb_s = max(0, t - vol_window)
            hs = raw_unscaled_hist[lb_s:t]
            r_vol = float(np.std(hs, ddof=1)) if len(hs) > 5 else target_daily_vol
            vol_scale = float(np.clip(target_daily_vol / max(r_vol, 1e-4), 0.25, max_scale))
        else:
            vol_scale = 1.0

        # Strictly causal DD throttle measured from eq_track up to close of day t-1
        cur_dd = max(0.0, (pk_track - eq_track) / max(pk_track, 1e-9))
        dd_mult = 0.25 if cur_dd >= dd_tier2 else (0.55 if cur_dd >= dd_tier1 else 1.0)
        eff_scale = vol_scale * dd_mult
        scales[t] = eff_scale

        raw_unscaled_hist[t] = base_r_t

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
        "summary": summary,
        "annual_years": annual_rows,
    }


def _build_causal_macro_states(
    day_ids: np.ndarray,
    macro_df_causal: pd.DataFrame | None,
) -> np.ndarray:
    """Map UTC epoch `day_ids` to strictly causal prior-day macro regime strings.

    Uses ONLY rows whose publication timestamp (`ts_ns` or index date) is STRICTLY
    BEFORE `day_id` midnight UTC (zero same-day or future lookahead!).
    """
    n = len(day_ids)
    states = np.full(n, "NEUTRAL", dtype=object)
    if macro_df_causal is None or macro_df_causal.empty:
        return states

    mdf = macro_df_causal.copy()
    if "available_ts_ns" in mdf.columns:
        m_days = (mdf["available_ts_ns"].to_numpy(np.int64) // 86_400_000_000_000).astype(np.int64)
    elif "ts_ns" in mdf.columns:
        m_days = (mdf["ts_ns"].to_numpy(np.int64) // 86_400_000_000_000).astype(np.int64)
    elif "date" in mdf.columns:
        m_days = (pd.to_datetime(mdf["date"], utc=True).dt.as_unit("ns").astype("int64").to_numpy() // 86_400_000_000_000).astype(np.int64)
    else:
        return states

    order = np.argsort(m_days)
    m_days = m_days[order]
    mdf = mdf.iloc[order].reset_index(drop=True)

    dxy = mdf["DTWEXBGS"].to_numpy(np.float64) if "DTWEXBGS" in mdf.columns else np.full(len(mdf), np.nan)
    dfii = mdf["DFII10"].to_numpy(np.float64) if "DFII10" in mdf.columns else np.full(len(mdf), np.nan)
    vix = mdf["VIXCLS"].to_numpy(np.float64) if "VIXCLS" in mdf.columns else np.full(len(mdf), np.nan)

    # Strictly causal 60-obs changes on already-ordered macro table
    dxy_s = pd.Series(dxy).ffill()
    dfii_s = pd.Series(dfii).ffill()
    vix_s = pd.Series(vix).ffill()
    dxy_mom60 = (dxy_s / dxy_s.shift(60) - 1.0).to_numpy(np.float64)
    dfii_chg60 = (dfii_s - dfii_s.shift(60)).to_numpy(np.float64)
    vix_arr = vix_s.to_numpy(np.float64)

    # Strict '<' via searchsorted(..., side='left') - 1 -> strictly BEFORE day_ids[t]!
    idxs = np.searchsorted(m_days, day_ids, side="left") - 1
    for t in range(n):
        j = int(idxs[t])
        if j < 0:
            continue
        vx = vix_arr[j]
        dm = dxy_mom60[j]
        yc = dfii_chg60[j]
        if np.isfinite(vx) and vx >= 26.0:
            states[t] = "HIGH_VIX_STRESS"
        elif (np.isfinite(dm) and dm >= 0.03) or (np.isfinite(yc) and yc >= 0.35):
            states[t] = "RATE_HIKE_DOLLAR_SURGE"
        elif np.isfinite(vx) and vx <= 17.5 and (not np.isfinite(dm) or dm <= 0.015):
            states[t] = "RISK_ON_EXPANSION"
    return states


def simulate_causal_macro_regime_ensemble(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    eta: float = 4.5,
    vol_window: int = 60,
    target_ann_vol: float = 0.20,
    max_scale: float = 3.2,
    dd_tier1: float = 0.035,
    dd_tier2: float = 0.065,
    min_w_floor: float = 0.02,
    max_w_cap: float = 0.30,
    reversion_alpha: float = 0.015,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 4: causal macro-regime class tilts + EXP3 + vol-target + DD throttle."""
    if daily_df.empty or not cols:
        return {"daily_returns": np.zeros(0), "day_ids": np.zeros(0, dtype=np.int64), "summary": {}, "annual_years": [], "weight_history": pd.DataFrame(), "macro_regime_history": []}

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    w0 = np.array([max(init_weights.get(c, 1.0 / n_cols), 1e-6) for c in cols], dtype=np.float64)
    w0 /= np.sum(w0)
    classes = [sleeve_classes.get(c, "Other") for c in cols]

    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    # Gentle, economically grounded class tilt vectors (applied strictly causally from day t-1 macro state)
    tilt_table: dict[str, dict[str, float]] = {
        "RATE_HIKE_DOLLAR_SURGE": {"Energy": 1.25, "FX_Carry": 1.20, "FX_Major": 1.15, "Metals": 0.90, "US_Index": 0.75, "Crypto": 0.80},
        "HIGH_VIX_STRESS": {"Metals": 1.20, "FX_Major": 1.15, "Energy": 1.05, "FX_Carry": 0.80, "US_Index": 0.75, "Crypto": 0.70},
        "RISK_ON_EXPANSION": {"Crypto": 1.25, "US_Index": 1.20, "Energy": 1.10, "FX_Carry": 1.05, "Metals": 0.95, "FX_Major": 0.90},
        "NEUTRAL": {},
    }

    w_state = w0.copy()
    port_ret = np.zeros(n_days, dtype=np.float64)
    raw_unscaled_hist = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)
    eq_track = 1.0
    pk_track = 1.0
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(252.0)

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
        tmap = tilt_table.get(m_st, {})
        tilt_vec = np.array([tmap.get(cl, 1.0) for cl in classes], dtype=np.float64)
        active_t = day_ids[t] >= starts
        w_eff = np.where(active_t, w_state * tilt_vec, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        base_r_t = float(np.dot(w_eff, mat[t]))
        if t >= 15:
            lb_s = max(0, t - vol_window)
            hs = raw_unscaled_hist[lb_s:t]
            r_vol = float(np.std(hs, ddof=1)) if len(hs) > 5 else target_daily_vol
            vol_scale = float(np.clip(target_daily_vol / max(r_vol, 1e-4), 0.25, max_scale))
        else:
            vol_scale = 1.0

        # Causal macro stress vol dampener (0.70x in HIGH_VIX_STRESS) + DD throttle
        macro_mult = 0.70 if m_st == "HIGH_VIX_STRESS" else 1.0
        cur_dd = max(0.0, (pk_track - eq_track) / max(pk_track, 1e-9))
        dd_mult = 0.25 if cur_dd >= dd_tier2 else (0.55 if cur_dd >= dd_tier1 else 1.0)
        eff_scale = vol_scale * macro_mult * dd_mult
        scales[t] = eff_scale

        raw_unscaled_hist[t] = base_r_t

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
