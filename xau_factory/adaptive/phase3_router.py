"""Phase 3 Strictly Causal Adaptive Market Intelligence & Self-Switching Meta-Routers.

All components obey strict prefix-invariance causality:
  - Decisions at day `t` use ONLY returns observed on days `0..t-1`.
  - Trade-level gating decisions at `entry_ts_ns` flush ONLY trades with `exit_ts_ns <= entry_ts_ns`.
  - Zero artificial daily loss clipping (`pause_next_day_thresh` only stands flat on day `t+1`).
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.regimes import REGIME_NAMES
from xau_factory.backtest.models import TradeRecord


def diagnose_regime_and_transitions_discovery(
    trades: list[TradeRecord],
    disc_end_year: int = 2021,
    min_obs_bleed: int = 10,
    bleed_mean_r: float = -0.05,
) -> dict[str, Any]:
    """Forensic Discovery-only regime & post-event transition analyzer.

    Returns per-regime stats (0..7), `disabled_regimes` mask (bleeding regimes),
    and post-event performance (after shock/high-vol/transition trades or 2-loss streaks).
    """
    d_trades = sorted(
        [t for t in trades if t.exit_year <= disc_end_year],
        key=lambda t: (t.exit_ts_ns, t.entry_ts_ns),
    )
    by_reg: dict[int, list[float]] = {i: [] for i in range(8)}
    for t in d_trades:
        rg = int(t.entry_regime)
        if 0 <= rg < 8:
            by_reg[rg].append(float(t.realized_r))

    regime_table: dict[str, dict[str, Any]] = {}
    disabled: list[int] = []
    for rg, rs in by_reg.items():
        name = REGIME_NAMES.get(rg, f"R{rg}")
        n = len(rs)
        if n == 0:
            regime_table[name] = {"regime_id": rg, "n": 0, "net_r": 0.0, "mean_r": 0.0, "win_rate": 0.0}
            continue
        arr = np.asarray(rs, dtype=np.float64)
        mean_r = float(np.mean(arr))
        regime_table[name] = {
            "regime_id": rg,
            "n": n,
            "net_r": round(float(np.sum(arr)), 3),
            "mean_r": round(mean_r, 4),
            "win_rate": round(float(np.mean(arr > 0.0)), 4),
        }
        if n >= min_obs_bleed and mean_r < bleed_mean_r:
            disabled.append(rg)

    # Post-event transitions: strictly causal outcome of trade k+1 given trade k closed state
    post_shock: list[float] = []
    post_high_vol: list[float] = []
    post_transition: list[float] = []
    post_2loss: list[float] = []
    loss_streak = 0
    prev_reg = -1
    for t in d_trades:
        if prev_reg == 5:
            post_shock.append(float(t.realized_r))
        elif prev_reg == 3:
            post_high_vol.append(float(t.realized_r))
        elif prev_reg == 7:
            post_transition.append(float(t.realized_r))
        if loss_streak >= 2:
            post_2loss.append(float(t.realized_r))
        prev_reg = int(t.entry_regime)
        loss_streak = (loss_streak + 1) if t.realized_r < 0.0 else 0

    def _agg(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0, "net_r": 0.0, "mean_r": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        return {"n": len(vals), "net_r": round(float(np.sum(a)), 3), "mean_r": round(float(np.mean(a)), 4)}

    return {
        "n_disc_trades": len(d_trades),
        "regime_stats": regime_table,
        "disabled_regimes": sorted(disabled),
        "post_event": {
            "after_liquidity_shock": _agg(post_shock),
            "after_high_vol": _agg(post_high_vol),
            "after_regime_transition": _agg(post_transition),
            "after_2plus_losses": _agg(post_2loss),
        },
    }


def filter_trades_by_causal_regime_mask(
    trades: list[TradeRecord],
    disabled_regimes: list[int] | set[int],
) -> list[TradeRecord]:
    """Filter trades strictly by `entry_regime` (known prior to order entry)."""
    if not disabled_regimes:
        return list(trades)
    dis = set(int(x) for x in disabled_regimes)
    return [t for t in trades if int(t.entry_regime) not in dis]


def causal_online_expectancy_gate(
    trades: list[TradeRecord],
    lookback_trades: int = 25,
    pause_thresh: float = -0.05,
    resume_thresh: float = 0.05,
) -> tuple[list[TradeRecord], dict[str, Any]]:
    """Strictly causal shadow-tracking self-switch gate for a single sleeve.

    Tracks ALL closed shadow trades in chronological exit order (flushed strictly when
    `exit_ts_ns <= entry_ts_ns`). Switches live trading OFF (0% risk / SHADOW mode)
    when trailing `lookback_trades` closed expectancy < `pause_thresh`, and resumes
    ONLY once shadow closed expectancy recovers > `resume_thresh`.
    """
    ordered = sorted(trades, key=lambda t: (t.entry_ts_ns, t.exit_ts_ns))
    close_heap: list[tuple[int, float]] = []
    shadow_hist: list[float] = []
    is_live = True
    taken: list[TradeRecord] = []
    paused_cnt = 0
    switches = 0

    for t in ordered:
        while close_heap and close_heap[0][0] <= t.entry_ts_ns:
            _, closed_r = heapq.heappop(close_heap)
            shadow_hist.append(closed_r)
            if len(shadow_hist) >= lookback_trades:
                trailing_exp = float(np.mean(shadow_hist[-lookback_trades:]))
                if is_live and trailing_exp < pause_thresh:
                    is_live = False
                    switches += 1
                elif (not is_live) and trailing_exp > resume_thresh:
                    is_live = True
                    switches += 1

        # Push trade's own close for future shadow tracking regardless of whether live
        heapq.heappush(close_heap, (t.exit_ts_ns, float(t.realized_r)))

        if is_live:
            taken.append(t)
        else:
            paused_cnt += 1

    return taken, {
        "n_total": len(ordered),
        "n_taken": len(taken),
        "n_paused_shadow": paused_cnt,
        "n_switches": switches,
    }


def _summarize_daily_series(
    port_ret: np.ndarray,
    day_ids: np.ndarray,
    paused_days: int = 0,
    initial_cap: float = 100_000.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(port_ret) == 0:
        return {}, []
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
        dd_y = float(np.max(pk_y - eq_y) * 100.0)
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
    min_eq = float(np.min(eq_fix))
    mdd_static_pct = max(0.0, (initial_cap - min_eq) / initial_cap * 100.0)
    mdd_init_trail = float(np.max((pk_fix - eq_fix) / initial_cap * 100.0))
    tot_ret_pct = float(np.sum(port_ret) * 100.0)
    cagr_pct = float(((max(float(eq_cmp[-1]), 1.0) / initial_cap) ** (1.0 / elapsed_yrs) - 1.0) * 100.0)

    summary = {
        "n_days": int(len(port_ret)),
        "n_years": int(len(uniq_yrs)),
        "elapsed_years": round(elapsed_yrs, 3),
        "obs_per_year": round(obs_per_yr, 2),
        "total_return_fixed_pct": round(tot_ret_pct, 2),
        "mean_annual_return_fixed_pct": round(tot_ret_pct / elapsed_yrs, 2),
        "cagr_comp_pct": round(cagr_pct, 2),
        "final_equity_fixed": round(float(eq_fix[-1]), 2),
        "final_equity_comp": round(float(eq_cmp[-1]), 2),
        "sharpe_ddof1": round(sh_all, 4),
        "max_dd_pct_peak_to_trough": round(mdd_trail_pct, 2),
        "max_dd_pct_init_scaled_trail": round(mdd_init_trail, 2),
        "max_dd_pct_static_from_start": round(mdd_static_pct, 2),
        "worst_day_pct": round(float(np.min(port_ret) * 100.0), 2),
        "days_lt_minus_5pct": int(np.sum(port_ret <= -0.05)),
        "years_ge_25pct": int(sum(1 for r in annual_rows if r["met_25pct"])),
        "years_positive": int(sum(1 for r in annual_rows if r["fixed_return_pct"] > 0.0)),
        "paused_days": int(paused_days),
    }
    return summary, annual_rows


def simulate_causal_exp3_adaptive_portfolio(
    daily_df: pd.DataFrame,
    cols: list[str],
    active_start_days: dict[str, int],
    init_weights: dict[str, float],
    eta: float = 4.0,
    vol_window: int = 60,
    target_ann_vol: float = 0.14,
    min_w_floor: float = 0.02,
    max_w_cap: float = 0.30,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
    return_scale_mult: float = 1.0,
    reversion_alpha: float = 0.015,
) -> dict[str, Any]:
    """Strictly causal day-by-day EXP3 multiplicative weight + realized-vol targeting router.

    On day `t`, uses ONLY information from days `0..t-1`. Never clips day `t` losses.
    """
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
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(252.0)

    for t in range(n_days):
        # 1. Update weights strictly from day t-1 realized returns (zero lookahead!)
        if t > 0:
            prev_active = day_ids[t - 1] >= starts
            r_prev = np.clip(mat[t - 1], -0.04, 0.04)
            mult = np.where(prev_active, np.exp(eta * r_prev), 1.0)
            w_state = w_state * mult
            w_state /= max(float(np.sum(w_state)), 1e-12)
            # Gentle mean reversion toward initial prior so dormant sleeves can recover
            w_state = (1.0 - reversion_alpha) * w_state + reversion_alpha * w0
            w_state = np.clip(w_state, min_w_floor, max_w_cap)
            w_state /= max(float(np.sum(w_state)), 1e-12)

        # 2. Restrict causally to sleeves that exist on day t
        active_t = day_ids[t] >= starts
        w_eff = np.where(active_t, w_state, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        # 3. Causal trailing realized-volatility targeting using strictly days 0..t-1
        base_r_t = float(np.dot(w_eff, mat[t]))
        if t >= 15:
            lb_s = max(0, t - vol_window)
            hist_slice = raw_unscaled_hist[lb_s:t]
            r_vol = float(np.std(hist_slice, ddof=1)) if len(hist_slice) > 5 else target_daily_vol
            vol_scale = float(np.clip(target_daily_vol / max(r_vol, 1e-4), 0.25, 2.5))
        else:
            vol_scale = 1.0
        eff_scale = vol_scale * float(return_scale_mult)
        scales[t] = eff_scale

        # Track unscaled return for causal vol estimator (day t enters only at t+1!)
        raw_unscaled_hist[t] = base_r_t

        if skip_next:
            port_ret[t] = 0.0
            paused_days += 1
            skip_next = False
        else:
            port_ret[t] = base_r_t * eff_scale
            if pause_next_day_thresh is not None and port_ret[t] <= pause_next_day_thresh:
                skip_next = True

    summary, annual_rows = _summarize_daily_series(port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap)
    w_df = pd.DataFrame(w_hist, index=day_ids, columns=cols)
    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 0.0)),
        "scales": scales,
        "weight_history": w_df,
        "summary": summary,
        "annual_years": annual_rows,
    }


def simulate_causal_regime_specialist_router(
    sleeve_trades: dict[str, list[TradeRecord]],
    all_day_ids: np.ndarray,
    risk_per_trade: float = 0.01,
    max_concurrent_risk: float = 0.04,
    decay: float = 0.95,
    min_obs: int = 8,
    allow_cash: bool = True,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Multi-asset strictly causal Mixture-of-Experts trade-level router (1% risk per trade).

    Flushes closed trades strictly when `exit_ts_ns <= entry_ts_ns`, allows concurrent
    trades up to `max_concurrent_risk` (e.g. 4 x 1% = 4%), and enters CASH mode whenever
    a `(sleeve, entry_regime)` trailing EWMA expectancy drops <= 0 (after `min_obs`).
    """
    events: list[tuple[int, int, str, TradeRecord]] = []
    for name, trs in sleeve_trades.items():
        for tr in trs:
            events.append((int(tr.entry_ts_ns), int(tr.exit_ts_ns), name, tr))
    events.sort(key=lambda x: (x[0], x[1], x[2]))

    close_heap: list[tuple[int, str, int, float]] = []
    active_heap: list[tuple[int, float]] = []  # (exit_ts_ns, risk_alloc)
    open_risk = 0.0
    ewma_sum: dict[tuple[str, int], float] = {}
    ewma_w: dict[tuple[str, int], float] = {}
    counts: dict[tuple[str, int], int] = {}

    taken: list[tuple[str, TradeRecord]] = []
    skipped_cash = 0
    skipped_risk_cap = 0

    for ent_ts, ext_ts, name, tr in events:
        while close_heap and close_heap[0][0] <= ent_ts:
            _, s_name, s_reg, s_r = heapq.heappop(close_heap)
            key = (s_name, s_reg)
            ewma_sum[key] = ewma_sum.get(key, 0.0) * decay + s_r
            ewma_w[key] = ewma_w.get(key, 0.0) * decay + 1.0
            counts[key] = counts.get(key, 0) + 1

        while active_heap and active_heap[0][0] <= ent_ts:
            _, r_rel = heapq.heappop(active_heap)
            open_risk = max(0.0, open_risk - r_rel)

        rg = int(tr.entry_regime)
        key = (name, rg)
        # Push shadow outcome into causal tracker strictly AFTER checking state at ent_ts
        heapq.heappush(close_heap, (ext_ts, name, rg, float(tr.realized_r)))

        c_obs = counts.get(key, 0)
        if allow_cash and c_obs >= min_obs:
            exp_r = ewma_sum[key] / max(ewma_w[key], 1e-12)
            if exp_r <= 0.0:
                skipped_cash += 1
                continue

        if open_risk + risk_per_trade > max_concurrent_risk + 1e-12:
            skipped_risk_cap += 1
            continue

        taken.append((name, tr))
        open_risk += risk_per_trade
        heapq.heappush(active_heap, (ext_ts, risk_per_trade))

    # Map realized PnL to UTC exit_day_id on shared day index
    day_idx = np.sort(np.unique(all_day_ids.astype(np.int64)))
    daily_pnl = np.zeros(len(day_idx), dtype=np.float64)
    day_pos = {int(d): i for i, d in enumerate(day_idx)}
    for _, tr in taken:
        d_exit = int(tr.exit_ts_ns // 86_400_000_000_000)
        if d_exit in day_pos:
            daily_pnl[day_pos[d_exit]] += float(tr.realized_r) * risk_per_trade
        else:
            pos = int(np.searchsorted(day_idx, d_exit, side="left"))
            if pos >= len(day_idx):
                pos = len(day_idx) - 1
            daily_pnl[pos] += float(tr.realized_r) * risk_per_trade

    summary, annual_rows = _summarize_daily_series(daily_pnl, day_idx, paused_days=0, initial_cap=initial_cap)
    summary["n_trades_taken"] = len(taken)
    summary["n_skipped_cash"] = skipped_cash
    summary["n_skipped_risk_cap"] = skipped_risk_cap
    summary["total_realized_r"] = round(float(sum(tr.realized_r for _, tr in taken)), 2)

    return {
        "daily_returns": daily_pnl,
        "day_ids": day_idx,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(daily_pnl)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + daily_pnl, 0.0)),
        "summary": summary,
        "annual_years": annual_rows,
        "taken_count": len(taken),
        "skipped_cash": skipped_cash,
        "skipped_risk_cap": skipped_risk_cap,
    }
