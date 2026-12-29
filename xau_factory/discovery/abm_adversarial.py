"""Agent-Based Order-Driven Market Simulator & Adversarial Game-Theory Stress Tester.

Provides:
1. `simulate_participant_abm`: synthetic OHLCV market populated by 5 interacting
   participant archetypes (inventory-averse market makers, herding CTAs, stat-arb
   mean-reverters, margin-constrained leveraged traders with stop-liquidation clusters,
   and predatory stop-hunters).
2. `adversarial_game_theory_stress_test`: 4-scenario game-theoretic robustness suite
   (copycat crowding decay, predatory stop-hunt tail amplification, liquidity crisis
   cost surge, and stationary block bootstrap worst-10% path).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase7_wfo_engine import compute_compounding_dd_metrics
from xau_factory.data.timeframes import ALL_TIMEFRAMES, NS_MIN, BarData

_START_2016_NS = int(pd.Timestamp("2016-01-01T00:00:00Z").value)


def simulate_participant_abm(
    n_bars: int = 1500,
    tf: str = "1H",
    seed: int = 42,
    initial_price: float = 2000.0,
) -> tuple[BarData, dict[str, np.ndarray]]:
    """Simulate an order-driven market with 5 interacting participant archetypes.

    Archetypes:
      1. Inventory-averse Market Makers (spread widening & inventory reversion flow),
      2. Herding CTAs (trend-chasing momentum agents),
      3. Stat-Arb Mean-Reverters (fading extreme z-scores),
      4. Margin-Constrained Leveraged Traders (stop-liquidation cascades & rebound exhaustion),
      5. Predatory Stop-Hunters / Crowding Arbitrageurs (liquidity sweep triggers).

    Produces a valid UTC `BarData` starting at `2016-01-01 UTC` (inside Discovery) plus
    ground-truth participant flow series of length `n_bars`.
    """
    if tf not in ALL_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {tf}")
    n = max(int(n_bars), 1)
    tf_min = int(ALL_TIMEFRAMES[tf])
    rng = np.random.default_rng(int(seed))

    # Horizon volatility scaling relative to 1H baseline
    scale_t = math.sqrt(float(tf_min) / 60.0)
    sigma_base = 0.0028 * scale_t
    k_perm = 0.0022 * scale_t
    base_hs = 0.0005 * scale_t

    opens = np.empty(n, dtype=np.float64)
    highs = np.empty(n, dtype=np.float64)
    lows = np.empty(n, dtype=np.float64)
    closes = np.empty(n, dtype=np.float64)
    volumes = np.empty(n, dtype=np.float64)

    forced_liq_flow = np.zeros(n, dtype=np.float64)
    mm_inv_stress = np.zeros(n, dtype=np.float64)
    cta_flow_arr = np.zeros(n, dtype=np.float64)
    stat_arb_arr = np.zeros(n, dtype=np.float64)
    stop_hunt_flag = np.zeros(n, dtype=np.float64)

    log_p = math.log(max(float(initial_price), 1e-6))
    log_p_hist = np.full(n, log_p, dtype=np.float64)

    ema_fast = log_p
    ema_slow = log_p
    anchor = log_p
    rv_var = sigma_base * sigma_base

    mm_inv = 0.0
    inv_cap = 3.5
    prev_cta = 0.0

    # Leveraged cohort positioning and average entry log-prices
    lev_long = 0.8
    lev_short = 0.8
    entry_long = log_p
    entry_short = log_p
    liq_cooldown = 0
    prev_liq = 0.0

    for t in range(n):
        open_p = math.exp(log_p)
        opens[t] = open_p
        sigma_now = math.sqrt(max(rv_var, (0.35 * sigma_base) ** 2))
        vol_ratio = sigma_now / max(sigma_base, 1e-12)

        # 1. Herding CTAs (trend-chasing momentum + mild herding feedback)
        trend_z = (ema_fast - ema_slow) / max(sigma_now * 4.5, 1e-6)
        cta_f = 0.55 * math.tanh(1.15 * trend_z) + 0.22 * prev_cta
        prev_cta = cta_f

        # 2. Stat-Arb Mean-Reverters (fade extreme z-scores around anchor)
        price_z = (log_p - anchor) / max(sigma_now * 5.0, 1e-6)
        extreme_boost = 1.45 if abs(price_z) > 1.8 else 1.0
        sa_f = -0.52 * extreme_boost * math.tanh(0.85 * price_z)
        # Rebound exhaustion damping right after liquidation shock
        if abs(prev_liq) > 0.3:
            sa_f += -0.25 * prev_liq

        # 3. Margin-Constrained Leveraged Traders & Stop-Liquidation Clusters
        long_pnl = log_p - entry_long
        short_pnl = entry_short - log_p
        stop_thresh = 2.1 * sigma_now * 3.0

        liq_f = 0.0
        if lev_long > 0.5 and (long_pnl < -stop_thresh or (long_pnl < -0.65 * stop_thresh and rng.random() < 0.04)):
            liq_mag = min(lev_long * 0.72, 2.8)
            liq_f -= liq_mag
            lev_long -= liq_mag * 0.85
            entry_long = log_p
            liq_cooldown = 4
        if lev_short > 0.5 and (short_pnl < -stop_thresh or (short_pnl < -0.65 * stop_thresh and rng.random() < 0.04)):
            liq_mag = min(lev_short * 0.72, 2.8)
            liq_f += liq_mag
            lev_short -= liq_mag * 0.85
            entry_short = log_p
            liq_cooldown = 4

        # Rebuild leveraged crowding during calm bars
        if liq_cooldown > 0:
            liq_cooldown -= 1
        else:
            new_l = 0.14 + 0.08 * max(trend_z, 0.0)
            new_s = 0.14 + 0.08 * max(-trend_z, 0.0)
            entry_long = (lev_long * entry_long + new_l * log_p) / max(lev_long + new_l, 1e-6)
            entry_short = (lev_short * entry_short + new_s * log_p) / max(lev_short + new_s, 1e-6)
            lev_long = min(lev_long + new_l, 3.2)
            lev_short = min(lev_short + new_s, 3.2)

        # 4. Predatory Stop-Hunters / Crowding Arbitrageurs
        mm_stress = min(abs(mm_inv) / inv_cap + 0.15 * max(vol_ratio - 1.0, 0.0), 4.0)
        pred_f = 0.0
        sh_flag = 0.0
        if t >= 24:
            recent_slice = log_p_hist[t - 24 : t]
            swing_hi = float(np.max(recent_slice))
            swing_lo = float(np.min(recent_slice))
            prox_hi = (swing_hi - log_p) / max(sigma_now, 1e-6)
            prox_lo = (log_p - swing_lo) / max(sigma_now, 1e-6)
            if prox_lo < 0.8 and lev_long > 1.3 and rng.random() < (0.14 + 0.10 * min(mm_stress, 1.5)):
                pred_f = -0.85 * min(lev_long / 2.0, 1.5)
                sh_flag = 1.0
                if abs(liq_f) < 1e-6:
                    liq_f -= 0.55 * min(lev_long, 2.0)
                    lev_long = max(0.3, lev_long * 0.65)
                    entry_long = log_p
            elif prox_hi < 0.8 and lev_short > 1.3 and rng.random() < (0.14 + 0.10 * min(mm_stress, 1.5)):
                pred_f = 0.85 * min(lev_short / 2.0, 1.5)
                sh_flag = 1.0
                if abs(liq_f) < 1e-6:
                    liq_f += 0.55 * min(lev_short, 2.0)
                    lev_short = max(0.3, lev_short * 0.65)
                    entry_short = log_p

        # 5. Inventory-Averse Market Makers
        noise_flow = float(rng.normal(0.0, 0.85))
        taker_flow = cta_f + sa_f + liq_f + pred_f + noise_flow
        mm_flow = -0.32 * mm_inv
        mm_inv = 0.86 * mm_inv + 0.40 * taker_flow
        half_spread = base_hs * (1.0 + 0.90 * mm_stress + 0.50 * max(vol_ratio - 1.0, 0.0))

        # Exogenous macro news jumps
        jump = 0.0
        if rng.random() < 0.02:
            jump = float(rng.normal(0.0, 3.2 * sigma_base))

        total_flow = taker_flow + mm_flow
        ret = k_perm * total_flow + jump
        ret = float(np.clip(ret, -0.12, 0.12))

        new_log_p = log_p + ret
        close_p = math.exp(new_log_p)

        # Realistic cascade & stop-hunt intrabar wicks
        base_wick = half_spread + sigma_now * abs(float(rng.normal(0.0, 0.55)))
        up_wick = base_wick + (0.0045 * scale_t * (abs(liq_f) + abs(pred_f)) if (liq_f > 0 or pred_f > 0) else 0.0)
        dn_wick = base_wick + (0.0045 * scale_t * (abs(liq_f) + abs(pred_f)) if (liq_f < 0 or pred_f < 0) else 0.0)
        hi_p = max(open_p, close_p) * math.exp(min(up_wick, 0.08))
        lo_p = min(open_p, close_p) * math.exp(-min(dn_wick, 0.08))

        closes[t] = close_p
        highs[t] = hi_p
        lows[t] = max(lo_p, 1e-8)
        volumes[t] = max(1.0, 1000.0 * (1.0 + 1.8 * abs(total_flow) + 4.0 * abs(liq_f) + 1.5 * sh_flag))

        forced_liq_flow[t] = liq_f
        mm_inv_stress[t] = mm_stress
        cta_flow_arr[t] = cta_f
        stat_arb_arr[t] = sa_f
        stop_hunt_flag[t] = sh_flag

        # Causal state updates for next bar
        log_p = new_log_p
        log_p_hist[t] = log_p
        ema_fast = 0.80 * ema_fast + 0.20 * log_p
        ema_slow = 0.96 * ema_slow + 0.04 * log_p
        anchor = 0.97 * anchor + 0.03 * log_p
        rv_var = 0.92 * rv_var + 0.08 * (ret * ret)
        prev_liq = liq_f

    bucket_ns = np.int64(tf_min) * NS_MIN
    open_ts = _START_2016_NS + np.arange(n, dtype=np.int64) * bucket_ns
    close_ts = open_ts + bucket_ns
    m1_s = np.arange(n, dtype=np.int64) * np.int64(tf_min)
    m1_e = m1_s + np.int64(tf_min)
    dt = pd.to_datetime(open_ts, unit="ns", utc=True)

    bars = BarData(
        timeframe=tf,
        tf_minutes=tf_min,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        open=np.ascontiguousarray(opens, dtype=np.float64),
        high=np.ascontiguousarray(highs, dtype=np.float64),
        low=np.ascontiguousarray(lows, dtype=np.float64),
        close=np.ascontiguousarray(closes, dtype=np.float64),
        volume=np.ascontiguousarray(volumes, dtype=np.float64),
        m1_start_idx=np.ascontiguousarray(m1_s, dtype=np.int64),
        m1_end_idx=np.ascontiguousarray(m1_e, dtype=np.int64),
        gap_before=np.zeros(n, dtype=np.int8),
        year=np.ascontiguousarray(dt.year.to_numpy(), dtype=np.int32),
        dow=np.ascontiguousarray(dt.day_of_week.to_numpy(), dtype=np.int8),
        hour_utc=np.ascontiguousarray(dt.hour.to_numpy(), dtype=np.int8),
        minute_utc=np.ascontiguousarray(dt.minute.to_numpy(), dtype=np.int8),
        day_id=np.ascontiguousarray(open_ts // (86400 * 1_000_000_000), dtype=np.int64),
    )
    ground_truth = {
        "forced_liquidation_flow": forced_liq_flow,
        "mm_inventory_stress": mm_inv_stress,
        "cta_herding_flow": cta_flow_arr,
        "stat_arb_flow": stat_arb_arr,
        "stop_hunt_flag": stop_hunt_flag,
    }
    return bars, ground_truth


def _summarize_scenario(r: np.ndarray) -> dict[str, float]:
    n = len(r)
    if n == 0:
        return {"sharpe": 0.0, "total_return_pct": 0.0, "max_dd_compounding_pct": 0.0}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    if sd <= 1e-12:
        sr = 0.0 if abs(mu) <= 1e-12 else math.copysign(3.0, mu)
    else:
        sr = float(mu / sd * math.sqrt(252.0))
    eq_final = float(np.prod(np.maximum(1.0 + r, 1e-6)))
    tot_ret_pct = (eq_final - 1.0) * 100.0
    dd_m = compute_compounding_dd_metrics(r)
    return {
        "sharpe": round(sr, 4),
        "total_return_pct": round(tot_ret_pct, 2),
        "max_dd_compounding_pct": float(dd_m["max_dd_pct_compounding"]),
    }


def _stationary_block_indices(rng: np.random.Generator, n: int, block_len: int = 20) -> np.ndarray:
    """Generate circular stationary bootstrap index sequence of length `n`."""
    p_restart = 1.0 / max(float(block_len), 1.0)
    idx = np.empty(n, dtype=np.int64)
    cur = int(rng.integers(0, n))
    idx[0] = cur
    restarts = rng.random(n) < p_restart
    jumps = rng.integers(0, n, size=n)
    for t in range(1, n):
        if restarts[t]:
            cur = int(jumps[t])
        else:
            cur = (cur + 1) % n
        idx[t] = cur
    return idx


def adversarial_game_theory_stress_test(
    daily_returns: np.ndarray,
    daily_returns_cost15x: np.ndarray | None = None,
    n_draws: int = 300,
    seed: int = 2026,
) -> dict[str, Any]:
    """Stress-test a daily return stream against 4 adversarial game-theoretic regimes.

    Scenarios:
      1. `copycat_crowding_decay`: linear front-running haircut ramping to 40% on positive days.
      2. `predatory_stop_hunt`: 1.35x tail amplification on bottom-decile loss days (`r < q10`).
      3. `liquidity_crisis_cost_surge`: 1.5x-2.5x cost drag during volatility spikes.
      4. `adversarial_block_bootstrap_p10`: worst-10% stationary block bootstrap path metrics.
    """
    r_raw = np.asarray(daily_returns, dtype=np.float64).ravel()
    r = np.where(np.isfinite(r_raw), r_raw, 0.0)
    n = len(r)
    if n < 10:
        empty_s = {"sharpe": 0.0, "total_return_pct": 0.0, "max_dd_compounding_pct": 0.0}
        return {
            "baseline": empty_s,
            "scenarios": {
                "copycat_crowding_decay": empty_s.copy(),
                "predatory_stop_hunt": empty_s.copy(),
                "liquidity_crisis_cost_surge": empty_s.copy(),
                "adversarial_block_bootstrap_p10": empty_s.copy(),
            },
            "nash_equilibrium_sharpe": 0.0,
            "adversarial_survival_score": 0.0,
            "passed_adversarial_gate": False,
        }

    baseline = _summarize_scenario(r)

    # 1. Copycat crowding decay (ramps from 0% to 40% haircut on positive days)
    ramp = np.linspace(0.0, 0.40, n, dtype=np.float64)
    r_crowd = np.where(r > 0.0, r * (1.0 - ramp), r)
    sc_crowd = _summarize_scenario(r_crowd)

    # 2. Predatory stop-hunt (1.35x tail amplification on bottom-decile loss days)
    q10 = float(np.quantile(r, 0.10))
    r_hunt = np.where((r < q10) & (r < 0.0), r * 1.35, r)
    sc_hunt = _summarize_scenario(r_hunt)

    # 3. Liquidity crisis cost surge (blends 1.5x-2.5x cost drag during vol spikes)
    vol20 = np.empty(n, dtype=np.float64)
    cs_abs = np.concatenate(([0.0], np.cumsum(r * r)))
    for t in range(n):
        lo = max(0, t - 19)
        vol20[t] = math.sqrt(max((cs_abs[t + 1] - cs_abs[lo]) / float(t - lo + 1), 0.0))
    q75_v = float(np.quantile(vol20, 0.75))
    q95_v = max(float(np.quantile(vol20, 0.95)), q75_v + 1e-8)
    spike_u = np.clip((vol20 - q75_v) / (q95_v - q75_v), 0.0, 1.0)

    if daily_returns_cost15x is not None and len(daily_returns_cost15x) == n:
        c15_raw = np.asarray(daily_returns_cost15x, dtype=np.float64).ravel()
        c15 = np.where(np.isfinite(c15_raw), c15_raw, r)
        # c15 reflects 1.5x cost -> delta_half = 0.5x base cost; 1.0x..3.0x delta = 1.5x..2.5x total
        delta_half = np.maximum(0.0, r - c15)
        extra_mult = 1.0 + 2.0 * spike_u
        r_liq = r - extra_mult * delta_half
    else:
        # Conservative vol-proportional cost drag escalating during volatility spikes
        drag_bps_frac = (0.015 + 0.045 * spike_u) * vol20
        r_liq = r - drag_bps_frac
    sc_liq = _summarize_scenario(r_liq)

    # 4. Adversarial stationary block bootstrap (worst 10% path)
    rng = np.random.default_rng(int(seed))
    draws = max(20, int(n_draws))
    block_len = max(5, min(20, n // 4))
    bs_sharpes = np.empty(draws, dtype=np.float64)
    bs_rets = np.empty(draws, dtype=np.float64)
    bs_dds = np.empty(draws, dtype=np.float64)
    sqrt_ann = math.sqrt(252.0)

    for d in range(draws):
        idx = _stationary_block_indices(rng, n, block_len=block_len)
        rd = r[idx]
        mu_d = float(np.mean(rd))
        sd_d = float(np.std(rd, ddof=1)) if n > 1 else 0.0
        bs_sharpes[d] = (0.0 if abs(mu_d) <= 1e-12 else math.copysign(3.0, mu_d)) if sd_d <= 1e-12 else mu_d / sd_d * sqrt_ann
        eq = np.cumprod(np.maximum(1.0 + rd, 1e-6))
        pk = np.maximum.accumulate(np.maximum(eq, 1.0))
        bs_rets[d] = (float(eq[-1]) - 1.0) * 100.0
        bs_dds[d] = float(np.max((pk - eq) / pk * 100.0))

    sc_bs = {
        "sharpe": round(float(np.quantile(bs_sharpes, 0.10)), 4),
        "total_return_pct": round(float(np.quantile(bs_rets, 0.10)), 2),
        "max_dd_compounding_pct": round(float(np.quantile(bs_dds, 0.90)), 2),
    }

    scenarios = {
        "copycat_crowding_decay": sc_crowd,
        "predatory_stop_hunt": sc_hunt,
        "liquidity_crisis_cost_surge": sc_liq,
        "adversarial_block_bootstrap_p10": sc_bs,
    }

    nash_sr = float(min(sc["sharpe"] for sc in scenarios.values()))
    max_dd = float(max(sc["max_dd_compounding_pct"] for sc in scenarios.values()))
    base_sr = float(baseline["sharpe"])

    sr_score = float(np.clip((nash_sr + 0.50) / 2.00, 0.0, 1.0))
    dd_score = float(np.clip(1.0 - max_dd / 45.0, 0.0, 1.0))
    ret_score = float(np.clip(nash_sr / max(base_sr, 0.10), 0.0, 1.0)) if base_sr > 0.0 else 0.0
    survival = float(np.clip(0.50 * sr_score + 0.30 * dd_score + 0.20 * ret_score, 0.0, 1.0))
    passed = bool(nash_sr > 0.25 and max_dd < 35.0 and survival >= 0.45)

    return {
        "baseline": baseline,
        "scenarios": scenarios,
        "nash_equilibrium_sharpe": round(nash_sr, 4),
        "adversarial_survival_score": round(survival, 4),
        "passed_adversarial_gate": passed,
    }
