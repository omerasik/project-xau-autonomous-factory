"""Causal Alpha Decay Estimation, Rolling Decay Hazard & Institutional Capacity Modeling.

Provides:
1. `estimate_causal_alpha_decay`: rolling Sharpe slope, exponential half-life, and decay detection.
2. `rolling_causal_decay_hazard`: strictly causal (t sees ONLY 0..t-1) hazard matrix in [0, 1]
   for dynamic sleeve de-weighting / rotation before structural collapse compounds.
3. `estimate_strategy_capacity_and_small_cap_edge`: calibrated ADV + Almgren-Chriss square-root
   market impact curve across all Project XAU asset classes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Calibrated institutional venue ADV (USD), baseline half-spread (bps),
# Almgren-Chriss eta impact coefficient, daily volatility (bps),
# typical intraday-normalized base stop width fraction, and max leverage.
_CLASS_CALIBRATIONS: dict[str, dict[str, float]] = {
    "FX_Major": {
        "adv_usd": 4.0e10,
        "spread_bps_half": 0.35,
        "eta": 0.55,
        "sigma_daily_bps": 55.0,
        "stop_vol_mult": 0.90,
        "min_stop_frac": 0.0012,
        "max_leverage": 30.0,
    },
    "FX_Carry": {
        "adv_usd": 1.6e10,
        "spread_bps_half": 0.70,
        "eta": 0.65,
        "sigma_daily_bps": 75.0,
        "stop_vol_mult": 0.90,
        "min_stop_frac": 0.0018,
        "max_leverage": 30.0,
    },
    "Metals": {
        "adv_usd": 2.5e10,
        "spread_bps_half": 0.75,
        "eta": 0.65,
        "sigma_daily_bps": 100.0,
        "stop_vol_mult": 0.95,
        "min_stop_frac": 0.0020,
        "max_leverage": 30.0,
    },
    "US_Index": {
        "adv_usd": 3.5e10,
        "spread_bps_half": 0.80,
        "eta": 0.60,
        "sigma_daily_bps": 115.0,
        "stop_vol_mult": 0.95,
        "min_stop_frac": 0.0025,
        "max_leverage": 20.0,
    },
    "Energy": {
        "adv_usd": 1.5e10,
        "spread_bps_half": 1.50,
        "eta": 0.75,
        "sigma_daily_bps": 190.0,
        "stop_vol_mult": 0.90,
        "min_stop_frac": 0.0040,
        "max_leverage": 20.0,
    },
    "Crypto": {
        "adv_usd": 6.0e9,
        "spread_bps_half": 2.20,
        "eta": 0.85,
        "sigma_daily_bps": 320.0,
        "stop_vol_mult": 0.85,
        "min_stop_frac": 0.0060,
        "max_leverage": 5.0,
    },
}

_SYMBOL_ADV_OVERRIDES: dict[str, dict[str, float]] = {
    "EURUSD": {"adv_usd": 6.0e10, "spread_bps_half": 0.30, "sigma_daily_bps": 52.0},
    "USDCAD": {"adv_usd": 1.5e10, "spread_bps_half": 0.45, "sigma_daily_bps": 50.0},
    "USDJPY": {"adv_usd": 3.5e10, "spread_bps_half": 0.35, "sigma_daily_bps": 62.0},
    "GBPJPY": {"adv_usd": 1.2e10, "spread_bps_half": 0.80, "sigma_daily_bps": 82.0},
    "AUDJPY": {"adv_usd": 1.0e10, "spread_bps_half": 0.75, "sigma_daily_bps": 78.0},
    "XAUUSD": {"adv_usd": 2.5e10, "spread_bps_half": 0.75, "sigma_daily_bps": 100.0},
    "SPXUSD": {"adv_usd": 4.0e10, "spread_bps_half": 0.75, "sigma_daily_bps": 105.0},
    "NSXUSD": {"adv_usd": 3.0e10, "spread_bps_half": 0.90, "sigma_daily_bps": 135.0},
    "BCOUSD": {"adv_usd": 1.5e10, "spread_bps_half": 1.50, "sigma_daily_bps": 195.0},
    "BTCUSDT": {"adv_usd": 8.0e9, "spread_bps_half": 2.00, "sigma_daily_bps": 300.0},
    "ETHUSDT": {"adv_usd": 4.0e9, "spread_bps_half": 2.50, "sigma_daily_bps": 380.0},
}


def _ann_sharpe(x: np.ndarray, obs_per_year: float = 252.0) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd <= 1e-12:
        return 0.0 if abs(mu) <= 1e-12 else float(math.copysign(3.0, mu))
    return float(mu / sd * math.sqrt(obs_per_year))


def estimate_causal_alpha_decay(
    daily_returns: np.ndarray,
    window_short: int = 90,
    window_long: int = 360,
) -> dict[str, Any]:
    """Estimate rolling Sharpe decay slope, alpha half-life, and decay regime status.

    Operates strictly sequentially on the provided historical return series.
    Handles empty, short, and constant arrays gracefully without division-by-zero.
    """
    r_raw = np.asarray(daily_returns, dtype=np.float64).ravel()
    r = r_raw[np.isfinite(r_raw)]
    n = len(r)
    if n == 0:
        return {
            "rolling_sharpe_decay_slope": 0.0,
            "half_life_days": None,
            "recent_vs_historical_ratio": 1.0,
            "recent_sharpe": 0.0,
            "historical_sharpe": 0.0,
            "is_decaying": False,
            "n_obs": 0,
        }

    # Short / near-constant guard
    if n < 20 or float(np.std(r, ddof=1)) <= 1e-12:
        sr = _ann_sharpe(r)
        return {
            "rolling_sharpe_decay_slope": 0.0,
            "half_life_days": None,
            "recent_vs_historical_ratio": 1.0,
            "recent_sharpe": round(sr, 4),
            "historical_sharpe": round(sr, 4),
            "is_decaying": False,
            "n_obs": int(n),
        }

    w_s = max(10, min(int(window_short), n // 3)) if n >= 30 else n
    recent = r[-w_s:]
    hist_pool = r[:-w_s] if (n - w_s) >= 15 else r
    if len(hist_pool) > int(window_long) and int(window_long) >= w_s:
        hist = hist_pool[-int(window_long) :]
    else:
        hist = hist_pool

    recent_sr = _ann_sharpe(recent)
    hist_sr = _ann_sharpe(hist)

    if abs(hist_sr) > 1e-6:
        if hist_sr > 0.0:
            ratio = float(np.clip(recent_sr / hist_sr, -10.0, 10.0))
        else:
            ratio = 2.0 if recent_sr >= 0.0 else float(np.clip(hist_sr / min(recent_sr, -1e-6), 0.0, 5.0))
    else:
        ratio = 1.0 if abs(recent_sr) <= 1e-6 else (2.0 if recent_sr > 0.0 else 0.0)

    # Rolling Sharpe trajectory regression (slope per trading year)
    roll_win = max(15, min(int(window_short), n // 3))
    step = max(1, roll_win // 6)
    xs: list[float] = []
    ys: list[float] = []
    for end in range(roll_win, n + 1, step):
        seg = r[end - roll_win : end]
        xs.append(float(end))
        ys.append(_ann_sharpe(seg))
    if not xs or xs[-1] < float(n):
        xs.append(float(n))
        ys.append(_ann_sharpe(r[n - roll_win : n]))

    slope_per_year = 0.0
    half_life_days: float | None = None
    if len(xs) >= 3:
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        x_yr = x_arr / 252.0
        xc = x_yr - float(np.mean(x_yr))
        denom = float(np.dot(xc, xc))
        if denom > 1e-12:
            slope_per_year = float(np.dot(xc, y_arr - float(np.mean(y_arr))) / denom)

        # Estimate exponential half-life only when Sharpe trajectory is decaying
        if slope_per_year < -1e-4:
            pos_mask = y_arr > 0.05
            if int(np.sum(pos_mask)) >= 3 and (recent_sr < hist_sr or float(y_arr[-1]) < float(y_arr[0])):
                xp = x_arr[pos_mask]
                lyp = np.log(y_arr[pos_mask])
                xpc = xp - float(np.mean(xp))
                p_denom = float(np.dot(xpc, xpc))
                if p_denom > 1e-12:
                    lam_day = -float(np.dot(xpc, lyp - float(np.mean(lyp))) / p_denom)
                    if lam_day > 1e-6:
                        half_life_days = float(np.clip(math.log(2.0) / lam_day, 1.0, 36500.0))

            if half_life_days is None and hist_sr > 0.05 and recent_sr < hist_sr:
                rate_per_day = max(-slope_per_year / 252.0, 1e-6)
                half_life_days = float(np.clip(0.5 * hist_sr / rate_per_day, 1.0, 36500.0))

    min_len_decay = max(40, min(int(window_short), 60))
    is_decaying = False
    if n >= min_len_decay:
        if recent_sr < hist_sr - 0.35 and slope_per_year < -0.15:
            is_decaying = True
        elif hist_sr > 0.30 and ratio < 0.55 and slope_per_year < -0.05:
            is_decaying = True
        elif hist_sr > 0.10 and recent_sr < -0.25 and slope_per_year < 0.0:
            is_decaying = True

    return {
        "rolling_sharpe_decay_slope": round(slope_per_year, 4),
        "half_life_days": round(half_life_days, 2) if half_life_days is not None else None,
        "recent_vs_historical_ratio": round(ratio, 4),
        "recent_sharpe": round(recent_sr, 4),
        "historical_sharpe": round(hist_sr, 4),
        "is_decaying": bool(is_decaying),
        "n_obs": int(n),
    }


def rolling_causal_decay_hazard(
    daily_matrix: np.ndarray,
    active_mask: np.ndarray | None = None,
    window_short: int = 63,
    window_long: int = 252,
) -> np.ndarray:
    """Compute strictly causal rolling alpha-decay hazard matrix in [0.0, 1.0].

    CRITICAL CAUSALITY:
        `hazard[t, m]` uses ONLY returns from `0..t-1` (strictly excluding row `t`).
        Perturbing `daily_matrix[t_cut:]` leaves `hazard[:t_cut + 1]` bitwise identical.

    Combines:
      1. Short vs prior-long rolling Sharpe collapse penalty,
      2. Absolute negative trailing short Sharpe penalty,
      3. Consecutive active days with negative short rolling expectancy (21-day mean < 0).
    """
    arr = np.asarray(daily_matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D daily_matrix, got shape {arr.shape}")

    t_len, m_len = arr.shape
    hazard = np.zeros((t_len, m_len), dtype=np.float64)
    if t_len == 0 or m_len == 0:
        return hazard

    if active_mask is None:
        mask = np.isfinite(arr)
    else:
        mask = np.asarray(active_mask, dtype=bool)
        if mask.ndim == 1 and m_len == 1:
            mask = mask.reshape(-1, 1)
        if mask.shape != arr.shape:
            raise ValueError(f"active_mask shape {mask.shape} != daily_matrix shape {arr.shape}")
        mask = mask & np.isfinite(arr)

    ws = max(10, int(window_short))
    wl = max(ws + 10, int(window_long))
    exp_win = max(5, min(21, ws))
    sqrt_ann = math.sqrt(252.0)

    for m in range(m_len):
        col_mask = mask[:, m]
        active_idx = np.flatnonzero(col_mask)
        k_len = len(active_idx)
        if k_len < 20:
            continue

        x = arr[active_idx, m]
        # Prefix cumulative sums over strictly active observations (1-indexed via leading 0)
        cs1 = np.empty(k_len + 1, dtype=np.float64)
        cs2 = np.empty(k_len + 1, dtype=np.float64)
        cs1[0] = 0.0
        cs2[0] = 0.0
        np.cumsum(x, out=cs1[1:])
        np.cumsum(x * x, out=cs2[1:])

        # Active count available strictly BEFORE day t: count(active_idx < t)
        cnt_before = np.searchsorted(active_idx, np.arange(t_len), side="left")
        # Evaluate only on k >= 20 unique active states (O(k_len), exact causal mapping)
        h_by_k = np.zeros(k_len + 1, dtype=np.float64)

        streak = 0
        # Walk active prefix count k = 1..k_len so consecutive negative expectancy streak
        # tracks strictly active days 0..k-1.
        for k in range(1, k_len + 1):
            w_e = exp_win if k >= exp_win else k
            if k >= 5:
                mean_e = (cs1[k] - cs1[k - w_e]) / float(w_e)
                if mean_e < 0.0:
                    streak += 1
                else:
                    streak = 0

            if k < 20:
                continue

            # Short trailing window
            ns = ws if k >= ws else k
            s1_s = cs1[k] - cs1[k - ns]
            s2_s = cs2[k] - cs2[k - ns]
            mu_s = s1_s / float(ns)
            var_s = max((s2_s - ns * mu_s * mu_s) / max(ns - 1, 1), 0.0)
            sd_s = math.sqrt(var_s)
            if sd_s <= 1e-10:
                sr_s = 0.0 if abs(mu_s) <= 1e-12 else math.copysign(3.0, mu_s)
            else:
                sr_s = mu_s / sd_s * sqrt_ann

            # Historical reference strictly before the short window when >= 20 prior obs exist
            k_long_start = max(0, k - wl)
            k_short_start = k - ns
            np_prev = k_short_start - k_long_start
            if np_prev >= 20:
                s1_p = cs1[k_short_start] - cs1[k_long_start]
                s2_p = cs2[k_short_start] - cs2[k_long_start]
                mu_p = s1_p / float(np_prev)
                var_p = max((s2_p - np_prev * mu_p * mu_p) / max(np_prev - 1, 1), 0.0)
                sd_p = math.sqrt(var_p)
                if sd_p <= 1e-10:
                    sr_prev = 0.0 if abs(mu_p) <= 1e-12 else math.copysign(3.0, mu_p)
                else:
                    sr_prev = mu_p / sd_p * sqrt_ann
            else:
                nl = k - k_long_start
                s1_l = cs1[k] - cs1[k_long_start]
                s2_l = cs2[k] - cs2[k_long_start]
                mu_l = s1_l / float(nl)
                var_l = max((s2_l - nl * mu_l * mu_l) / max(nl - 1, 1), 0.0)
                sd_l = math.sqrt(var_l)
                if sd_l <= 1e-10:
                    sr_prev = 0.0 if abs(mu_l) <= 1e-12 else math.copysign(3.0, mu_l)
                else:
                    sr_prev = mu_l / sd_l * sqrt_ann

            # 1) Sharpe drop from previously healthy regime
            drop = max(sr_prev, 0.0) - sr_s
            drop_comp = min(max((drop - 0.50) / 2.20, 0.0), 1.0)
            # 2) Negative short-window Sharpe magnitude
            neg_sr_comp = min(max(-sr_s / 2.0, 0.0), 1.0)
            # 3) Consecutive negative rolling expectancy duration
            consec_neg_comp = min(max(float(streak) / float(ws), 0.0), 1.0)

            h = 0.45 * drop_comp + 0.30 * neg_sr_comp + 0.25 * consec_neg_comp
            h_by_k[k] = min(max(h, 0.0), 1.0)

        hazard[:, m] = h_by_k[cnt_before]

    return hazard


def estimate_strategy_capacity_and_small_cap_edge(
    net_r_total: float,
    n_trades: int,
    elapsed_years: float,
    symbol: str,
    asset_class: str,
    avg_hold_bars: float = 12.0,
    tf_minutes: int = 60,
) -> dict[str, Any]:
    """Model strategy market impact and capacity via Almgren-Chriss square-root law.

    `impact_bps(aum) = spread_bps_half + eta_class * sigma_daily_bps * sqrt(order_usd(aum) / adv_usd)`

    Assumes 1% equity risk per trade with notional order size implied by holding-horizon
    scaled stop width, capped by asset-class leverage.
    """
    base = _CLASS_CALIBRATIONS.get(asset_class, _CLASS_CALIBRATIONS["FX_Major"]).copy()
    sym_upper = str(symbol).upper()
    if sym_upper in _SYMBOL_ADV_OVERRIDES:
        base.update(_SYMBOL_ADV_OVERRIDES[sym_upper])

    adv_usd = float(base["adv_usd"])
    spread_half_bps = float(base["spread_bps_half"])
    eta = float(base["eta"])
    sigma_daily_bps = float(base["sigma_daily_bps"])
    sigma_daily_frac = sigma_daily_bps * 1e-4

    hold_hours = max(float(avg_hold_bars) * max(float(tf_minutes), 1.0) / 60.0, 0.25)
    stop_frac = float(
        np.clip(
            sigma_daily_frac * float(base["stop_vol_mult"]) * math.sqrt(hold_hours / 24.0),
            float(base["min_stop_frac"]),
            0.15,
        )
    )
    risk_frac = 0.01
    eff_leverage = min(risk_frac / stop_frac, float(base["max_leverage"]))

    n_tr = max(int(n_trades), 0)
    yrs = max(float(elapsed_years), 0.05)
    edge_per_trade_r = float(net_r_total) / float(n_tr) if n_tr > 0 else 0.0
    net_edge_bps = edge_per_trade_r * stop_frac * 10_000.0
    gross_edge_bps = max(0.0, net_edge_bps + spread_half_bps)

    def _impact_bps(aum_usd: float) -> float:
        order_usd = float(aum_usd) * eff_leverage
        return spread_half_bps + eta * sigma_daily_bps * math.sqrt(max(order_usd, 0.0) / adv_usd)

    aum_levels = (
        ("25k", 25_000.0),
        ("100k", 100_000.0),
        ("1m", 1_000_000.0),
        ("10m", 10_000_000.0),
        ("50m", 50_000_000.0),
        ("500m", 500_000_000.0),
    )
    impacts = {label: _impact_bps(aum) for label, aum in aum_levels}

    if gross_edge_bps > 1e-9:
        ret_100k = float(np.clip((gross_edge_bps - impacts["100k"]) / gross_edge_bps, 0.0, 1.0))
        ret_500m = float(np.clip((gross_edge_bps - impacts["500m"]) / gross_edge_bps, 0.0, 1.0))
        # AUM at which incremental impact above half-spread erodes 50% of gross edge
        target_inc_bps = 0.50 * gross_edge_bps
        order_cap = adv_usd * (target_inc_bps / max(eta * sigma_daily_bps, 1e-9)) ** 2
        max_capacity_usd = float(order_cap / max(eff_leverage, 1e-9))
        # High when $100k retains >85% of alpha while $500M loses substantial edge
        viability = float(np.clip((ret_100k - 0.50) / 0.45, 0.0, 1.0))
        erosion_gap = max(0.0, ret_100k - ret_500m)
        small_cap_score = float(
            np.clip(viability * (0.25 + 0.75 * min(erosion_gap / 0.40, 1.0)), 0.0, 1.0)
        )
    else:
        ret_100k = 0.0
        ret_500m = 0.0
        max_capacity_usd = 0.0
        small_cap_score = 0.0

    return {
        "symbol": sym_upper,
        "asset_class": str(asset_class),
        "adv_usd": adv_usd,
        "edge_per_trade_r": round(edge_per_trade_r, 4),
        "gross_edge_bps": round(gross_edge_bps, 4),
        "stop_width_bps": round(stop_frac * 10_000.0, 2),
        "effective_leverage": round(eff_leverage, 3),
        "trades_per_year": round(float(n_tr) / yrs, 2),
        "impact_at_25k_bps": round(impacts["25k"], 4),
        "impact_at_100k_bps": round(impacts["100k"], 4),
        "impact_at_1m_bps": round(impacts["1m"], 4),
        "impact_at_10m_bps": round(impacts["10m"], 4),
        "impact_at_50m_bps": round(impacts["50m"], 4),
        "impact_at_500m_bps": round(impacts["500m"], 4),
        "edge_retention_at_100k": round(ret_100k, 4),
        "edge_retention_at_500m": round(ret_500m, 4),
        "max_capacity_usd": round(max_capacity_usd, 2),
        "small_cap_advantage_score": round(small_cap_score, 4),
    }
