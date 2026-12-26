"""Phase 3 Strictly Causal Regime-Aware & Post-Event Transition Alpha Library.

Six genuinely new, multi-asset scale-invariant alpha signals designed for 1% risk/trade:
  1. `volatility_squeeze_breakout`  : Causal BB/Keltner compression + expansion impulse
  2. `post_shock_fade`              : Causal fade strictly after extreme jump/range shock settles
  3. `multi_horizon_hurst_switch`   : Causal trend (H > 0.54), mean-reversion (H < 0.44), flat in [0.44, 0.54]
  4. `liquidity_sweep_reversal`     : Causal stop-hunt wick sweep beyond prior N-bar H/L with close back inside
  5. `asymmetric_skew_trend`        : Causal rolling return skewness + directional trend alignment
  6. `vol_adjusted_carry_momentum`  : Causal volatility-normalized multi-horizon momentum cascade

STRICT CAUSALITY & PREFIX-INVARIANCE GUARANTEE:
  - Every function obeys exact prefix invariance: `f(bars[:t]) == f(bars)[:t]` bit-for-bit
    for ALL prefix lengths `0 <= t <= len(bars)`.
  - Warmup masking uses a fixed constant (`warmup`, never `n // k`) so output never depends on total length `n`.
  - Zero `np.roll`, zero future indexing, zero full-series normalization, and zero self-inclusive breakout channels.
  - Every signal returns `(sig_int8, exit_long_bool, exit_short_bool)` as C-contiguous 1D arrays.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from numba import njit

from xau_factory.data.timeframes import BarData
from xau_factory.features.math_features import (
    bipower_jump_ratio,
    distribution_features,
    rolling_std,
    rolling_zscore,
)
from xau_factory.features.tech_features import (
    bollinger_bands,
    donchian,
    ema,
    sma,
    wilder_atr,
)

DEFAULT_WARMUP: int = 120


def _empty_signal_tuple(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.zeros(n, dtype=np.int8),
        np.zeros(n, dtype=np.bool_),
        np.zeros(n, dtype=np.bool_),
    )


def _finalize_outputs(
    sig: np.ndarray,
    exit_long: np.ndarray,
    exit_short: np.ndarray,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforce exact dtypes, C-contiguity, and fixed-constant causal warmup."""
    n = len(sig)
    w = min(max(int(warmup), 0), n)
    if w > 0:
        sig[:w] = 0
        exit_long[:w] = False
        exit_short[:w] = False
    return (
        np.ascontiguousarray(sig, dtype=np.int8),
        np.ascontiguousarray(exit_long, dtype=np.bool_),
        np.ascontiguousarray(exit_short, dtype=np.bool_),
    )


# ---------------------------------------------------------------------------
# Strictly Causal Numba Kernels (Sequential, No fastmath, Bit-for-Bit Prefix Invariant)
# ---------------------------------------------------------------------------

@njit
def _safe_log_returns_numba(close: np.ndarray) -> np.ndarray:
    n = len(close)
    r = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        c0 = close[i - 1] if close[i - 1] > 1e-12 else 1e-12
        c1 = close[i] if close[i] > 1e-12 else 1e-12
        r[i] = math.log(c1 / c0)
    return r


@njit
def _causal_ema_skip_nan(x: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal EMA that begins once the first finite value arrives."""
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n == 0:
        return out
    k = 2.0 / (w + 1.0)
    started = False
    val = 0.0
    for i in range(n):
        v = x[i]
        if np.isfinite(v):
            if not started:
                val = v
                started = True
            else:
                val = v * k + val * (1.0 - k)
            out[i] = val
        elif started:
            out[i] = val
    return out


@njit
def _lo_mackinlay_vr_hurst(close: np.ndarray, w: int, q: int) -> np.ndarray:
    """Strictly causal unbiased Lo-MacKinlay Variance-Ratio Hurst estimator at window w, lag q.

    Centered exactly at H = 0.50 on pure random walks (removes finite-sample overlapping bias).
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= q + 2 or q < 2 or n <= w:
        return out

    lp = np.empty(n, dtype=np.float64)
    for i in range(n):
        lp[i] = math.log(close[i] if close[i] > 1e-12 else 1e-12)

    r = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        r[i] = lp[i] - lp[i - 1]

    m_deg = float(q) * float(w - q + 1) * (1.0 - float(q) / float(w))
    inv_2logq = 0.5 / math.log(float(q))

    for i in range(w, n):
        # 1-bar returns strictly over [i - w + 1 .. i]
        mu = (lp[i] - lp[i - w]) / float(w)
        s1 = 0.0
        for j in range(i - w + 1, i + 1):
            d = r[j] - mu
            s1 += d * d
        v1 = s1 / float(w - 1)
        if v1 <= 1e-22:
            out[i] = 0.5
            continue

        # q-bar overlapping returns strictly over [i - w + q .. i]
        qmu = float(q) * mu
        sq = 0.0
        for j in range(i - w + q, i + 1):
            rq = lp[j] - lp[j - q]
            dq = rq - qmu
            sq += dq * dq
        vq = sq / m_deg
        if vq <= 1e-22:
            out[i] = 0.0
            continue

        vr = vq / v1
        h = 0.5 + math.log(vr) * inv_2logq
        if h < 0.0:
            h = 0.0
        elif h > 1.0:
            h = 1.0
        out[i] = h
    return out


def multi_horizon_hurst(
    close: np.ndarray,
    w_short: int = 48,
    w_long: int = 96,
) -> np.ndarray:
    """Strictly causal multi-horizon unbiased Variance-Ratio Hurst composite.

    Blends short-window (lags 2, 4) and long-window (lags 4, 8) Lo-MacKinlay
    estimators to reduce estimation noise while remaining strictly finite-window causal.
    """
    c = np.ascontiguousarray(close, dtype=np.float64)
    n = len(c)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    hs2 = _lo_mackinlay_vr_hurst(c, w_short, 2)
    hs4 = _lo_mackinlay_vr_hurst(c, w_short, 4)
    hl4 = _lo_mackinlay_vr_hurst(c, w_long, 4)
    hl8 = _lo_mackinlay_vr_hurst(c, w_long, 8)
    h_short = 0.5 * (hs2 + hs4)
    h_long = 0.5 * (hl4 + hl8)
    return 0.5 * (h_short + h_long)


@njit
def _squeeze_breakout_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    bb_mid: np.ndarray,
    bb_sd: np.ndarray,
    kc_mid: np.ndarray,
    atr: np.ndarray,
    sq_ratio_z: np.ndarray,
    bb_mult: float,
    kc_mult: float,
    min_squeeze_bars: int,
    release_window: int,
    mom_lb: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    sq_streak = 0
    armed = False
    age_since_sq = 999999
    prev_bb_half = np.nan
    th = threshold if threshold > 0.4 else 0.4
    inv_sqrt_m = 1.0 / math.sqrt(float(mom_lb))

    for i in range(n):
        bm = bb_mid[i]
        sd = bb_sd[i]
        km = kc_mid[i]
        a = atr[i]
        if not (np.isfinite(bm) and np.isfinite(sd) and np.isfinite(km) and np.isfinite(a) and a > 1e-12):
            prev_bb_half = np.nan
            continue

        bb_half = bb_mult * sd
        kc_half = kc_mult * a
        rz = sq_ratio_z[i]
        # Causal compression: BB inside Keltner OR relative BB/KC ratio strongly compressed
        is_squeezed = (bb_half < kc_half) or (np.isfinite(rz) and rz < -0.75)

        # Momentum acceleration (strictly causal)
        mom_norm = 0.0
        if i >= mom_lb:
            mom_norm = (close[i] - close[i - mom_lb]) * inv_sqrt_m / a

        # Exits: close crosses back through Keltner midline or strong counter-momentum
        if close[i] < km or mom_norm < -0.75:
            ex_l[i] = True
        if close[i] > km or mom_norm > 0.75:
            ex_s[i] = True

        # Check armed state strictly from PRIOR bars [0..i-1] before updating state for bar i
        expanding = np.isfinite(prev_bb_half) and (bb_half > prev_bb_half)
        bar_rng = high[i] - low[i]
        vol_impulse = expanding and (bar_rng >= 0.65 * a)

        if armed and age_since_sq <= release_window and vol_impulse and i >= 1:
            mid_ref = 0.5 * (bm + km)
            band_pad = max(0.85 * th * sd, 0.55 * th * a)
            if close[i] > mid_ref + band_pad and close[i] > close[i - 1] and mom_norm > 0.30 * th:
                sig[i] = 1
                armed = False
                age_since_sq = 999999
            elif close[i] < mid_ref - band_pad and close[i] < close[i - 1] and mom_norm < -0.30 * th:
                sig[i] = -1
                armed = False
                age_since_sq = 999999

        # Update compression state with bar i for subsequent bars
        if is_squeezed:
            sq_streak += 1
            if sq_streak >= min_squeeze_bars:
                armed = True
                age_since_sq = 0
        else:
            sq_streak = 0
            if armed:
                age_since_sq += 1
                if age_since_sq > release_window:
                    armed = False

        prev_bb_half = bb_half

    return sig, ex_l, ex_s


@njit
def _post_shock_fade_kernel(
    open_a: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    lr: np.ndarray,
    lr_std: np.ndarray,
    jump_ratio: np.ndarray,
    eq_ema: np.ndarray,
    shock_atr_mult: float,
    shock_z_mult: float,
    settle_min_bars: int,
    settle_max_bars: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    eff_atr_mult = shock_atr_mult * (0.85 + 0.15 * th)
    eff_z_mult = shock_z_mult * (0.85 + 0.15 * th)

    # Track strictly past shock state (shock bar itself NEVER generates a fade!)
    active_shock_dir = 0  # +1 up-shock (candidate short fade), -1 down-shock (candidate long fade)
    shock_bar_idx = -100000
    shock_high = 0.0
    shock_low = 0.0
    shock_range = 0.0

    for i in range(2, n):
        prev_atr = atr[i - 1]
        prev_sd = lr_std[i - 1]
        eq = eq_ema[i]
        if not (np.isfinite(prev_atr) and prev_atr > 1e-12 and np.isfinite(eq)):
            continue

        bar_rng = high[i] - low[i]
        bar_ret = lr[i]
        ret_z = (bar_ret / prev_sd) if (np.isfinite(prev_sd) and prev_sd > 1e-12) else 0.0
        jr = jump_ratio[i] if np.isfinite(jump_ratio[i]) else 0.0

        # Exits: mean reversion back to equilibrium EMA or new shock invalidation
        if close[i] >= eq:
            ex_l[i] = True
        if close[i] <= eq:
            ex_s[i] = True

        # Detect if bar i ITSELF is an extreme shock bar
        body = close[i] - open_a[i]
        is_big_range = bar_rng >= eff_atr_mult * prev_atr
        is_big_jump = abs(ret_z) >= eff_z_mult
        is_shock = (is_big_range and abs(ret_z) >= 1.6) or (is_big_jump and (bar_rng >= 1.5 * prev_atr or jr >= 0.30))

        if is_shock:
            # Record shock event; NEVER fade on the shock bar itself
            shock_dir = 1 if (body > 0.0 or (body == 0.0 and bar_ret > 0.0)) else -1
            active_shock_dir = shock_dir
            shock_bar_idx = i
            shock_high = high[i]
            shock_low = low[i]
            shock_range = bar_rng
            # Shock against open position triggers immediate protective exit
            if shock_dir == -1:
                ex_l[i] = True
            else:
                ex_s[i] = True
            continue

        # Evaluate strictly POST-SHOCK settlement (age >= settle_min_bars)
        if active_shock_dir != 0:
            age = i - shock_bar_idx
            if age > settle_max_bars:
                active_shock_dir = 0
                continue

            # If panic continues and breaks the shock extreme, shock has NOT settled yet
            if active_shock_dir == -1 and low[i] < shock_low:
                shock_low = low[i]
                shock_bar_idx = i
                if bar_rng > shock_range:
                    shock_range = bar_rng
                continue
            if active_shock_dir == 1 and high[i] > shock_high:
                shock_high = high[i]
                shock_bar_idx = i
                if bar_rng > shock_range:
                    shock_range = bar_rng
                continue

            if age >= settle_min_bars:
                clv = (2.0 * close[i] - high[i] - low[i]) / max(bar_rng, 1e-12)
                settled_vol = bar_rng <= 0.78 * shock_range
                dist_from_eq = (eq - close[i]) / prev_atr  # positive when below equilibrium

                if active_shock_dir == -1:
                    # Down-shock settled -> fade LONG once buyers stabilize & price still below equilibrium
                    if settled_vol and close[i] > open_a[i] and clv > 0.05 and dist_from_eq >= 0.35 * th:
                        sig[i] = 1
                        active_shock_dir = 0
                elif active_shock_dir == 1:
                    # Up-shock settled -> fade SHORT once sellers stabilize & price still above equilibrium
                    if settled_vol and close[i] < open_a[i] and clv < -0.05 and (-dist_from_eq) >= 0.35 * th:
                        sig[i] = -1
                        active_shock_dir = 0

    return sig, ex_l, ex_s


@njit
def _multi_horizon_hurst_switch_kernel(
    close: np.ndarray,
    hurst: np.ndarray,
    ema_fast: np.ndarray,
    ema_slow: np.ndarray,
    hh_prior: np.ndarray,
    ll_prior: np.ndarray,
    sma_mr: np.ndarray,
    sd_mr: np.ndarray,
    hurst_trend_th: float,
    hurst_mr_th: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    mr_z_th = max(1.0, 1.35 * th)

    prev_dev_z = 0.0
    prev_has_dev = False

    for i in range(1, n):
        h = hurst[i]
        ef = ema_fast[i]
        es = ema_slow[i]
        sm = sma_mr[i]
        sd = sd_mr[i]

        has_dev = np.isfinite(sm) and np.isfinite(sd) and sd > 1e-12
        dev_z = (close[i] - sm) / sd if has_dev else 0.0

        # Regime-aware causal exits
        if np.isfinite(h) and h < hurst_mr_th:
            if has_dev and dev_z >= 0.0:
                ex_l[i] = True
            if has_dev and dev_z <= 0.0:
                ex_s[i] = True
        else:
            if np.isfinite(es):
                if close[i] < es:
                    ex_l[i] = True
                if close[i] > es:
                    ex_s[i] = True

        # Strictly flat inside transition zone [hurst_mr_th, hurst_trend_th] or NaN
        if not np.isfinite(h):
            prev_dev_z = dev_z
            prev_has_dev = has_dev
            continue

        if h > hurst_trend_th:
            # Persistent trend regime: causal breakout or pullback-resumption aligned with EMA stack
            if np.isfinite(ef) and np.isfinite(es) and np.isfinite(hh_prior[i]) and np.isfinite(ll_prior[i]):
                prev_ef = ema_fast[i - 1]
                prev_hh = hh_prior[i - 1]
                prev_ll = ll_prior[i - 1]
                long_bo = (close[i] > hh_prior[i]) and (not np.isfinite(prev_hh) or close[i - 1] <= prev_hh)
                long_pb = (ef > es) and np.isfinite(prev_ef) and (close[i] > ef) and (close[i - 1] <= prev_ef)
                short_bo = (close[i] < ll_prior[i]) and (not np.isfinite(prev_ll) or close[i - 1] >= prev_ll)
                short_pb = (ef < es) and np.isfinite(prev_ef) and (close[i] < ef) and (close[i - 1] >= prev_ef)

                if ef > es and (long_bo or long_pb):
                    sig[i] = 1
                elif ef < es and (short_bo or short_pb):
                    sig[i] = -1

        elif h < hurst_mr_th:
            # Anti-persistent mean-reversion regime: causal extreme z-score fade
            if has_dev and prev_has_dev:
                # Edge-triggered crossing into oversold / overbought extreme
                if dev_z < -mr_z_th and prev_dev_z >= -mr_z_th:
                    sig[i] = 1
                elif dev_z > mr_z_th and prev_dev_z <= mr_z_th:
                    sig[i] = -1
        else:
            # Transition zone [hurst_mr_th, hurst_trend_th]: strictly FLAT
            sig[i] = 0

        prev_dev_z = dev_z
        prev_has_dev = has_dev

    return sig, ex_l, ex_s


@njit
def _liquidity_sweep_kernel(
    open_a: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    prior_hh: np.ndarray,
    prior_ll: np.ndarray,
    atr: np.ndarray,
    wick_ratio: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.4 else 0.4
    sweep_min_atr = 0.05 * th
    wick_min_atr = 0.25 * th
    eff_wick_ratio = min(0.65, max(0.25, wick_ratio))

    for i in range(1, n):
        hh = prior_hh[i]
        ll = prior_ll[i]
        prev_atr = atr[i - 1]
        if not (np.isfinite(hh) and np.isfinite(ll) and np.isfinite(prev_atr) and prev_atr > 1e-12):
            continue

        mid = 0.5 * (hh + ll)
        if close[i] >= mid:
            ex_l[i] = True
        if close[i] <= mid:
            ex_s[i] = True

        bar_rng = high[i] - low[i]
        if bar_rng <= 1e-12:
            continue

        body_low = open_a[i] if open_a[i] < close[i] else close[i]
        body_high = open_a[i] if open_a[i] > close[i] else close[i]
        lower_wick = body_low - low[i]
        upper_wick = high[i] - body_high
        clv = (2.0 * close[i] - high[i] - low[i]) / bar_rng

        # Bullish stop-hunt sweep below prior N-bar low, closing strictly back inside
        sweep_dn = ll - low[i]
        if (
            sweep_dn >= sweep_min_atr * prev_atr
            and sweep_dn <= 3.5 * prev_atr
            and close[i] > ll
            and open_a[i] >= ll - 0.30 * prev_atr
            and lower_wick >= eff_wick_ratio * bar_rng
            and lower_wick >= wick_min_atr * prev_atr
            and clv > 0.0
        ):
            sig[i] = 1
        else:
            # Bearish stop-hunt sweep above prior N-bar high, closing strictly back inside
            sweep_up = high[i] - hh
            if (
                sweep_up >= sweep_min_atr * prev_atr
                and sweep_up <= 3.5 * prev_atr
                and close[i] < hh
                and open_a[i] <= hh + 0.30 * prev_atr
                and upper_wick >= eff_wick_ratio * bar_rng
                and upper_wick >= wick_min_atr * prev_atr
                and clv < 0.0
            ):
                sig[i] = -1

    return sig, ex_l, ex_s


@njit
def _asymmetric_skew_trend_kernel(
    close: np.ndarray,
    ema_fast: np.ndarray,
    ema_slow: np.ndarray,
    atr: np.ndarray,
    skew_smooth: np.ndarray,
    kurt: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.4 else 0.4
    sk_th = max(0.12, 0.25 * th)
    tr_th = max(0.20, 0.45 * th)

    prev_long_state = False
    prev_short_state = False

    for i in range(n):
        ef = ema_fast[i]
        es = ema_slow[i]
        a = atr[i]
        sk = skew_smooth[i]
        ku = kurt[i]
        if not (
            np.isfinite(ef)
            and np.isfinite(es)
            and np.isfinite(a)
            and a > 1e-12
            and np.isfinite(sk)
            and np.isfinite(ku)
        ):
            prev_long_state = False
            prev_short_state = False
            continue

        trend_atr = (ef - es) / a

        # Exits: trend flips OR skewness turns hostile against the position
        if trend_atr < 0.0 or sk < -0.25:
            ex_l[i] = True
        if trend_atr > 0.0 or sk > 0.25:
            ex_s[i] = True

        # Exclude single-tick freak kurtosis spikes (> 18 excess kurtosis)
        tail_sane = ku < 18.0
        long_state = tail_sane and (trend_atr > tr_th) and (close[i] > ef) and (sk > sk_th)
        short_state = tail_sane and (trend_atr < -tr_th) and (close[i] < ef) and (sk < -sk_th)

        if long_state and not prev_long_state:
            sig[i] = 1
        elif short_state and not prev_short_state:
            sig[i] = -1

        prev_long_state = long_state
        prev_short_state = short_state

    return sig, ex_l, ex_s


@njit
def _vol_carry_momentum_kernel(
    close: np.ndarray,
    sigma_short: np.ndarray,
    sigma_long: np.ndarray,
    h_fast: int,
    h_med: int,
    h_slow: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.4 else 0.4
    casc_th = min(0.75, max(0.18, 0.30 * th))

    inv_sf = 1.0 / math.sqrt(float(h_fast))
    inv_sm = 1.0 / math.sqrt(float(h_med))
    inv_sl = 1.0 / math.sqrt(float(h_slow))

    lp = np.empty(n, dtype=np.float64)
    for i in range(n):
        lp[i] = math.log(close[i] if close[i] > 1e-12 else 1e-12)

    prev_long_ok = False
    prev_short_ok = False

    start = h_slow
    for i in range(start, n):
        ss = sigma_short[i]
        sl = sigma_long[i]
        if not (np.isfinite(ss) and np.isfinite(sl) and ss > 1e-9 and sl > 1e-9):
            prev_long_ok = False
            prev_short_ok = False
            continue

        # Volatility-normalized drift t-statistics across 3 horizons
        m1 = (lp[i] - lp[i - h_fast]) * inv_sf / ss
        m2 = (lp[i] - lp[i - h_med]) * inv_sm / ss
        m3 = (lp[i] - lp[i - h_slow]) * inv_sl / ss

        # Volatility-management damper (scales down during panic vol spikes)
        vol_ratio = ss / sl
        damp = vol_ratio if vol_ratio > 1.0 else 1.0
        cascade = (0.25 * math.tanh(0.5 * m1) + 0.35 * math.tanh(0.5 * m2) + 0.40 * math.tanh(0.5 * m3)) / damp

        if cascade < 0.0 or m2 < -0.25:
            ex_l[i] = True
        if cascade > 0.0 or m2 > 0.25:
            ex_s[i] = True

        # Require multi-horizon carry-momentum alignment + healthy vol regime
        vol_ok = vol_ratio < 2.25
        long_ok = vol_ok and (cascade > casc_th) and (m3 > 0.25) and (m2 > 0.25) and (m1 > 0.20)
        short_ok = vol_ok and (cascade < -casc_th) and (m3 < -0.25) and (m2 < -0.25) and (m1 < -0.20)

        if long_ok and not prev_long_ok:
            sig[i] = 1
        elif short_ok and not prev_short_ok:
            sig[i] = -1

        prev_long_ok = long_ok
        prev_short_ok = short_ok

    return sig, ex_l, ex_s


# ---------------------------------------------------------------------------
# Public Alpha Signal Functions (All return (sig_int8, exit_long_bool, exit_short_bool))
# ---------------------------------------------------------------------------

def volatility_squeeze_breakout(
    bars: BarData,
    threshold: float = 1.0,
    bb_len: int = 20,
    bb_mult: float = 2.0,
    kc_len: int = 20,
    kc_mult: float = 1.5,
    min_squeeze_bars: int = 3,
    release_window: int = 6,
    mom_lb: int = 5,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(1) Causal BB/Keltner compression followed by volatility expansion impulse."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)

    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)

    bb_mid, _, _, bb_sd = bollinger_bands(c, w=bb_len, k_std=bb_mult)
    kc_mid = ema(c, kc_len)
    atr = wilder_atr(h, l, c, kc_len)

    # Causal relative BB/KC ratio z-score (scale-invariant across asset classes)
    denom = np.where(np.isfinite(atr) & (atr > 1e-12), kc_mult * atr, np.nan)
    sq_ratio = (bb_mult * bb_sd) / denom
    sq_ratio_z = rolling_zscore(sq_ratio, 64)

    sig, ex_l, ex_s = _squeeze_breakout_kernel(
        h, l, c, bb_mid, bb_sd, kc_mid, atr, sq_ratio_z,
        float(bb_mult), float(kc_mult), int(min_squeeze_bars),
        int(release_window), int(mom_lb), float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def post_shock_fade(
    bars: BarData,
    threshold: float = 1.0,
    atr_len: int = 14,
    vol_len: int = 48,
    eq_len: int = 20,
    shock_atr_mult: float = 2.4,
    shock_z_mult: float = 2.6,
    settle_min_bars: int = 1,
    settle_max_bars: int = 6,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(2) Causal post-event fade strictly AFTER an extreme jump/range shock settles."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)

    o = np.ascontiguousarray(bars.open, dtype=np.float64)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)

    atr = wilder_atr(h, l, c, atr_len)
    lr = _safe_log_returns_numba(c)
    lr_std = rolling_std(lr, vol_len)
    jr = bipower_jump_ratio(c, w=32)
    eq_ema = ema(c, eq_len)

    sig, ex_l, ex_s = _post_shock_fade_kernel(
        o, h, l, c, atr, lr, lr_std, jr, eq_ema,
        float(shock_atr_mult), float(shock_z_mult),
        max(1, int(settle_min_bars)), max(2, int(settle_max_bars)),
        float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def multi_horizon_hurst_switch(
    bars: BarData,
    threshold: float = 1.0,
    w_short: int = 48,
    w_long: int = 96,
    hurst_trend_th: float = 0.54,
    hurst_mr_th: float = 0.44,
    ema_fast_len: int = 12,
    ema_slow_len: int = 36,
    breakout_len: int = 10,
    mr_len: int = 20,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(3) Causal regime-switching alpha: trend when Hurst > 0.54, MR when Hurst < 0.44, flat in transition."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)

    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)

    hurst = multi_horizon_hurst(c, w_short=w_short, w_long=w_long)
    ef = ema(c, ema_fast_len)
    es = ema(c, ema_slow_len)
    hh_prior, ll_prior = donchian(h, l, breakout_len)
    sma_mr = sma(c, mr_len)
    sd_mr = rolling_std(c, mr_len)

    sig, ex_l, ex_s = _multi_horizon_hurst_switch_kernel(
        c, hurst, ef, es, hh_prior, ll_prior, sma_mr, sd_mr,
        float(hurst_trend_th), float(hurst_mr_th), float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def liquidity_sweep_reversal(
    bars: BarData,
    threshold: float = 1.0,
    lookback: int = 20,
    atr_len: int = 14,
    wick_ratio: float = 0.35,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(4) Causal stop-hunt wick sweep beyond prior N-bar high/low with close back inside."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)

    o = np.ascontiguousarray(bars.open, dtype=np.float64)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)

    prior_hh, prior_ll = donchian(h, l, lookback)
    atr = wilder_atr(h, l, c, atr_len)

    sig, ex_l, ex_s = _liquidity_sweep_kernel(
        o, h, l, c, prior_hh, prior_ll, atr,
        float(wick_ratio), float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def asymmetric_skew_trend(
    bars: BarData,
    threshold: float = 1.0,
    skew_len: int = 48,
    skew_smooth_len: int = 5,
    ema_fast_len: int = 16,
    ema_slow_len: int = 48,
    atr_len: int = 14,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(5) Causal rolling return skewness + directional trend alignment."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)

    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)

    skew, kurt, _, _ = distribution_features(c, w=skew_len)
    skew_smooth = _causal_ema_skip_nan(skew, skew_smooth_len)
    ef = ema(c, ema_fast_len)
    es = ema(c, ema_slow_len)
    atr = wilder_atr(h, l, c, atr_len)

    sig, ex_l, ex_s = _asymmetric_skew_trend_kernel(
        c, ef, es, atr, skew_smooth, kurt, float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def vol_adjusted_carry_momentum(
    bars: BarData,
    threshold: float = 1.0,
    h_fast: int = 8,
    h_med: int = 24,
    h_slow: int = 64,
    vol_short_len: int = 24,
    vol_long_len: int = 96,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(6) Causal volatility-normalized multi-horizon momentum cascade."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)

    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    lr = _safe_log_returns_numba(c)
    sigma_short = rolling_std(lr, vol_short_len)
    sigma_long = rolling_std(lr, vol_long_len)

    sig, ex_l, ex_s = _vol_carry_momentum_kernel(
        c, sigma_short, sigma_long,
        int(h_fast), int(h_med), int(h_slow), float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


# ---------------------------------------------------------------------------
# Registry & Unified Dispatcher
# ---------------------------------------------------------------------------

PHASE3_ALPHA_REGISTRY: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
    "volatility_squeeze_breakout": volatility_squeeze_breakout,
    "post_shock_fade": post_shock_fade,
    "multi_horizon_hurst_switch": multi_horizon_hurst_switch,
    "liquidity_sweep_reversal": liquidity_sweep_reversal,
    "asymmetric_skew_trend": asymmetric_skew_trend,
    "vol_adjusted_carry_momentum": vol_adjusted_carry_momentum,
}

PHASE3_ALPHA_NAMES: tuple[str, ...] = tuple(PHASE3_ALPHA_REGISTRY.keys())


def compute_phase3_alpha(
    bars: BarData,
    family: str,
    threshold: float = 1.0,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute any registered Phase 3 causal alpha returning `(sig_int8, exit_long_bool, exit_short_bool)`."""
    if family not in PHASE3_ALPHA_REGISTRY:
        raise ValueError(f"Unknown Phase 3 alpha family: {family!r}. Available: {PHASE3_ALPHA_NAMES}")
    return PHASE3_ALPHA_REGISTRY[family](bars, threshold=threshold, **kwargs)
