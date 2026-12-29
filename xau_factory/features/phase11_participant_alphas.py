"""Phase 11 Strictly Causal Market Participant Behavior Features & Alpha Library.

Models structural participant behavior, liquidity pockets, forced position closures,
algorithmic herding, dealer option-strike pinning, institutional session fixes, and
crowded carry/funding squeezes — all scale-invariant and strictly causal.

Features returned by `compute_participant_behavior_features(bars)`:
  1. `vpin_toxicity_z`        : BVC causal order-flow toxicity z-score (32-bar VPIN, 64-bar z)
  2. `kyle_lambda_z`          : Causal Kyle's Lambda / Amihud illiquidity z-score (64-bar window)
  3. `forced_liq_pressure`    : Signed stop-cluster breach & margin-cascade pressure (prior 20-bar H/L)
  4. `algo_crowding_sync`     : 5-algo textbook consensus index in [-1.0, +1.0]
  5. `gamma_pin_magnet`       : Scale-invariant adaptive round-strike magnet & ATR compression score
  6. `carry_funding_crowding` : 60-bar directional drift-to-semi-vol crowding + skewness buildup proxy

Alpha families registered in `PHASE11_ALPHA_REGISTRY`:
  1. `forced_liquidation_cascade_reversal`
  2. `dealer_gamma_pin_exhaustion`
  3. `crowded_algo_herding_contrarian`
  4. `flow_toxicity_vpin_absorption`
  5. `session_fix_rebalance_flow`
  6. `funding_carry_squeeze_asymmetry`

STRICT CAUSALITY & BIT-FOR-BIT PREFIX-INVARIANCE GUARANTEE:
  - Every function obeys exact prefix invariance: `f(bars[:t]) == f(bars)[:t]`
    for ALL prefix lengths `0 <= t <= len(bars)`.
  - Fixed constant `warmup = DEFAULT_WARMUP = 120` (never depends on `n`).
  - Sequential Numba `@njit` kernels without `fastmath=True`.
  - Zero `np.roll`, zero future indexing, zero full-series normalization, and zero
    self-inclusive breakout channels.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from numba import njit

from xau_factory.data.timeframes import BarData
from xau_factory.features.phase3_alphas import (
    DEFAULT_WARMUP,
    _empty_signal_tuple,
    _finalize_outputs,
)


# ---------------------------------------------------------------------------
# Strictly Causal Sanitization & Rolling Primitive Kernels (No fastmath)
# ---------------------------------------------------------------------------

@njit
def _sanitize_ohlcv_numba(
    open_a: np.ndarray,
    high_a: np.ndarray,
    low_a: np.ndarray,
    close_a: np.ndarray,
    vol_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal sanitization replacing NaN/Inf/non-positive prices via carry-forward."""
    n = len(close_a)
    o = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    v = np.empty(n, dtype=np.float64)

    last_c = 1.0
    for i in range(n):
        c_raw = close_a[i]
        if np.isfinite(c_raw) and c_raw > 1e-12:
            c_i = c_raw
            last_c = c_raw
        else:
            c_i = last_c

        o_raw = open_a[i]
        o_i = o_raw if (np.isfinite(o_raw) and o_raw > 1e-12) else c_i

        h_raw = high_a[i]
        h_i = h_raw if (np.isfinite(h_raw) and h_raw > 1e-12) else (o_i if o_i > c_i else c_i)

        l_raw = low_a[i]
        l_i = l_raw if (np.isfinite(l_raw) and l_raw > 1e-12) else (o_i if o_i < c_i else c_i)

        if h_i < o_i:
            h_i = o_i
        if h_i < c_i:
            h_i = c_i
        if l_i > o_i:
            l_i = o_i
        if l_i > c_i:
            l_i = c_i
        if h_i < l_i:
            mid = 0.5 * (h_i + l_i)
            h_i = mid
            l_i = mid

        v_raw = vol_a[i]
        v_i = v_raw if (np.isfinite(v_raw) and v_raw > 0.0) else 0.0

        o[i] = o_i
        h[i] = h_i
        l[i] = l_i
        c[i] = c_i
        v[i] = v_i

    return o, h, l, c, v


@njit
def _safe_log_returns(close: np.ndarray) -> np.ndarray:
    n = len(close)
    out = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        c0 = close[i - 1] if close[i - 1] > 1e-12 else 1e-12
        c1 = close[i] if close[i] > 1e-12 else 1e-12
        out[i] = math.log(c1 / c0)
    return out


@njit
def _causal_ema(x: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal EMA seeded with SMA(w); NaN prior to index w-1."""
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n < w:
        return out
    k = 2.0 / (float(w) + 1.0)
    s = 0.0
    for i in range(w):
        s += x[i]
    val = s / float(w)
    out[w - 1] = val
    for i in range(w, n):
        val = x[i] * k + val * (1.0 - k)
        out[i] = val
    return out


@njit
def _causal_macd_hist(
    close: np.ndarray,
    fast: int = 12,
    slow: int = 26,
    sig_len: int = 9,
) -> np.ndarray:
    """Strictly causal MACD histogram with zero NaN-propagation risk on sanitized input."""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < slow + sig_len - 1 or fast <= 0 or slow <= 0 or sig_len <= 0:
        return out
    ef = _causal_ema(close, fast)
    es = _causal_ema(close, slow)
    start = slow - 1
    k_s = 2.0 / (float(sig_len) + 1.0)
    s = 0.0
    for i in range(start, start + sig_len):
        s += ef[i] - es[i]
    sig_val = s / float(sig_len)
    first_out = start + sig_len - 1
    out[first_out] = (ef[first_out] - es[first_out]) - sig_val
    for i in range(first_out + 1, n):
        line = ef[i] - es[i]
        sig_val = line * k_s + sig_val * (1.0 - k_s)
        out[i] = line - sig_val
    return out


@njit
def _causal_rsi_safe(close: np.ndarray, w: int = 14) -> np.ndarray:
    """Strictly causal Wilder RSI returning 50.0 on flat/constant price."""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n <= w:
        return out
    g_sum = 0.0
    l_sum = 0.0
    for i in range(1, w + 1):
        d = close[i] - close[i - 1]
        if d > 0.0:
            g_sum += d
        else:
            l_sum -= d
    ag = g_sum / float(w)
    al = l_sum / float(w)
    if ag <= 1e-18 and al <= 1e-18:
        out[w] = 50.0
    elif al <= 1e-18:
        out[w] = 100.0
    else:
        out[w] = 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(w + 1, n):
        d = close[i] - close[i - 1]
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        ag = (ag * float(w - 1) + g) / float(w)
        al = (al * float(w - 1) + l) / float(w)
        if ag <= 1e-18 and al <= 1e-18:
            out[i] = 50.0
        elif al <= 1e-18:
            out[i] = 100.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + ag / al)
    return out


@njit
def _causal_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    w: int = 14,
) -> np.ndarray:
    """Strictly causal Wilder ATR; 0.0 prior to index w-1."""
    n = len(close)
    out = np.zeros(n, dtype=np.float64)
    if w <= 0 or n < w:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl if hl > hc else hc
        tr[i] = m if m > lc else lc
    s = 0.0
    for i in range(w):
        s += tr[i]
    val = s / float(w)
    out[w - 1] = val
    for i in range(w, n):
        val = (val * float(w - 1) + tr[i]) / float(w)
        out[i] = val
    return out


@njit
def _causal_rolling_mean_after(x: np.ndarray, start_idx: int, w: int) -> np.ndarray:
    """Two-pass strictly causal rolling mean computed starting once x[start_idx:] is valid."""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    first = start_idx + w - 1
    if w <= 0 or first >= n:
        return out
    inv_w = 1.0 / float(w)
    for i in range(first, n):
        s = 0.0
        for j in range(i - w + 1, i + 1):
            s += x[j]
        out[i] = s * inv_w
    return out


@njit
def _causal_rolling_zscore_after(
    x: np.ndarray,
    start_idx: int,
    w: int,
    clip_val: float = 6.0,
    std_floor: float = 1e-18,
) -> np.ndarray:
    """Two-pass strictly causal rolling z-score; 0.0 if window incomplete or degenerate."""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    first = start_idx + w - 1
    if w < 2 or first >= n:
        return out
    inv_w = 1.0 / float(w)
    for i in range(first, n):
        s = 0.0
        for j in range(i - w + 1, i + 1):
            s += x[j]
        mu = s * inv_w
        sq = 0.0
        for j in range(i - w + 1, i + 1):
            d = x[j] - mu
            sq += d * d
        sd = math.sqrt(sq * inv_w)
        if sd > std_floor:
            z = (x[i] - mu) / sd
            if z > clip_val:
                z = clip_val
            elif z < -clip_val:
                z = -clip_val
            out[i] = z
        else:
            out[i] = 0.0
    return out


@njit
def _prior_donchian(
    high: np.ndarray,
    low: np.ndarray,
    w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Donchian HH/LL over PRIOR w bars [i-w .. i-1] (NOT self-inclusive)."""
    n = len(high)
    hh = np.full(n, np.nan, dtype=np.float64)
    ll = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n <= w:
        return hh, ll
    for i in range(w, n):
        mx = high[i - w]
        mn = low[i - w]
        for j in range(i - w + 1, i):
            if high[j] > mx:
                mx = high[j]
            if low[j] < mn:
                mn = low[j]
        hh[i] = mx
        ll[i] = mn
    return hh, ll


@njit
def _causal_strike_step(prev_close: float) -> float:
    """Adaptive power-of-10 strike step derived strictly from prior close."""
    base = prev_close if prev_close > 1e-6 else 1e-6
    return 10.0 ** math.floor(math.log10(base) - 1.0)


# ---------------------------------------------------------------------------
# Six Market Participant Behavior Feature Kernels (Strictly Causal)
# ---------------------------------------------------------------------------

@njit
def _compute_vpin_toxicity_z_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    vol: np.ndarray,
    log_ret: np.ndarray,
    vpin_w: int = 32,
    z_w: int = 64,
) -> np.ndarray:
    """Bulk-Volume Classification (BVC) causal order-flow toxicity z-score."""
    n = len(close)
    out = np.zeros(n, dtype=np.float64)
    if n < vpin_w + 1:
        return out

    v_imb = np.zeros(n, dtype=np.float64)
    v_tot = np.zeros(n, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    for i in range(n):
        if i >= 1:
            # Causal trailing return sigma over up to 32 bars ending at i.
            win_start = i - vpin_w + 1 if i >= vpin_w else 1
            cnt = i - win_start + 1
            if cnt >= 2:
                s = 0.0
                for j in range(win_start, i + 1):
                    s += log_ret[j]
                mu = s / float(cnt)
                sq = 0.0
                for j in range(win_start, i + 1):
                    d = log_ret[j] - mu
                    sq += d * d
                sigma = math.sqrt(sq / float(cnt))
            else:
                sigma = 0.0

            if sigma > 1e-12:
                z_ret = log_ret[i] / sigma
                if z_ret > 8.0:
                    z_ret = 8.0
                elif z_ret < -8.0:
                    z_ret = -8.0
                p_ret = 0.5 * (1.0 + math.erf(z_ret * inv_sqrt2))
            else:
                p_ret = 0.5
        else:
            p_ret = 0.5

        rng = high[i] - low[i]
        if rng > 1e-12:
            p_clv = (close[i] - low[i]) / rng
            if p_clv < 0.0:
                p_clv = 0.0
            elif p_clv > 1.0:
                p_clv = 1.0
        else:
            p_clv = 0.5

        p_buy = 0.65 * p_ret + 0.35 * p_clv
        vi = vol[i]
        v_tot[i] = vi
        v_imb[i] = vi * (2.0 * p_buy - 1.0)

    vpin_raw = np.zeros(n, dtype=np.float64)
    for i in range(vpin_w - 1, n):
        s_imb = 0.0
        s_tot = 0.0
        for j in range(i - vpin_w + 1, i + 1):
            s_imb += v_imb[j]
            s_tot += v_tot[j]
        denom = s_tot if s_tot > 1e-9 else 1e-9
        vpin_raw[i] = abs(s_imb) / denom

    out = _causal_rolling_zscore_after(vpin_raw, vpin_w - 1, z_w, clip_val=6.0, std_floor=1e-12)
    return out


@njit
def _compute_kyle_lambda_z_numba(
    log_ret: np.ndarray,
    vol: np.ndarray,
    z_w: int = 64,
) -> np.ndarray:
    """Rolling causal Kyle's Lambda / Amihud price-impact z-score."""
    n = len(log_ret)
    if n < z_w + 1:
        return np.zeros(n, dtype=np.float64)
    raw = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        denom = vol[i] if vol[i] > 1.0 else 1.0
        raw[i] = abs(log_ret[i]) / denom
    return _causal_rolling_zscore_after(raw, 1, z_w, clip_val=6.0, std_floor=1e-18)


@njit
def _compute_forced_liq_pressure_numba(
    open_a: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr14: np.ndarray,
    hh20: np.ndarray,
    ll20: np.ndarray,
    kyle_lambda_z: np.ndarray,
) -> np.ndarray:
    """Signed leveraged stop-cluster breach & margin-cascade pressure."""
    n = len(close)
    out = np.zeros(n, dtype=np.float64)
    for i in range(20, n):
        atr = atr14[i]
        hh = hh20[i]
        ll = ll20[i]
        if atr <= 1e-12 or not (np.isfinite(hh) and np.isfinite(ll)):
            continue
        exc_up = (high[i] - hh) / atr if high[i] > hh else 0.0
        exc_dn = (ll - low[i]) / atr if low[i] < ll else 0.0
        if exc_up == 0.0 and exc_dn == 0.0:
            continue

        rng = high[i] - low[i]
        if rng > 1e-12:
            body_hi = open_a[i] if open_a[i] > close[i] else close[i]
            body_lo = open_a[i] if open_a[i] < close[i] else close[i]
            upper_wick = (high[i] - body_hi) / rng
            lower_wick = (body_lo - low[i]) / rng
        else:
            upper_wick = 0.0
            lower_wick = 0.0

        liq_mult = (kyle_lambda_z[i] if kyle_lambda_z[i] > 0.0 else 0.0) + 0.5
        val = (exc_up * (0.5 + upper_wick) - exc_dn * (0.5 + lower_wick)) * liq_mult
        if val > 10.0:
            val = 10.0
        elif val < -10.0:
            val = -10.0
        out[i] = val
    return out


@njit
def _compute_algo_crowding_sync_numba(
    close: np.ndarray,
    ema12: np.ndarray,
    ema50: np.ndarray,
    rsi14: np.ndarray,
    macd_hist: np.ndarray,
    hh20: np.ndarray,
    ll20: np.ndarray,
) -> np.ndarray:
    """5-algorithm textbook crowding synchronization index in [-1.0, +1.0]."""
    n = len(close)
    out = np.zeros(n, dtype=np.float64)
    if n <= 49:
        return out
    bb_w = 20
    inv_w = 1.0 / float(bb_w)
    for i in range(49, n):
        c = close[i]
        e12 = ema12[i]
        e50 = ema50[i]
        r = rsi14[i]
        mh = macd_hist[i]
        hh = hh20[i]
        ll = ll20[i]
        if not (
            np.isfinite(e12)
            and np.isfinite(e50)
            and np.isfinite(r)
            and np.isfinite(mh)
            and np.isfinite(hh)
            and np.isfinite(ll)
        ):
            continue

        eps = c * 1e-12 if c > 1e-12 else 1e-12

        # 1) EMA12 vs EMA50
        ema_diff = e12 - e50
        if ema_diff > eps:
            v1 = 1.0
        elif ema_diff < -eps:
            v1 = -1.0
        else:
            v1 = 0.0

        # 2) RSI14 > 60 / < 40
        if r > 60.0:
            v2 = 1.0
        elif r < 40.0:
            v2 = -1.0
        else:
            v2 = 0.0

        # 3) MACD histogram(12, 26, 9)
        if mh > eps:
            v3 = 1.0
        elif mh < -eps:
            v3 = -1.0
        else:
            v3 = 0.0

        # 4) Donchian20 breakout vs strictly prior 20 bars
        if c > hh:
            v4 = 1.0
        elif c < ll:
            v4 = -1.0
        else:
            v4 = 0.0

        # 5) Bollinger Band (20, 2.0) breach
        s = 0.0
        for j in range(i - bb_w + 1, i + 1):
            s += close[j]
        mu = s * inv_w
        sq = 0.0
        for j in range(i - bb_w + 1, i + 1):
            d = close[j] - mu
            sq += d * d
        sd = math.sqrt(sq * inv_w)
        if sd > eps:
            if c > mu + 2.0 * sd:
                v5 = 1.0
            elif c < mu - 2.0 * sd:
                v5 = -1.0
            else:
                v5 = 0.0
        else:
            v5 = 0.0

        out[i] = 0.2 * (v1 + v2 + v3 + v4 + v5)
    return out


@njit
def _compute_gamma_pin_magnet_numba(
    close: np.ndarray,
    atr14: np.ndarray,
    atr_mean60: np.ndarray,
) -> np.ndarray:
    """Scale-invariant round-strike magnet & ATR compression score in [0.0, 1.0]."""
    n = len(close)
    out = np.zeros(n, dtype=np.float64)
    start = 13 + 60 - 1  # atr14 valid from 13; 60-bar mean valid from 72
    if n <= start:
        return out
    for i in range(start, n):
        am = atr_mean60[i]
        if am <= 1e-12:
            out[i] = 0.0
            continue
        step = _causal_strike_step(close[i - 1])
        strike = round(close[i] / step) * step
        dist_frac = abs(close[i] - strike) / (0.5 * step)
        if dist_frac > 1.0:
            dist_frac = 1.0
        proximity = 1.0 - dist_frac

        atr_ratio = atr14[i] / am
        arg = 4.0 * (atr_ratio - 1.0)
        if arg > 40.0:
            comp = 0.0
        elif arg < -40.0:
            comp = 1.0
        else:
            comp = 1.0 / (1.0 + math.exp(arg))
        out[i] = proximity * comp
    return out


@njit
def _compute_carry_funding_crowding_numba(
    log_ret: np.ndarray,
    w: int = 60,
) -> np.ndarray:
    """Rolling 60-bar directional drift-to-semi-vol crowding + skewness buildup proxy."""
    n = len(log_ret)
    out = np.zeros(n, dtype=np.float64)
    if w < 3 or n <= w:
        return out
    inv_w = 1.0 / float(w)
    for i in range(w, n):
        s = 0.0
        dn_sq = 0.0
        up_sq = 0.0
        for j in range(i - w + 1, i + 1):
            rj = log_ret[j]
            s += rj
            if rj < 0.0:
                dn_sq += rj * rj
            elif rj > 0.0:
                up_sq += rj * rj
        mu = s * inv_w
        m2 = 0.0
        m3 = 0.0
        for j in range(i - w + 1, i + 1):
            d = log_ret[j] - mu
            d2 = d * d
            m2 += d2
            m3 += d2 * d
        var = m2 * inv_w
        sigma = math.sqrt(var) if var > 0.0 else 0.0
        if sigma <= 1e-12:
            out[i] = 0.0
            continue

        floor_sv = 0.25 * sigma
        if mu >= 0.0:
            sv = math.sqrt(dn_sq * inv_w)
        else:
            sv = math.sqrt(up_sq * inv_w)
        denom = sv if sv > floor_sv else floor_sv
        drift_score = (mu / denom) * 3.0

        skew = (m3 * inv_w) / (sigma * sigma * sigma)
        if skew > 3.0:
            skew = 3.0
        elif skew < -3.0:
            skew = -3.0

        val = drift_score + 0.15 * skew
        if val > 6.0:
            val = 6.0
        elif val < -6.0:
            val = -6.0
        out[i] = val
    return out


def _coerce_hour_utc(hour_utc: np.ndarray, n: int) -> np.ndarray:
    """Safely convert `bars.hour_utc` to contiguous int64 array in 0..23."""
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    arr = np.asarray(hour_utc)
    if np.issubdtype(arr.dtype, np.floating):
        clean = np.where(np.isfinite(arr), arr, 0.0).astype(np.int64)
    else:
        clean = arr.astype(np.int64, copy=False)
    clean = np.mod(clean, 24)
    return np.ascontiguousarray(clean, dtype=np.int64)


def _compute_all_intermediates(bars: BarData) -> dict[str, np.ndarray]:
    """Compute sanitized OHLCV, core indicators, and all 6 participant features causally."""
    n = len(bars)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return {
            "open": z, "high": z, "low": z, "close": z, "volume": z,
            "atr14": z, "atr_mean60": z, "ema20": z, "hh20": z, "ll20": z,
            "hh10": z, "ll10": z, "vol_z": z,
            "vpin_toxicity_z": z,
            "kyle_lambda_z": z,
            "forced_liq_pressure": z,
            "algo_crowding_sync": z,
            "gamma_pin_magnet": z,
            "carry_funding_crowding": z,
        }

    o_in = np.ascontiguousarray(bars.open, dtype=np.float64)
    h_in = np.ascontiguousarray(bars.high, dtype=np.float64)
    l_in = np.ascontiguousarray(bars.low, dtype=np.float64)
    c_in = np.ascontiguousarray(bars.close, dtype=np.float64)
    v_in = np.ascontiguousarray(bars.volume, dtype=np.float64)

    o, h, l, c, v = _sanitize_ohlcv_numba(o_in, h_in, l_in, c_in, v_in)
    lr = _safe_log_returns(c)
    atr14 = _causal_atr(h, l, c, 14)
    atr_mean60 = _causal_rolling_mean_after(atr14, 13, 60)
    ema12 = _causal_ema(c, 12)
    ema20 = _causal_ema(c, 20)
    ema50 = _causal_ema(c, 50)
    rsi14 = _causal_rsi_safe(c, 14)
    macd_hist = _causal_macd_hist(c, 12, 26, 9)
    hh20, ll20 = _prior_donchian(h, l, 20)
    hh10, ll10 = _prior_donchian(h, l, 10)
    vol_z = _causal_rolling_zscore_after(v, 0, 32, clip_val=6.0, std_floor=1e-12)

    vpin_toxicity_z = _compute_vpin_toxicity_z_numba(h, l, c, v, lr, 32, 64)
    kyle_lambda_z = _compute_kyle_lambda_z_numba(lr, v, 64)
    forced_liq_pressure = _compute_forced_liq_pressure_numba(
        o, h, l, c, atr14, hh20, ll20, kyle_lambda_z,
    )
    algo_crowding_sync = _compute_algo_crowding_sync_numba(
        c, ema12, ema50, rsi14, macd_hist, hh20, ll20,
    )
    gamma_pin_magnet = _compute_gamma_pin_magnet_numba(c, atr14, atr_mean60)
    carry_funding_crowding = _compute_carry_funding_crowding_numba(lr, 60)

    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "atr14": atr14,
        "atr_mean60": atr_mean60,
        "ema20": ema20,
        "hh20": hh20,
        "ll20": ll20,
        "hh10": hh10,
        "ll10": ll10,
        "vol_z": vol_z,
        "vpin_toxicity_z": np.ascontiguousarray(vpin_toxicity_z, dtype=np.float64),
        "kyle_lambda_z": np.ascontiguousarray(kyle_lambda_z, dtype=np.float64),
        "forced_liq_pressure": np.ascontiguousarray(forced_liq_pressure, dtype=np.float64),
        "algo_crowding_sync": np.ascontiguousarray(algo_crowding_sync, dtype=np.float64),
        "gamma_pin_magnet": np.ascontiguousarray(gamma_pin_magnet, dtype=np.float64),
        "carry_funding_crowding": np.ascontiguousarray(carry_funding_crowding, dtype=np.float64),
    }


def compute_participant_behavior_features(bars: BarData) -> dict[str, np.ndarray]:
    """Return all 6 strictly causal market-participant behavior features as float64 C-contiguous arrays."""
    feats = _compute_all_intermediates(bars)
    return {
        "vpin_toxicity_z": feats["vpin_toxicity_z"],
        "kyle_lambda_z": feats["kyle_lambda_z"],
        "forced_liq_pressure": feats["forced_liq_pressure"],
        "algo_crowding_sync": feats["algo_crowding_sync"],
        "gamma_pin_magnet": feats["gamma_pin_magnet"],
        "carry_funding_crowding": feats["carry_funding_crowding"],
    }


# ---------------------------------------------------------------------------
# Six Strictly Causal Participant Alpha Kernels (No fastmath)
# ---------------------------------------------------------------------------

@njit
def _forced_liq_cascade_reversal_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ema20: np.ndarray,
    hh20: np.ndarray,
    ll20: np.ndarray,
    kyle_lambda_z: np.ndarray,
    forced_liq_pressure: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(1) Fade exhausted stop-cascade sweeps beyond prior 20-bar H/L under illiquidity."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)
    th = threshold if threshold > 0.2 else 0.2
    prev_state = 0

    for i in range(20, n):
        c = close[i]
        em = ema20[i]
        hh = hh20[i]
        ll = ll20[i]
        if not (np.isfinite(em) and np.isfinite(hh) and np.isfinite(ll)):
            prev_state = 0
            continue

        if c >= em:
            ex_l[i] = True
        if c <= em:
            ex_s[i] = True

        rng = high[i] - low[i]
        if rng <= 1e-12:
            prev_state = 0
            continue

        clv = (c - low[i]) / rng
        flp = forced_liq_pressure[i]
        liq_ok = (kyle_lambda_z[i] >= 0.35 * th) or (abs(flp) >= 0.25 * th)
        if not liq_ok:
            prev_state = 0
            continue

        swept_dn = (low[i] < ll) and (c > ll)
        swept_up = (high[i] > hh) and (c < hh)
        state = 0
        if swept_dn and not swept_up:
            if clv >= 0.45 and flp < 0.0:
                state = 1
        elif swept_up and not swept_dn:
            if clv <= 0.55 and flp > 0.0:
                state = -1
        elif swept_dn and swept_up:
            if clv >= 0.55:
                state = 1
            elif clv <= 0.45:
                state = -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig, ex_l, ex_s


@njit
def _dealer_gamma_pin_exhaustion_kernel(
    close: np.ndarray,
    atr14: np.ndarray,
    atr_mean60: np.ndarray,
    gamma_pin_magnet: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(2) Mean-revert toward round strike under vol compression; flip to breakout on ATR expansion."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)
    th = threshold if threshold > 0.2 else 0.2
    pin_th = 0.28 * th
    if pin_th > 0.65:
        pin_th = 0.65
    exp_mult = th
    if exp_mult < 0.7:
        exp_mult = 0.7
    elif exp_mult > 1.3:
        exp_mult = 1.3

    prev_state = 0
    last_mode = 0  # 1 = pin mean-reversion, 2 = escape breakout

    for i in range(72, n):
        am = atr_mean60[i]
        atr = atr14[i]
        if am <= 1e-12 or atr <= 1e-12:
            prev_state = 0
            continue

        c = close[i]
        prev_c = close[i - 1]
        step = _causal_strike_step(prev_c)
        strike = round(prev_c / step) * step
        dist_frac = abs(c - strike) / step
        dev_atr = (c - strike) / atr
        atr_ratio = atr / am

        if last_mode == 2:
            if c < strike:
                ex_l[i] = True
            if c > strike:
                ex_s[i] = True
        else:
            if c >= strike:
                ex_l[i] = True
            if c <= strike:
                ex_s[i] = True

        pin_regime = (gamma_pin_magnet[i] >= pin_th) and (atr_ratio <= 1.05)
        escape_regime = (atr_ratio >= 1.15 * exp_mult) and (abs(c - strike) > abs(prev_c - strike))

        state = 0
        mode = 0
        if escape_regime and dev_atr >= 1.2 * th and c > prev_c:
            state = 1
            mode = 2
        elif escape_regime and dev_atr <= -1.2 * th and c < prev_c:
            state = -1
            mode = 2
        elif pin_regime and dist_frac <= 0.45:
            if dev_atr >= 0.35 * th:
                state = -1
                mode = 1
            elif dev_atr <= -0.35 * th:
                state = 1
                mode = 1

        if state != 0 and state != prev_state:
            sig[i] = state
            last_mode = mode
        prev_state = state

    return sig, ex_l, ex_s


@njit
def _crowded_algo_herding_contrarian_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr14: np.ndarray,
    kyle_lambda_z: np.ndarray,
    algo_crowding_sync: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(3) Fade extreme 5-algo herding into elevated range/illiquidity with adverse CLV rejection."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    sync_th = 0.65 + 0.15 * threshold
    if sync_th > 0.95:
        sync_th = 0.95
    elif sync_th < 0.40:
        sync_th = 0.40

    prev_state = 0
    for i in range(49, n):
        sync = algo_crowding_sync[i]
        if sync >= 0.0:
            ex_l[i] = True
        if sync <= 0.0:
            ex_s[i] = True

        atr = atr14[i]
        rng = high[i] - low[i]
        if atr <= 1e-12 or rng <= 1e-12:
            prev_state = 0
            continue

        elevated = (rng >= 0.9 * atr) or (kyle_lambda_z[i] >= 0.25)
        if not elevated:
            prev_state = 0
            continue

        clv = (close[i] - low[i]) / rng
        state = 0
        if sync >= sync_th and clv <= 0.55:
            state = -1
        elif sync <= -sync_th and clv >= 0.45:
            state = 1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig, ex_l, ex_s


@njit
def _flow_toxicity_vpin_absorption_kernel(
    open_a: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr14: np.ndarray,
    ema20: np.ndarray,
    vol_z: np.ndarray,
    vpin_toxicity_z: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(4) High-vol low-displacement absorption fade vs high-VPIN high-displacement breakout."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)
    th = threshold if threshold > 0.2 else 0.2
    prev_state = 0

    for i in range(32, n):
        c = close[i]
        em = ema20[i]
        atr = atr14[i]
        if not np.isfinite(em) or atr <= 1e-12:
            prev_state = 0
            continue

        if c < em:
            ex_l[i] = True
        if c > em:
            ex_s[i] = True

        rng = high[i] - low[i]
        if rng <= 1e-12:
            prev_state = 0
            continue

        clv = (c - low[i]) / rng
        body = c - open_a[i]
        disp = abs(body) / atr
        rng_atr = rng / atr

        state = 0
        # Institutional absorption: elevated volume, small body displacement, firm CLV close
        if vol_z[i] >= 0.65 * th and disp <= 0.45 and rng_atr >= 0.60:
            if clv >= 0.58:
                state = 1
            elif clv <= 0.42:
                state = -1
        # Informed toxic flow breakout: elevated VPIN z-score + decisive body displacement
        elif vpin_toxicity_z[i] >= 0.80 * th and disp >= 0.85 * th:
            if body > 0.0 and clv >= 0.60:
                state = 1
            elif body < 0.0 and clv <= 0.40:
                state = -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig, ex_l, ex_s


@njit
def _is_fix_window_hour(h: int) -> bool:
    """Tokyo (00-02), London AM (07-09), NY (13-16), and London WMR Fix (15-17) UTC."""
    return (0 <= h <= 2) or (7 <= h <= 9) or (13 <= h <= 17)


@njit
def _session_fix_rebalance_flow_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    hour_utc: np.ndarray,
    atr14: np.ndarray,
    ema20: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(5) Fade overextended institutional pre-fix / fix order pressure post-fix."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)
    th = threshold if threshold > 0.2 else 0.2
    if n < 2:
        return sig, ex_l, ex_s

    prev_in_fix = _is_fix_window_hour(hour_utc[0])
    fix_entry_px = close[0]
    last_fix_move = 0.0
    post_fix_age = 999
    prev_state = 0

    for i in range(1, n):
        c = close[i]
        em = ema20[i]
        atr = atr14[i]
        cur_in_fix = _is_fix_window_hour(hour_utc[i])

        if np.isfinite(em):
            if c >= em or cur_in_fix:
                ex_l[i] = True
            if c <= em or cur_in_fix:
                ex_s[i] = True

        if cur_in_fix and not prev_in_fix:
            fix_entry_px = close[i - 1]
            post_fix_age = 999
        elif prev_in_fix and not cur_in_fix:
            if atr > 1e-12:
                last_fix_move = (close[i - 1] - fix_entry_px) / atr
            else:
                last_fix_move = 0.0
            post_fix_age = 0
        elif not cur_in_fix:
            post_fix_age += 1

        state = 0
        if (not cur_in_fix) and post_fix_age <= 1 and atr > 1e-12:
            rng = high[i] - low[i]
            clv = (c - low[i]) / rng if rng > 1e-12 else 0.5
            move_th = 0.85 * th
            if last_fix_move >= move_th and clv <= 0.65:
                state = -1
            elif last_fix_move <= -move_th and clv >= 0.35:
                state = 1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state
        prev_in_fix = cur_in_fix

    return sig, ex_l, ex_s


@njit
def _funding_carry_squeeze_asymmetry_kernel(
    close: np.ndarray,
    atr14: np.ndarray,
    atr_mean60: np.ndarray,
    ema20: np.ndarray,
    hh10: np.ndarray,
    ll10: np.ndarray,
    carry_funding_crowding: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(6) Trigger vol-expanding 10-bar structural squeezes against extreme carry/funding crowding."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)
    th = threshold if threshold > 0.2 else 0.2
    crowd_th = 0.85 * th
    prev_state = 0

    for i in range(72, n):
        c = close[i]
        em = ema20[i]
        am = atr_mean60[i]
        atr = atr14[i]
        hh = hh10[i]
        ll = ll10[i]
        if not (np.isfinite(em) and np.isfinite(hh) and np.isfinite(ll)) or am <= 1e-12 or atr <= 1e-12:
            prev_state = 0
            continue

        if c < em:
            ex_l[i] = True
        if c > em:
            ex_s[i] = True

        if atr < 1.02 * am:
            prev_state = 0
            continue

        # Strictly causal peak crowding over prior 10 bars [i-9 .. i]
        peak_pos = carry_funding_crowding[i - 9]
        peak_neg = peak_pos
        for j in range(i - 8, i + 1):
            cj = carry_funding_crowding[j]
            if cj > peak_pos:
                peak_pos = cj
            if cj < peak_neg:
                peak_neg = cj

        long_sq = (peak_neg <= -crowd_th) and (c > hh)
        short_sq = (peak_pos >= crowd_th) and (c < ll)
        state = 0
        if long_sq and not short_sq:
            state = 1
        elif short_sq and not long_sq:
            state = -1
        elif long_sq and short_sq:
            state = 1 if abs(peak_neg) > abs(peak_pos) else -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig, ex_l, ex_s


# ---------------------------------------------------------------------------
# Public Alpha Family Wrappers
# ---------------------------------------------------------------------------

def forced_liquidation_cascade_reversal(
    bars: BarData,
    threshold: float = 1.0,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(1) Fade exhausted margin-liquidation stop cascades beyond prior 20-bar H/L."""
    if len(bars) == 0:
        return _empty_signal_tuple(0)
    f = _compute_all_intermediates(bars)
    sig, ex_l, ex_s = _forced_liq_cascade_reversal_kernel(
        f["high"], f["low"], f["close"], f["ema20"],
        f["hh20"], f["ll20"], f["kyle_lambda_z"], f["forced_liq_pressure"],
        float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def dealer_gamma_pin_exhaustion(
    bars: BarData,
    threshold: float = 1.0,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(2) Strike-magnet mean-reversion under vol compression and breakout flip on ATR expansion."""
    if len(bars) == 0:
        return _empty_signal_tuple(0)
    f = _compute_all_intermediates(bars)
    sig, ex_l, ex_s = _dealer_gamma_pin_exhaustion_kernel(
        f["close"], f["atr14"], f["atr_mean60"], f["gamma_pin_magnet"],
        float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def crowded_algo_herding_contrarian(
    bars: BarData,
    threshold: float = 1.0,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(3) Contrarian fade of extreme 5-algo consensus herding with adverse CLV rejection."""
    if len(bars) == 0:
        return _empty_signal_tuple(0)
    f = _compute_all_intermediates(bars)
    sig, ex_l, ex_s = _crowded_algo_herding_contrarian_kernel(
        f["high"], f["low"], f["close"], f["atr14"],
        f["kyle_lambda_z"], f["algo_crowding_sync"], float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def flow_toxicity_vpin_absorption(
    bars: BarData,
    threshold: float = 1.0,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(4) High-volume low-displacement absorption fade vs high-VPIN informed breakout."""
    if len(bars) == 0:
        return _empty_signal_tuple(0)
    f = _compute_all_intermediates(bars)
    sig, ex_l, ex_s = _flow_toxicity_vpin_absorption_kernel(
        f["open"], f["high"], f["low"], f["close"], f["atr14"],
        f["ema20"], f["vol_z"], f["vpin_toxicity_z"], float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def session_fix_rebalance_flow(
    bars: BarData,
    threshold: float = 1.0,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(5) Fade overextended institutional Tokyo/London/NY/WMR benchmark fix flow post-fix."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    f = _compute_all_intermediates(bars)
    hour_utc = _coerce_hour_utc(bars.hour_utc, n)
    sig, ex_l, ex_s = _session_fix_rebalance_flow_kernel(
        f["high"], f["low"], f["close"], hour_utc, f["atr14"], f["ema20"],
        float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def funding_carry_squeeze_asymmetry(
    bars: BarData,
    threshold: float = 1.0,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(6) Fast 10-bar vol-expanding squeeze entry against extreme carry/funding crowding."""
    if len(bars) == 0:
        return _empty_signal_tuple(0)
    f = _compute_all_intermediates(bars)
    sig, ex_l, ex_s = _funding_carry_squeeze_asymmetry_kernel(
        f["close"], f["atr14"], f["atr_mean60"], f["ema20"],
        f["hh10"], f["ll10"], f["carry_funding_crowding"], float(threshold),
    )
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


# ---------------------------------------------------------------------------
# Registry & Unified Dispatcher
# ---------------------------------------------------------------------------

PHASE11_ALPHA_REGISTRY: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
    "forced_liquidation_cascade_reversal": forced_liquidation_cascade_reversal,
    "dealer_gamma_pin_exhaustion": dealer_gamma_pin_exhaustion,
    "crowded_algo_herding_contrarian": crowded_algo_herding_contrarian,
    "flow_toxicity_vpin_absorption": flow_toxicity_vpin_absorption,
    "session_fix_rebalance_flow": session_fix_rebalance_flow,
    "funding_carry_squeeze_asymmetry": funding_carry_squeeze_asymmetry,
}

PHASE11_ALPHA_NAMES: tuple[str, ...] = tuple(PHASE11_ALPHA_REGISTRY.keys())


def compute_phase11_alpha(
    bars: BarData,
    family: str,
    threshold: float = 1.0,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute any registered Phase 11 causal alpha returning `(sig_int8, exit_long_bool, exit_short_bool)`."""
    if family not in PHASE11_ALPHA_REGISTRY:
        raise ValueError(f"Unknown Phase 11 alpha family: {family!r}. Available: {PHASE11_ALPHA_NAMES}")
    return PHASE11_ALPHA_REGISTRY[family](bars, threshold=threshold, **kwargs)
