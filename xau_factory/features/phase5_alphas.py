"""Phase 5 Strictly Causal Macro-Crisis & Short-Balanced Alpha Library.

Six new, multi-asset scale-invariant alpha signals built to cure Phase 4's two gaps:
  (a) Rate-hike / dollar-surge / high-VIX crisis regimes (e.g., 2008, 2013, 2015, 2018, 2022–2023)
  (b) Discovery long-bias skew (3:1 to 10:1 long-vs-short R)

Alphas:
  1. `macro_rate_trend_breakout`     : Symmetric N-bar breakout boosted/gated by causal DXY/DFII10/DGS10 impulses
  2. `vix_expansion_crisis_trend`    : Crisis CTA volatility-expansion breakout when causal VIX/ATR expands
  3. `short_bias_breakdown_momentum` : Asymmetric downside speed breakdown (12-bar) vs upside breakout (24-bar)
  4. `dual_timeframe_macro_pullback` : Structural trend (EMA50/200 + ADX>=18) + RSI pullback resumption
  5. `volatility_regime_mean_reversion`: Bounded BB/Keltner MR strictly gated OFF in high-VIX/DXY-shock/trend regimes
  6. `cross_horizon_tsmom_volscale`  : Volatility-scaled 20/60/120-bar time-series momentum with edge flips

STRICT CAUSALITY & BIT-FOR-BIT PREFIX-INVARIANCE GUARANTEE:
  - `f(bars[:t]) == f(bars)[:t]` bit-for-bit for ALL prefix lengths `0 <= t <= len(bars)`.
  - Fixed constant `warmup=120` (never depends on `n`).
  - Zero `np.roll`, zero future indexing, zero full-series normalization.
  - All macro inputs (`dxy`, `dfii10`, `dgs10`, `vix`) must already be strictly causally aligned
    (`available_ts_ns < bar_close_ts_ns`), and handle `None`/NaN gracefully.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from numba import njit

from xau_factory.data.timeframes import BarData
from xau_factory.features.math_features import rolling_std
from xau_factory.features.phase3_alphas import DEFAULT_WARMUP, _empty_signal_tuple, _finalize_outputs, multi_horizon_hurst
from xau_factory.features.tech_features import (
    adx_dmi,
    bollinger_bands,
    donchian,
    ema,
    sma,
    wilder_atr,
    wilder_rsi,
)


@njit
def _causal_ffill(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    has_val = False
    last = 0.0
    for i in range(n):
        v = arr[i]
        if np.isfinite(v):
            last = v
            has_val = True
            out[i] = v
        elif has_val:
            out[i] = last
    return out


@njit
def _causal_diff(arr: np.ndarray, lag: int, relative: bool) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if lag <= 0 or n <= lag:
        return out
    for i in range(lag, n):
        a = arr[i]
        b = arr[i - lag]
        if np.isfinite(a) and np.isfinite(b):
            if relative:
                if abs(b) > 1e-12:
                    out[i] = a / b - 1.0
            else:
                out[i] = a - b
    return out


@njit
def _causal_safe_log_ret(close: np.ndarray) -> np.ndarray:
    n = len(close)
    lr = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        c0 = close[i - 1] if close[i - 1] > 1e-12 else 1e-12
        c1 = close[i] if close[i] > 1e-12 else 1e-12
        lr[i] = math.log(c1 / c0)
    return lr


@njit
def _macro_rate_trend_kernel(
    close: np.ndarray,
    hh_fast: np.ndarray,
    ll_fast: np.ndarray,
    hh_std: np.ndarray,
    ll_std: np.ndarray,
    ema_mid: np.ndarray,
    dxy_chg: np.ndarray,
    dfii_chg: np.ndarray,
    dgs_chg: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    dxy_th = 0.008 * th
    yld_th = 0.10 * th
    prev_state = 0

    for i in range(1, n):
        c = close[i]
        em = ema_mid[i]
        if not np.isfinite(em):
            prev_state = 0
            continue

        if c < em:
            ex_l[i] = True
        if c > em:
            ex_s[i] = True

        dm = dxy_chg[i]
        yc = dfii_chg[i]
        gc = dgs_chg[i]
        has_macro = np.isfinite(dm) or np.isfinite(yc) or np.isfinite(gc)
        # Active macro impulse boosts breakout sensitivity symmetrically (16-bar vs 20-bar)
        macro_impulse = False
        if np.isfinite(dm) and abs(dm) >= dxy_th:
            macro_impulse = True
        if np.isfinite(yc) and abs(yc) >= yld_th:
            macro_impulse = True
        if np.isfinite(gc) and abs(gc) >= yld_th:
            macro_impulse = True

        hh = hh_fast[i] if (macro_impulse or not has_macro) else hh_std[i]
        ll = ll_fast[i] if (macro_impulse or not has_macro) else ll_std[i]
        if not (np.isfinite(hh) and np.isfinite(ll)):
            prev_state = 0
            continue

        state = 0
        if c > hh and c >= em:
            state = 1
        elif c < ll and c <= em:
            state = -1

        if state == 1 and prev_state != 1:
            sig[i] = 1
        elif state == -1 and prev_state != -1:
            sig[i] = -1
        prev_state = state

    return sig, ex_l, ex_s


@njit
def _vix_crisis_trend_kernel(
    open_a: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    hh: np.ndarray,
    ll: np.ndarray,
    atr: np.ndarray,
    atr_ma: np.ndarray,
    vix: np.ndarray,
    vix_ma: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    body_min = min(0.75, max(0.25, 0.45 * (0.85 + 0.15 * th)))
    atr_exp_mult = 1.0 + 0.22 * th
    vix_exp_mult = 1.0 + 0.04 * th

    for i in range(1, n):
        hi_p = hh[i]
        lo_p = ll[i]
        a = atr[i]
        am = atr_ma[i]
        if not (np.isfinite(hi_p) and np.isfinite(lo_p) and np.isfinite(a) and np.isfinite(am) and am > 1e-12):
            continue

        mid = 0.5 * (hi_p + lo_p)
        if close[i] < mid:
            ex_l[i] = True
        if close[i] > mid:
            ex_s[i] = True

        rng = high[i] - low[i]
        if rng <= 1e-12:
            continue
        body_ratio = abs(close[i] - open_a[i]) / rng
        if body_ratio < body_min:
            continue

        vx = vix[i]
        vm = vix_ma[i]
        if np.isfinite(vx) and np.isfinite(vm) and vm > 1e-6:
            vol_expanding = (vx > vm * vix_exp_mult) or (a > am * atr_exp_mult)
        else:
            vol_expanding = a > am * atr_exp_mult

        if not vol_expanding:
            continue

        prev_hi = hh[i - 1]
        prev_lo = ll[i - 1]
        if close[i] > hi_p and (not np.isfinite(prev_hi) or close[i - 1] <= prev_hi):
            sig[i] = 1
        elif close[i] < lo_p and (not np.isfinite(prev_lo) or close[i - 1] >= prev_lo):
            sig[i] = -1

    return sig, ex_l, ex_s


@njit
def _short_bias_breakdown_kernel(
    close: np.ndarray,
    hh_up: np.ndarray,
    ll_dn: np.ndarray,
    ema_fast: np.ndarray,
    ema_slow: np.ndarray,
    atr: np.ndarray,
    atr_ma: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    vol_mult = max(0.85, 0.98 + 0.08 * (th - 1.0))
    prev_up = False
    prev_dn = False

    for i in range(1, n):
        c = close[i]
        ef = ema_fast[i]
        es = ema_slow[i]
        hu = hh_up[i]
        ld = ll_dn[i]
        a = atr[i]
        am = atr_ma[i]
        if not (np.isfinite(ef) and np.isfinite(es) and np.isfinite(hu) and np.isfinite(ld) and np.isfinite(a) and np.isfinite(am)):
            prev_up = False
            prev_dn = False
            continue

        if c < ef or ef < es:
            ex_l[i] = True
        if c > ef or ef > es:
            ex_s[i] = True

        # Asymmetric speed: faster downside breakdown (12-bar) confirmed by rising volatility
        up_state = (c > hu) and (ef > es) and (c > es)
        dn_state = (c < ld) and (ef < es) and (a >= am * vol_mult)

        if dn_state and not prev_dn:
            sig[i] = -1
        elif up_state and not prev_up:
            sig[i] = 1

        prev_up = up_state
        prev_dn = dn_state

    return sig, ex_l, ex_s


@njit
def _dual_tf_macro_pullback_kernel(
    close: np.ndarray,
    ema50: np.ndarray,
    ema200: np.ndarray,
    adx: np.ndarray,
    rsi: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    adx_min = max(12.0, 18.0 * (0.85 + 0.15 * th))
    rsi_os = min(48.0, max(30.0, 42.0 - 3.0 * (th - 1.0)))
    rsi_ob = max(52.0, min(70.0, 58.0 + 3.0 * (th - 1.0)))

    for i in range(1, n):
        e50 = ema50[i]
        e200 = ema200[i]
        ax = adx[i]
        r_now = rsi[i]
        r_prev = rsi[i - 1]
        if not (np.isfinite(e50) and np.isfinite(e200) and np.isfinite(ax) and np.isfinite(r_now) and np.isfinite(r_prev)):
            continue

        if e50 < e200 or r_now > 72.0:
            ex_l[i] = True
        if e50 > e200 or r_now < 28.0:
            ex_s[i] = True

        if ax < adx_min:
            continue

        if e50 > e200 and r_prev < rsi_os and r_now >= rsi_os and close[i] > e200:
            sig[i] = 1
        elif e50 < e200 and r_prev > rsi_ob and r_now <= rsi_ob and close[i] < e200:
            sig[i] = -1

    return sig, ex_l, ex_s


@njit
def _vol_regime_mr_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    bb_mid: np.ndarray,
    bb_sd: np.ndarray,
    kc_mid: np.ndarray,
    atr: np.ndarray,
    hurst: np.ndarray,
    vix: np.ndarray,
    dxy_chg60: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.5 else 0.5
    z_th = max(1.1, 1.75 * (0.8 + 0.2 * th))
    prev_z = 0.0
    prev_ok = False

    for i in range(1, n):
        bm = bb_mid[i]
        sd = bb_sd[i]
        km = kc_mid[i]
        a = atr[i]
        if not (np.isfinite(bm) and np.isfinite(sd) and sd > 1e-12 and np.isfinite(km) and np.isfinite(a) and a > 1e-12):
            prev_ok = False
            continue

        mid = 0.5 * (bm + km)
        z = (close[i] - bm) / sd
        if close[i] >= mid:
            ex_l[i] = True
        if close[i] <= mid:
            ex_s[i] = True

        # Strictly gate OFF during macro shocks or persistent trend regimes!
        vx = vix[i]
        dm = dxy_chg60[i]
        hu = hurst[i]
        if np.isfinite(vx) and vx >= 24.0:
            prev_z = z; prev_ok = True
            continue
        if np.isfinite(dm) and abs(dm) >= 0.03:
            prev_z = z; prev_ok = True
            continue
        if np.isfinite(hu) and hu >= 0.48:
            prev_z = z; prev_ok = True
            continue

        rng = high[i] - low[i]
        clv = (2.0 * close[i] - high[i] - low[i]) / (rng if rng > 1e-12 else 1e-12)
        if prev_ok:
            if z < -z_th and prev_z >= -z_th and clv > -0.25:
                sig[i] = 1
            elif z > z_th and prev_z <= z_th and clv < 0.25:
                sig[i] = -1

        prev_z = z
        prev_ok = True

    return sig, ex_l, ex_s


@njit
def _cross_horizon_tsmom_kernel(
    close: np.ndarray,
    sigma: np.ndarray,
    h1: int,
    h2: int,
    h3: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.bool_)
    ex_s = np.zeros(n, dtype=np.bool_)

    th = threshold if threshold > 0.4 else 0.4
    score_th = max(0.20, 0.45 * th)
    inv_s1 = 1.0 / math.sqrt(float(h1))
    inv_s2 = 1.0 / math.sqrt(float(h2))
    inv_s3 = 1.0 / math.sqrt(float(h3))

    lp = np.empty(n, dtype=np.float64)
    for i in range(n):
        lp[i] = math.log(close[i] if close[i] > 1e-12 else 1e-12)

    prev_dir = 0
    for i in range(h3, n):
        sd = sigma[i]
        if not (np.isfinite(sd) and sd > 1e-9):
            prev_dir = 0
            continue
        t1 = (lp[i] - lp[i - h1]) * inv_s1 / sd
        t2 = (lp[i] - lp[i - h2]) * inv_s2 / sd
        t3 = (lp[i] - lp[i - h3]) * inv_s3 / sd
        comp = 0.25 * math.tanh(0.45 * t1) + 0.35 * math.tanh(0.45 * t2) + 0.40 * math.tanh(0.45 * t3)

        if comp < -0.05:
            ex_l[i] = True
        if comp > 0.05:
            ex_s[i] = True

        cur_dir = 0
        if comp > score_th and t2 > 0.15 and t3 > 0.0:
            cur_dir = 1
        elif comp < -score_th and t2 < -0.15 and t3 < 0.0:
            cur_dir = -1

        if cur_dir == 1 and prev_dir != 1:
            sig[i] = 1
        elif cur_dir == -1 and prev_dir != -1:
            sig[i] = -1
        prev_dir = cur_dir

    return sig, ex_l, ex_s


def _prep_macro_arr(arr: np.ndarray | None, n: int) -> np.ndarray:
    if arr is None or len(arr) != n:
        return np.full(n, np.nan, dtype=np.float64)
    return _causal_ffill(np.ascontiguousarray(arr, dtype=np.float64))


def macro_rate_trend_breakout(
    bars: BarData,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    fast_lb: int = 16,
    std_lb: int = 20,
    macro_lag: int = 40,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(1) Symmetric N-bar breakout boosted by strictly causal DXY/DFII10/DGS10 impulses."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    hh_f, ll_f = donchian(h, l, fast_lb)
    hh_s, ll_s = donchian(h, l, std_lb)
    ema_mid = ema(c, 34)
    dxy_c = _causal_diff(_prep_macro_arr(dxy, n), macro_lag, True)
    dfii_c = _causal_diff(_prep_macro_arr(dfii10, n), macro_lag, False)
    dgs_c = _causal_diff(_prep_macro_arr(dgs10, n), macro_lag, False)
    sig, ex_l, ex_s = _macro_rate_trend_kernel(c, hh_f, ll_f, hh_s, ll_s, ema_mid, dxy_c, dfii_c, dgs_c, float(threshold))
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def vix_expansion_crisis_trend(
    bars: BarData,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    breakout_lb: int = 14,
    atr_len: int = 14,
    atr_ma_len: int = 60,
    vix_ma_len: int = 20,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(2) Crisis-alpha CTA volatility-expansion breakout with strong candle body filter."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    o = np.ascontiguousarray(bars.open, dtype=np.float64)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    hh, ll = donchian(h, l, breakout_lb)
    atr = wilder_atr(h, l, c, atr_len)
    atr_ma = sma(np.nan_to_num(atr, nan=0.0), atr_ma_len)
    vx = _prep_macro_arr(vix, n)
    vx_ma = sma(np.where(np.isfinite(vx), vx, np.nan), vix_ma_len)
    sig, ex_l, ex_s = _vix_crisis_trend_kernel(o, h, l, c, hh, ll, atr, atr_ma, vx, vx_ma, float(threshold))
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def short_bias_breakdown_momentum(
    bars: BarData,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    up_lb: int = 24,
    dn_lb: int = 12,
    ema_fast_len: int = 12,
    ema_slow_len: int = 40,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(3) Asymmetric speed downside breakdown (12-bar) vs upside breakout (24-bar)."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    hh_up, _ = donchian(h, l, up_lb)
    _, ll_dn = donchian(h, l, dn_lb)
    ef = ema(c, ema_fast_len)
    es = ema(c, ema_slow_len)
    atr = wilder_atr(h, l, c, 14)
    atr_ma = sma(np.nan_to_num(atr, nan=0.0), 48)
    sig, ex_l, ex_s = _short_bias_breakdown_kernel(c, hh_up, ll_dn, ef, es, atr, atr_ma, float(threshold))
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def dual_timeframe_macro_pullback(
    bars: BarData,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    ema_fast_len: int = 50,
    ema_slow_len: int = 200,
    adx_len: int = 14,
    rsi_len: int = 14,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(4) Structural trend (EMA50/200 + ADX>=18) + causal RSI pullback resumption."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    e50 = ema(c, ema_fast_len)
    e200 = ema(c, ema_slow_len)
    ax, _, _ = adx_dmi(h, l, c, adx_len)
    rsi = wilder_rsi(c, rsi_len)
    sig, ex_l, ex_s = _dual_tf_macro_pullback_kernel(c, e50, e200, ax, rsi, float(threshold))
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def volatility_regime_mean_reversion(
    bars: BarData,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    bb_len: int = 20,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(5) Bounded BB/Keltner mean reversion strictly gated OFF during macro shocks & trends."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    h = np.ascontiguousarray(bars.high, dtype=np.float64)
    l = np.ascontiguousarray(bars.low, dtype=np.float64)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    bb_mid, _, _, bb_sd = bollinger_bands(c, bb_len, 2.0)
    kc_mid = ema(c, bb_len)
    atr = wilder_atr(h, l, c, 14)
    hurst = multi_horizon_hurst(c, w_short=48, w_long=96)
    vx = _prep_macro_arr(vix, n)
    dxy_c60 = _causal_diff(_prep_macro_arr(dxy, n), 60, True)
    sig, ex_l, ex_s = _vol_regime_mr_kernel(h, l, c, bb_mid, bb_sd, kc_mid, atr, hurst, vx, dxy_c60, float(threshold))
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


def cross_horizon_tsmom_volscale(
    bars: BarData,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    h1: int = 20,
    h2: int = 60,
    h3: int = 120,
    vol_len: int = 40,
    warmup: int = DEFAULT_WARMUP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(6) Volatility-scaled multi-horizon time-series momentum (20/60/120 bars) with edge flips."""
    n = len(bars)
    if n == 0:
        return _empty_signal_tuple(0)
    c = np.ascontiguousarray(bars.close, dtype=np.float64)
    lr = _causal_safe_log_ret(c)
    sigma = rolling_std(lr, vol_len)
    sig, ex_l, ex_s = _cross_horizon_tsmom_kernel(c, sigma, int(h1), int(h2), int(h3), float(threshold))
    return _finalize_outputs(sig, ex_l, ex_s, warmup=warmup)


PHASE5_ALPHA_REGISTRY: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
    "macro_rate_trend_breakout": macro_rate_trend_breakout,
    "vix_expansion_crisis_trend": vix_expansion_crisis_trend,
    "short_bias_breakdown_momentum": short_bias_breakdown_momentum,
    "dual_timeframe_macro_pullback": dual_timeframe_macro_pullback,
    "volatility_regime_mean_reversion": volatility_regime_mean_reversion,
    "cross_horizon_tsmom_volscale": cross_horizon_tsmom_volscale,
}

PHASE5_ALPHA_NAMES: tuple[str, ...] = tuple(PHASE5_ALPHA_REGISTRY.keys())


def compute_phase5_alpha(
    bars: BarData,
    family: str,
    threshold: float = 1.0,
    dxy: np.ndarray | None = None,
    dfii10: np.ndarray | None = None,
    dgs10: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute any registered Phase 5 causal alpha returning `(sig_int8, exit_long_bool, exit_short_bool)`."""
    if family not in PHASE5_ALPHA_REGISTRY:
        raise ValueError(f"Unknown Phase 5 alpha family: {family!r}. Available: {PHASE5_ALPHA_NAMES}")
    return PHASE5_ALPHA_REGISTRY[family](
        bars, threshold=threshold, dxy=dxy, dfii10=dfii10, dgs10=dgs10, vix=vix, **kwargs,
    )
