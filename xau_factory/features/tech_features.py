"""Strictly causal classical technical indicator library for Project XAU.

Includes SMA, EMA, WMA, HMA, MACD, RSI (Wilder), ATR, ADX/+DI/-DI, Stochastic,
causal Ichimoku (NO Chikou future shift!), Bollinger Bands, Parabolic SAR,
Volume Z-score / Session-VWAP, causal RSI/MACD pivot divergence, Engulfing/Pinbar,
Donchian HH/LL, and prior-day Classic/Camarilla Pivots.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit
def sma(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    if w <= 0 or n < w:
        return out
    s = 0.0
    for i in range(n):
        s += x[i]
        if i >= w:
            s -= x[i - w]
        if i >= w - 1:
            out[i] = s / w
    return out


@njit
def ema(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    if w <= 0 or n < w:
        return out
    k = 2.0 / (w + 1.0)
    s = 0.0
    for i in range(w):
        s += x[i]
    val = s / w
    out[w - 1] = val
    for i in range(w, n):
        val = x[i] * k + val * (1.0 - k)
        out[i] = val
    return out


@njit
def wma(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    if w <= 0 or n < w:
        return out
    denom = 0.5 * w * (w + 1.0)
    for i in range(w - 1, n):
        s = 0.0
        for j in range(w):
            s += x[i - w + 1 + j] * (j + 1.0)
        out[i] = s / denom
    return out


def hma(x: np.ndarray, w: int) -> np.ndarray:
    half = max(1, w // 2)
    sq = max(1, int(math.sqrt(w)))
    diff = 2.0 * wma(x, half) - wma(x, w)
    # Replace leading NaNs safely before final WMA
    out = np.full(len(x), np.nan)
    valid_idx = np.flatnonzero(np.isfinite(diff))
    if len(valid_idx) >= sq:
        sub = wma(diff[valid_idx[0]:], sq)
        out[valid_idx[0]:] = sub
    return out


@njit
def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, w: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl if hl > hc else hc
        tr[i] = m if m > lc else lc
    if n < w:
        return out
    s = 0.0
    for i in range(w):
        s += tr[i]
    val = s / w
    out[w - 1] = val
    for i in range(w, n):
        val = (val * (w - 1.0) + tr[i]) / w
        out[i] = val
    return out


@njit
def wilder_rsi(close: np.ndarray, w: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    if n <= w:
        return out
    g_sum = 0.0; l_sum = 0.0
    for i in range(1, w + 1):
        d = close[i] - close[i - 1]
        if d > 0: g_sum += d
        else: l_sum -= d
    ag = g_sum / w
    al = l_sum / w
    out[w] = 100.0 if al <= 1e-18 else (100.0 - 100.0 / (1.0 + ag / al))
    for i in range(w + 1, n):
        d = close[i] - close[i - 1]
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        ag = (ag * (w - 1.0) + g) / w
        al = (al * (w - 1.0) + l) / w
        out[i] = 100.0 if al <= 1e-18 else (100.0 - 100.0 / (1.0 + ag / al))
    return out


def macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ef = ema(close, fast)
    es = ema(close, slow)
    line = ef - es
    sig = np.full(len(close), np.nan)
    vidx = np.flatnonzero(np.isfinite(line))
    if len(vidx) >= signal:
        sig[vidx[0]:] = ema(line[vidx[0]:], signal)
    return line, sig, line - sig


@njit
def adx_dmi(high: np.ndarray, low: np.ndarray, close: np.ndarray, w: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    adx = np.full(n, np.nan)
    pdi = np.full(n, np.nan)
    ndi = np.full(n, np.nan)
    if n <= 2 * w:
        return adx, pdi, ndi
    tr = np.zeros(n); pdm = np.zeros(n); ndm = np.zeros(n)
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        if up > dn and up > 0: pdm[i] = up
        if dn > up and dn > 0: ndm[i] = dn
    atr_s = 0.0; pd_s = 0.0; nd_s = 0.0
    for i in range(1, w + 1):
        atr_s += tr[i]; pd_s += pdm[i]; nd_s += ndm[i]
    dx_arr = np.zeros(n)
    for i in range(w, n):
        if i > w:
            atr_s = atr_s - atr_s / w + tr[i]
            pd_s = pd_s - pd_s / w + pdm[i]
            nd_s = nd_s - nd_s / w + ndm[i]
        if atr_s > 1e-18:
            p = 100.0 * pd_s / atr_s
            m = 100.0 * nd_s / atr_s
        else:
            p = 0.0; m = 0.0
        pdi[i] = p; ndi[i] = m
        dx_arr[i] = 100.0 * abs(p - m) / (p + m) if (p + m) > 1e-18 else 0.0
    s = 0.0
    for i in range(w, 2 * w):
        s += dx_arr[i]
    val = s / w
    adx[2 * w - 1] = val
    for i in range(2 * w, n):
        val = (val * (w - 1.0) + dx_arr[i]) / w
        adx[i] = val
    return adx, pdi, ndi


@njit
def donchian(high: np.ndarray, low: np.ndarray, w: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Causal Donchian highest high / lowest low over PRIOR w bars [i-w..i-1] (prevents self-breakout trap)."""
    n = len(high)
    hh = np.full(n, np.nan)
    ll = np.full(n, np.nan)
    for i in range(w, n):
        mx = high[i - w]
        mn = low[i - w]
        for j in range(i - w + 1, i):
            if high[j] > mx: mx = high[j]
            if low[j] < mn: mn = low[j]
        hh[i] = mx
        ll[i] = mn
    return hh, ll


@njit
def stochastic_kd(high: np.ndarray, low: np.ndarray, close: np.ndarray, k_len: int = 14, d_len: int = 3) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    k = np.full(n, np.nan)
    for i in range(k_len - 1, n):
        mx = high[i - k_len + 1]; mn = low[i - k_len + 1]
        for j in range(i - k_len + 2, i + 1):
            if high[j] > mx: mx = high[j]
            if low[j] < mn: mn = low[j]
        rng = mx - mn
        k[i] = 100.0 * (close[i] - mn) / rng if rng > 1e-18 else 50.0
    d = np.full(n, np.nan)
    for i in range(k_len - 1 + d_len - 1, n):
        s = 0.0
        for j in range(i - d_len + 1, i + 1):
            s += k[j]
        d[i] = s / d_len
    return k, d


@njit
def _rolling_std_numba(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    if w <= 0 or n < w:
        return out
    for i in range(w - 1, n):
        s = 0.0
        s2 = 0.0
        for j in range(i - w + 1, i + 1):
            v = x[j]
            s += v
            s2 += v * v
        m = s / w
        var = s2 / w - m * m
        out[i] = math.sqrt(var) if var > 0.0 else 0.0
    return out


def bollinger_bands(close: np.ndarray, w: int = 20, k_std: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mid = sma(close, w)
    sd = _rolling_std_numba(close, w)
    upper = mid + k_std * sd
    lower = mid - k_std * sd
    width = (upper - lower) / np.maximum(mid, 1e-9)
    pct_b = (close - lower) / np.maximum(upper - lower, 1e-9)
    return mid, pct_b, width, sd


@njit
def causal_ichimoku(high: np.ndarray, low: np.ndarray, t_len: int = 9, k_len: int = 26, b_len: int = 52) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal Ichimoku (Tenkan, Kijun, Senkou A shifted forward strictly, Senkou B shifted forward strictly).

    Chikou span is intentionally omitted because plotting future close backwards creates lookahead.
    """
    n = len(high)
    tenkan = np.full(n, np.nan)
    kijun = np.full(n, np.nan)
    span_a_raw = np.full(n, np.nan)
    span_b_raw = np.full(n, np.nan)
    for i in range(n):
        if i >= t_len - 1:
            mx = high[i - t_len + 1]; mn = low[i - t_len + 1]
            for j in range(i - t_len + 2, i + 1):
                if high[j] > mx: mx = high[j]
                if low[j] < mn: mn = low[j]
            tenkan[i] = 0.5 * (mx + mn)
        if i >= k_len - 1:
            mx = high[i - k_len + 1]; mn = low[i - k_len + 1]
            for j in range(i - k_len + 2, i + 1):
                if high[j] > mx: mx = high[j]
                if low[j] < mn: mn = low[j]
            kijun[i] = 0.5 * (mx + mn)
            span_a_raw[i] = 0.5 * (tenkan[i] + kijun[i])
        if i >= b_len - 1:
            mx = high[i - b_len + 1]; mn = low[i - b_len + 1]
            for j in range(i - b_len + 2, i + 1):
                if high[j] > mx: mx = high[j]
                if low[j] < mn: mn = low[j]
            span_b_raw[i] = 0.5 * (mx + mn)
    span_a = np.full(n, np.nan)
    span_b = np.full(n, np.nan)
    for i in range(k_len, n):
        span_a[i] = span_a_raw[i - k_len]
        span_b[i] = span_b_raw[i - k_len]
    return tenkan, kijun, span_a, span_b


@njit
def parabolic_sar(high: np.ndarray, low: np.ndarray, af_step: float = 0.02, af_max: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Causal Parabolic SAR: returns (sar_value, sar_dir +1/-1)."""
    n = len(high)
    sar = np.full(n, np.nan)
    sdir = np.zeros(n, dtype=np.int8)
    if n < 2:
        return sar, sdir
    bull = True
    af = af_step
    ep = high[0]
    cur = low[0]
    sar[0] = cur; sdir[0] = 1
    for i in range(1, n):
        nxt = cur + af * (ep - cur)
        if bull:
            if low[i] < nxt:
                bull = False
                cur = ep
                ep = low[i]
                af = af_step
            else:
                cur = nxt
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            if high[i] > nxt:
                bull = True
                cur = ep
                ep = high[i]
                af = af_step
            else:
                cur = nxt
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)
        sar[i] = cur
        sdir[i] = 1 if bull else -1
    return sar, sdir


def engulfing_patterns(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Returns +1 bullish engulfing, -1 bearish engulfing, 0 none."""
    n = len(close_a)
    out = np.zeros(n, dtype=np.int8)
    prev_bull = close_a[:-1] > open_a[:-1]
    prev_bear = close_a[:-1] < open_a[:-1]
    cur_bull = close_a[1:] > open_a[1:]
    cur_bear = close_a[1:] < open_a[1:]
    bull_eng = prev_bear & cur_bull & (close_a[1:] >= open_a[:-1]) & (open_a[1:] <= close_a[:-1])
    bear_eng = prev_bull & cur_bear & (close_a[1:] <= open_a[:-1]) & (open_a[1:] >= close_a[:-1])
    out[1:] = np.where(bull_eng, 1, np.where(bear_eng, -1, 0)).astype(np.int8)
    return out


def prior_day_pivots(high: np.ndarray, low: np.ndarray, close: np.ndarray, day_id: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal prior-day Classic Pivot (PP, R1, S1) updated only after previous day completes."""
    n = len(close)
    pp = np.full(n, np.nan)
    r1 = np.full(n, np.nan)
    s1 = np.full(n, np.nan)
    cur_d = day_id[0]
    dh = high[0]; dl = low[0]; dc = close[0]
    p_pp = np.nan; p_r1 = np.nan; p_s1 = np.nan
    for i in range(n):
        if day_id[i] != cur_d:
            p_pp = (dh + dl + dc) / 3.0
            p_r1 = 2.0 * p_pp - dl
            p_s1 = 2.0 * p_pp - dh
            cur_d = day_id[i]
            dh = high[i]; dl = low[i]; dc = close[i]
        else:
            if high[i] > dh: dh = high[i]
            if low[i] < dl: dl = low[i]
            dc = close[i]
        pp[i] = p_pp; r1[i] = p_r1; s1[i] = p_s1
    return pp, r1, s1


@njit
def session_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, vol: np.ndarray, day_id: np.ndarray) -> np.ndarray:
    """Causal intraday session VWAP resetting at each UTC day boundary (falls back to equal-weight TWAP if vol==0)."""
    n = len(close)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    cur_d = day_id[0]
    pv = 0.0; vv = 0.0
    for i in range(n):
        if day_id[i] != cur_d:
            cur_d = day_id[i]
            pv = 0.0; vv = 0.0
        typ = (high[i] + low[i] + close[i]) / 3.0
        w = vol[i] if vol[i] > 0.0 else 1.0
        pv += typ * w
        vv += w
        out[i] = pv / vv
    return out


@njit
def causal_rsi_divergence(close: np.ndarray, rsi_arr: np.ndarray, lookback: int = 20) -> np.ndarray:
    """Strict causal divergence proxy comparing current local trough/peak vs prior causal window."""
    n = len(close)
    out = np.zeros(n, dtype=np.int8)
    for i in range(lookback + 2, n):
        ri = rsi_arr[i]
        if not np.isfinite(ri):
            continue
        ok = True
        p_min = close[i - lookback]; p_min_idx = i - lookback
        p_max = close[i - lookback]; p_max_idx = i - lookback
        for j in range(i - lookback, i):
            rj = rsi_arr[j]
            if not np.isfinite(rj):
                ok = False
                break
            cj = close[j]
            if cj < p_min:
                p_min = cj; p_min_idx = j
            if cj > p_max:
                p_max = cj; p_max_idx = j
        if not ok:
            continue
        if close[i] < p_min and ri > rsi_arr[p_min_idx] + 3.0 and ri < 45.0:
            out[i] = 1
        elif close[i] > p_max and ri < rsi_arr[p_max_idx] - 3.0 and ri > 55.0:
            out[i] = -1
    return out


@njit
def volume_zscore(vol: np.ndarray, w: int = 48) -> np.ndarray:
    n = len(vol)
    out = np.full(n, np.nan)
    for i in range(w - 1, n):
        s = 0.0; s2 = 0.0
        for j in range(i - w + 1, i + 1):
            v = vol[j]
            s += v; s2 += v * v
        m = s / w
        var = s2 / w - m * m
        if var > 1e-24:
            out[i] = (vol[i] - m) / math.sqrt(var)
        else:
            out[i] = 0.0
    return out
