"""Independent Stop Loss Discovery Engine — all 12 causal SL models.

Every model returns a float64 array `sl_dist` (price distance in USD/oz, > 0, NaN during warmup),
evaluated strictly causally at close of bar `i` so position sizing keeps initial risk fixed at 1R!
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from xau_factory.data.timeframes import BarData
from xau_factory.features.math_features import kalman_2d_filter, causal_haar_wavelet_features, microstructure_features, distribution_features
from xau_factory.features.tech_features import donchian, wilder_atr

SL_MODEL_NAMES: tuple[str, ...] = (
    "fixed_pct",
    "fixed_usd",
    "atr",
    "volatility_gk",
    "donchian_hh_ll",
    "market_structure",
    "statistical_quantile",
    "probability_cf",
    "liquidity_sweep",
    "fractal_williams",
    "regime_atr",
    "dynamic_kalman_wavelet",
)


@njit
def _causal_swing_sl(high: np.ndarray, low: np.ndarray, close: np.ndarray, lookback: int, pad: np.ndarray, sig_dir: np.ndarray | None = None) -> np.ndarray:
    """Distance to recent causal swing pivot (confirmed 2 bars ago) + pad, floored at 0.5*pad."""
    n = len(close)
    out = np.full(n, np.nan)
    last_sh = high[0]
    last_sl = low[0]
    for i in range(4, n):
        # Pivot at i-2 is confirmed strictly at bar i (uses i-4..i, zero lookahead!)
        p = i - 2
        if high[p] >= high[p - 1] and high[p] >= high[p - 2] and high[p] >= high[p + 1] and high[p] >= high[p + 2]:
            last_sh = high[p]
        if low[p] <= low[p - 1] and low[p] <= low[p - 2] and low[p] <= low[p + 1] and low[p] <= low[p + 2]:
            last_sl = low[p]
        # Use symmetric distance fallback based on direction if available, else mean of swing distances
        d_long = max(close[i] - last_sl, 0.5 * pad[i]) + 0.25 * pad[i]
        d_short = max(last_sh - close[i], 0.5 * pad[i]) + 0.25 * pad[i]
        if i >= lookback:
            out[i] = 0.5 * (d_long + d_short)
    return out


@njit
def _causal_mae_quantile_sl(high: np.ndarray, low: np.ndarray, close: np.ndarray, horizon: int, q: float, w: int, min_sl: float) -> np.ndarray:
    """Causal statistical quantile of historical adverse excursions over prior completed windows."""
    n = len(close)
    out = np.full(n, np.nan)
    buf = np.zeros(w)
    for i in range(w + horizon, n):
        cnt = 0
        for j in range(i - w - horizon, i - horizon):
            # Completed horizon window [j+1 .. j+horizon] strictly ended at <= i-1
            c0 = close[j]
            mn = low[j + 1]
            mx = high[j + 1]
            for k in range(j + 2, j + horizon + 1):
                if low[k] < mn: mn = low[k]
                if high[k] > mx: mx = high[k]
            adv = max(c0 - mn, mx - c0)
            buf[cnt] = adv
            cnt += 1
        sub = np.sort(buf[:cnt])
        qi = int(min(max(q * (cnt - 1), 0.0), cnt - 1))
        out[i] = max(sub[qi], min_sl)
    return out


@njit
def _prior_session_liq_sl(high: np.ndarray, low: np.ndarray, close: np.ndarray, day_id: np.ndarray, atr: np.ndarray) -> np.ndarray:
    """Liquidity-based stop referencing prior completed day's range scaled safely."""
    n = len(close)
    out = np.full(n, np.nan)
    cur_d = day_id[0]
    dh = high[0]; dl = low[0]
    prev_h = np.nan; prev_l = np.nan
    for i in range(n):
        if day_id[i] != cur_d:
            prev_h = dh; prev_l = dl
            cur_d = day_id[i]
            dh = high[i]; dl = low[i]
        else:
            if high[i] > dh: dh = high[i]
            if low[i] < dl: dl = low[i]
        if np.isfinite(prev_h) and np.isfinite(atr[i]):
            prng = max(prev_h - prev_l, atr[i])
            out[i] = 0.5 * (0.35 * prng + 1.0 * atr[i])
    return out


def compute_sl_distance(
    bars: BarData,
    model_name: str,
    param: float,
    atr_cache: dict[int, np.ndarray] | None = None,
    regime_id: np.ndarray | None = None,
    lookback: int = 20,
    min_sl: float = 0.25,
) -> np.ndarray:
    """Compute causal SL distance array (quote units) for any of the 12 Stop Loss models."""
    c = bars.close
    h = bars.high
    l = bars.low
    n = len(c)
    if atr_cache is not None and 14 in atr_cache:
        atr14 = atr_cache[14]
    else:
        atr14 = wilder_atr(h, l, c, 14)

    atr_safe = np.where(np.isfinite(atr14), atr14, np.maximum(h - l, min_sl))

    if model_name == "fixed_pct":
        sl = c * (param / 100.0)
    elif model_name == "fixed_usd":
        sl = np.full(n, float(param), dtype=np.float64)
    elif model_name == "atr":
        atr_w = atr_cache[lookback] if (atr_cache is not None and lookback in atr_cache) else wilder_atr(h, l, c, lookback)
        sl = param * atr_w
    elif model_name == "volatility_gk":
        gk = microstructure_features(bars.open, h, l, c, w=max(10, lookback))["garman_klass_vol"]
        sl = param * gk * c
    elif model_name == "donchian_hh_ll":
        hh, ll = donchian(h, l, w=max(5, lookback))
        sl = param * 0.5 * (hh - ll)
    elif model_name == "market_structure":
        sl = param * _causal_swing_sl(h, l, c, max(10, lookback), atr_safe)
    elif model_name == "statistical_quantile":
        q = min(max(param, 0.50), 0.99)
        sl = _causal_mae_quantile_sl(h, l, c, horizon=min(12, max(3, lookback // 2)), q=q, w=120, min_sl=min_sl)
    elif model_name == "probability_cf":
        _, _, cfq, _ = distribution_features(c, w=max(30, lookback * 2), alpha_z=-1.96)
        sl = np.abs(cfq) * c * param
    elif model_name == "liquidity_sweep":
        sl = param * _prior_session_liq_sl(h, l, c, bars.day_id, atr_safe)
    elif model_name == "fractal_williams":
        # Confirmed Williams fractal (+2 bar lag strictly causal) scaled by param
        sl = param * _causal_swing_sl(h, l, c, 10, atr_safe) * 1.15
    elif model_name == "regime_atr":
        # Wider stops in high-vol/breakout regimes, tighter in low-vol/range
        rg = regime_id if regime_id is not None else np.zeros(n, dtype=np.int8)
        mult = np.where((rg == 3) | (rg == 5) | (rg == 6), param * 1.4,
                        np.where((rg == 2) | (rg == 4), param * 0.75, param))
        sl = mult * atr14
    elif model_name == "dynamic_kalman_wavelet":
        _, _, _, kstd = kalman_2d_filter(c)
        _, _, wnoise = causal_haar_wavelet_features(c, w=max(16, lookback))
        dyn = np.sqrt(np.maximum(kstd * kstd + np.nan_to_num(wnoise, nan=0.0) ** 2, 0.0))
        sl = param * np.maximum(dyn, 0.25 * atr_safe)
    else:
        raise ValueError(f"Unknown SL model: {model_name}")

    # Clip extreme outlier stops and keep warmup NaNs strictly NaN
    sl = np.where(np.isfinite(sl), np.maximum(sl, min_sl), np.nan)
    return np.ascontiguousarray(sl, dtype=np.float64)


def build_atr_sl_matrix(bars: BarData, mults: list[float], atr_len: int = 14, min_sl: float = 0.25) -> np.ndarray:
    """Fast contiguous (n_sl, n_bars) ATR stop matrix for batch native sweeps."""
    atr = wilder_atr(bars.high, bars.low, bars.close, atr_len)
    m = np.asarray(mults, dtype=np.float64)[:, None]
    mat = m * atr[None, :]
    mat = np.where(np.isfinite(mat), np.maximum(mat, min_sl), np.nan)
    return np.ascontiguousarray(mat, dtype=np.float64)
