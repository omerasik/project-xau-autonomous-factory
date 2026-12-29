"""Adaptive Volatility Intelligence Engine (Tom Sosnoff / VRP Hypothesis Module).

Strictly causal, bit-for-bit prefix-invariant feature & signal engine modeling:
  - Implied Volatility (IV) from causal GVZ (Cboe Gold ETF Volatility Index)
  - Realized Volatility (RV) at 5/20/60-bar horizons (close-to-close + Garman-Klass)
  - Volatility Risk Premium (VRP = IV - RV_20, and VRP ratio = IV / RV_20)
  - Causal IV Rank and IV Percentile (rolling window, zero future leakage)
  - Volatility of Volatility (rolling std of IV log changes)
  - Implied Expected Move (1-bar and 5-bar 1-sigma bands) & lagged Expected-Move Surprise
  - Volatility Regimes (compressed, normal, elevated VRP, stress spike, crisis extreme)
  - Volatility Targeting multiplier (inverse-vol scaling clipped to safe bounds)

And three testable, strictly causal Volatility Alpha signals:
  1. `vol_squeeze_breakout_signal` : Low IV Rank + compressed RV followed by expansion breakout
  2. `iv_spike_fade_signal`        : Post-IV-spike stabilization mean-reversion signal
  3. `vrp_regime_gate`             : Multiplicative filter / sizing gate based on VRP & crisis state

STRICT CAUSALITY GUARANTEE:
  Every output at index `i` depends ONLY on inputs at indices `<= i`.
  For all prefix lengths `0 <= t <= n`, `fn(x[:t]) == fn(x)[:t]` bit-for-bit.
"""

from __future__ import annotations

import math

import numpy as np

# Discrete Volatility Regime Codes
REGIME_COMPRESSED = 0       # Low IV Rank & low RV (squeeze / breakout setup)
REGIME_NORMAL = 1           # Balanced IV & RV
REGIME_ELEVATED_VRP = 2     # IV richly priced above RV (mean-reversion / calm harvest zone)
REGIME_STRESS_SPIKE = 3     # Rapid IV expansion / elevated vol-of-vol
REGIME_CRISIS_EXTREME = 4   # Extreme IV/RV tail risk (reduce leverage / hibernate)


def causal_log_returns(close: np.ndarray) -> np.ndarray:
    """Strictly causal log returns: r[i] = log(close[i] / close[i-1]), r[0] = nan."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if np.isfinite(c[i]) and np.isfinite(c[i - 1]) and c[i] > 0.0 and c[i - 1] > 0.0:
            out[i] = math.log(c[i] / c[i - 1])
    return out


def causal_realized_vol(close: np.ndarray, window: int, ann_factor: float = 252.0) -> np.ndarray:
    """Annualized close-to-close realized volatility (decimal), strictly causal."""
    r = causal_log_returns(close)
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    if window < 2 or n < window:
        return out
    sqrt_ann = math.sqrt(ann_factor)
    for i in range(window, n):
        seg = r[i - window + 1 : i + 1]
        valid = seg[np.isfinite(seg)]
        if len(valid) >= max(2, window // 2):
            out[i] = float(np.std(valid, ddof=1) * sqrt_ann)
    return out


def causal_garman_klass_vol(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int,
    ann_factor: float = 252.0,
) -> np.ndarray:
    """Annualized Garman-Klass range-based realized volatility (decimal), strictly causal."""
    o = np.asarray(open_, dtype=np.float64)
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    gk = np.full(n, np.nan, dtype=np.float64)
    coeff = 2.0 * math.log(2.0) - 1.0
    for i in range(n):
        if (
            np.isfinite(o[i]) and np.isfinite(h[i]) and np.isfinite(l[i]) and np.isfinite(c[i])
            and o[i] > 0.0 and h[i] > 0.0 and l[i] > 0.0 and c[i] > 0.0
            and h[i] >= l[i]
        ):
            hl = math.log(h[i] / l[i])
            co = math.log(c[i] / o[i])
            var = 0.5 * hl * hl - coeff * co * co
            gk[i] = var if var > 0.0 else 0.0

    out = np.full(n, np.nan, dtype=np.float64)
    if window < 2 or n < window:
        return out
    sqrt_ann = math.sqrt(ann_factor)
    for i in range(window - 1, n):
        seg = gk[i - window + 1 : i + 1]
        valid = seg[np.isfinite(seg)]
        if len(valid) >= max(2, window // 2):
            out[i] = float(math.sqrt(np.mean(valid)) * sqrt_ann)
    return out


def causal_iv_rank_and_percentile(iv: np.ndarray, window: int = 252) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling IV Rank and IV Percentile in [0, 1]."""
    x = np.asarray(iv, dtype=np.float64)
    n = len(x)
    rank = np.full(n, np.nan, dtype=np.float64)
    pct = np.full(n, np.nan, dtype=np.float64)
    min_obs = max(20, window // 4)
    for i in range(n):
        cur = x[i]
        if not np.isfinite(cur):
            continue
        start = max(0, i - window + 1)
        seg = x[start : i + 1]
        valid = seg[np.isfinite(seg)]
        if len(valid) < min_obs:
            continue
        lo = float(np.min(valid))
        hi = float(np.max(valid))
        if hi > lo + 1e-12:
            rank[i] = (cur - lo) / (hi - lo)
        else:
            rank[i] = 0.5
        pct[i] = float(np.sum(valid <= cur)) / float(len(valid))
    return rank, pct


def causal_rolling_zscore(arr: np.ndarray, window: int = 252, min_obs: int | None = None) -> np.ndarray:
    """Strictly causal rolling z-score."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    req = min_obs if min_obs is not None else max(20, window // 4)
    for i in range(n):
        cur = x[i]
        if not np.isfinite(cur):
            continue
        start = max(0, i - window + 1)
        seg = x[start : i + 1]
        valid = seg[np.isfinite(seg)]
        if len(valid) < req:
            continue
        sd = float(np.std(valid, ddof=1))
        if sd > 1e-12:
            out[i] = (cur - float(np.mean(valid))) / sd
        else:
            out[i] = 0.0
    return out


def causal_vol_of_vol(iv: np.ndarray, window: int = 20, ann_factor: float = 252.0) -> np.ndarray:
    """Annualized Volatility of Implied Volatility (std of log changes of IV)."""
    return causal_realized_vol(iv, window=window, ann_factor=ann_factor)


def compute_volatility_intelligence(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    iv_pct_points: np.ndarray | None = None,
    ann_factor: float = 252.0,
    rank_window: int = 252,
    target_ann_vol: float = 0.12,
    min_scale: float = 0.25,
    max_scale: float = 1.50,
) -> dict[str, np.ndarray]:
    """Compute the full strictly causal Adaptive Volatility Intelligence state.

    Parameters
    ----------
    iv_pct_points : array-like or None
        Causally aligned implied volatility in percentage points (e.g. GVZ = 18.5 means 18.5%).
        Converted internally to annualized decimal (0.185). If None, falls back to rv_20 for
        regime/sizing calculations while leaving `iv` / `vrp` as NaN.
    """
    c = np.asarray(close, dtype=np.float64)
    n = len(c)

    rv_5 = causal_realized_vol(c, window=5, ann_factor=ann_factor)
    rv_20 = causal_realized_vol(c, window=20, ann_factor=ann_factor)
    rv_60 = causal_realized_vol(c, window=60, ann_factor=ann_factor)
    gk_20 = causal_garman_klass_vol(open_, high, low, c, window=20, ann_factor=ann_factor)

    if iv_pct_points is not None:
        iv_raw = np.asarray(iv_pct_points, dtype=np.float64)
        iv = np.where(np.isfinite(iv_raw) & (iv_raw > 0.0), iv_raw / 100.0, np.nan)
    else:
        iv = np.full(n, np.nan, dtype=np.float64)

    # Active vol series for regime/sizing when IV is available vs fallback
    active_vol = np.where(np.isfinite(iv), iv, rv_20)

    vrp = np.where(np.isfinite(iv) & np.isfinite(rv_20), iv - rv_20, np.nan)
    vrp_ratio = np.where(np.isfinite(iv) & np.isfinite(rv_20) & (rv_20 > 1e-9), iv / rv_20, np.nan)
    vrp_z = causal_rolling_zscore(vrp, window=rank_window)

    iv_rank, iv_pct = causal_iv_rank_and_percentile(active_vol, window=rank_window)
    iv_z = causal_rolling_zscore(active_vol, window=rank_window)
    vol_of_vol = causal_vol_of_vol(active_vol, window=20, ann_factor=ann_factor)

    sqrt_ann = math.sqrt(ann_factor)
    sqrt_5d = math.sqrt(ann_factor / 5.0)
    expected_move_1d = np.where(np.isfinite(active_vol) & np.isfinite(c), c * active_vol / sqrt_ann, np.nan)
    expected_move_5d = np.where(np.isfinite(active_vol) & np.isfinite(c), c * active_vol / sqrt_5d, np.nan)

    # Strictly causal Expected-Move Surprise: |close[t] - close[t-1]| / expected_move_1d[t-1]
    em_surprise = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        em_prev = expected_move_1d[i - 1]
        if np.isfinite(em_prev) and em_prev > 1e-9 and np.isfinite(c[i]) and np.isfinite(c[i - 1]):
            em_surprise[i] = abs(c[i] - c[i - 1]) / em_prev

    # 1-day IV jump (ratio - 1)
    iv_jump_1d = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if np.isfinite(active_vol[i]) and np.isfinite(active_vol[i - 1]) and active_vol[i - 1] > 1e-9:
            iv_jump_1d[i] = active_vol[i] / active_vol[i - 1] - 1.0

    vol_spike = np.zeros(n, dtype=bool)
    for i in range(n):
        z = iv_z[i]
        j = iv_jump_1d[i]
        if (np.isfinite(z) and z > 2.0) or (np.isfinite(j) and j > 0.15):
            vol_spike[i] = True

    # Discrete causal Volatility Regime
    vol_regime = np.full(n, REGIME_NORMAL, dtype=np.int32)
    for i in range(n):
        z = iv_z[i]
        r = iv_rank[i]
        vz = vrp_z[i]
        if (np.isfinite(z) and z > 2.5) or (np.isfinite(r) and r > 0.92):
            vol_regime[i] = REGIME_CRISIS_EXTREME
        elif vol_spike[i] or (np.isfinite(z) and z > 1.5):
            vol_regime[i] = REGIME_STRESS_SPIKE
        elif np.isfinite(vz) and vz > 0.75:
            vol_regime[i] = REGIME_ELEVATED_VRP
        elif np.isfinite(r) and r < 0.25:
            vol_regime[i] = REGIME_COMPRESSED
        else:
            vol_regime[i] = REGIME_NORMAL

    # Causal Volatility Targeting Multiplier (inverse vol)
    vol_target_scale = np.ones(n, dtype=np.float64)
    for i in range(n):
        v = rv_20[i]
        if np.isfinite(iv[i]) and np.isfinite(rv_20[i]):
            # Blend 50/50 RV and IV so sizing reacts fast to realized moves AND implied stress
            v = 0.5 * rv_20[i] + 0.5 * iv[i]
        if np.isfinite(v) and v > 1e-6:
            s = target_ann_vol / v
            if s < min_scale:
                s = min_scale
            elif s > max_scale:
                s = max_scale
            vol_target_scale[i] = s

    return {
        "iv": iv,
        "rv_5": rv_5,
        "rv_20": rv_20,
        "rv_60": rv_60,
        "gk_20": gk_20,
        "vrp": vrp,
        "vrp_ratio": vrp_ratio,
        "vrp_z": vrp_z,
        "iv_rank": iv_rank,
        "iv_pct": iv_pct,
        "iv_z": iv_z,
        "vol_of_vol": vol_of_vol,
        "expected_move_1d": expected_move_1d,
        "expected_move_5d": expected_move_5d,
        "em_surprise": em_surprise,
        "iv_jump_1d": iv_jump_1d,
        "vol_spike": vol_spike,
        "vol_regime": vol_regime,
        "vol_target_scale": vol_target_scale,
    }


def generate_vol_squeeze_positions(
    close: np.ndarray,
    vi: dict[str, np.ndarray],
    lookback: int = 20,
    rank_thresh: float = 0.35,
    hold_bars: int = 10,
) -> np.ndarray:
    """Causal Volatility Squeeze Breakout positions in {-1, 0, +1}.

    Enters in the direction of a `lookback`-bar breakout ONLY when the prior bar
    was in a compressed implied/realized volatility regime (`iv_rank <= rank_thresh`).
    """
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    iv_rank = vi["iv_rank"]
    pos = np.zeros(n, dtype=np.float64)
    hold_left = 0
    cur_dir = 0.0
    for i in range(lookback + 1, n):
        if hold_left > 0:
            pos[i] = cur_dir
            hold_left -= 1
            continue
        prev_rank = iv_rank[i - 1]
        if not np.isfinite(prev_rank) or prev_rank > rank_thresh:
            continue
        win = c[i - lookback : i]
        if not np.all(np.isfinite(win)) or not np.isfinite(c[i]):
            continue
        hi = float(np.max(win))
        lo = float(np.min(win))
        if c[i] > hi:
            cur_dir = 1.0
            hold_left = hold_bars - 1
            pos[i] = cur_dir
        elif c[i] < lo:
            cur_dir = -1.0
            hold_left = hold_bars - 1
            pos[i] = cur_dir
    return pos


def generate_iv_spike_fade_positions(
    close: np.ndarray,
    vi: dict[str, np.ndarray],
    spike_z: float = 1.5,
    ma_window: int = 20,
    max_hold: int = 10,
) -> np.ndarray:
    """Causal Post-IV-Spike Mean-Reversion positions in {-1, 0, +1}.

    Waits for an IV spike (`iv_z >= spike_z` within the last 5 bars) to begin
    cooling off (`iv[i] < iv[i-1]`), then fades extreme displacement from `ma_window`
    SMA with a strict max hold period.
    """
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    iv_z = vi["iv_z"]
    iv = vi["iv"]
    rv20 = vi["rv_20"]
    vol = np.where(np.isfinite(iv), iv, rv20)

    pos = np.zeros(n, dtype=np.float64)
    hold_left = 0
    cur_dir = 0.0
    for i in range(max(ma_window, 6), n):
        if hold_left > 0:
            pos[i] = cur_dir
            hold_left -= 1
            # Exit early once mean-reverted back to MA
            ma = float(np.mean(c[i - ma_window + 1 : i + 1]))
            if (cur_dir > 0 and c[i] >= ma) or (cur_dir < 0 and c[i] <= ma):
                hold_left = 0
            continue
        recent_z = iv_z[i - 5 : i]
        if not np.any(np.isfinite(recent_z) & (recent_z >= spike_z)):
            continue
        if not (np.isfinite(vol[i]) and np.isfinite(vol[i - 1]) and vol[i] < vol[i - 1]):
            continue
        ma = float(np.mean(c[i - ma_window + 1 : i + 1]))
        em = vi["expected_move_5d"][i - 1]
        if not (np.isfinite(ma) and np.isfinite(em) and em > 1e-9):
            continue
        dist = c[i] - ma
        if dist < -0.5 * em:
            cur_dir = 1.0
            hold_left = max_hold - 1
            pos[i] = cur_dir
        elif dist > 0.5 * em:
            cur_dir = -1.0
            hold_left = max_hold - 1
            pos[i] = cur_dir
    return pos


VOL_INTEL_ALPHA_FAMILIES: tuple[str, ...] = (
    "vi_vol_squeeze_breakout",
    "vi_iv_spike_fade",
    "vi_vrp_trend_filter",
    "vi_adaptive_vol_hybrid",
)


def compute_vol_intelligence_alpha(
    bars_data,
    family: str,
    threshold: float = 1.0,
    iv_pct_points: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal int8 signal wrapper compatible with Colab GPU RawKernel.

    Returns `(sig_int8, long_entry_bool, short_entry_bool)` matching `phase3_alphas`
    and `phase5_alphas` conventions.
    """
    o = np.asarray(bars_data.open, dtype=np.float64)
    h = np.asarray(bars_data.high, dtype=np.float64)
    l = np.asarray(bars_data.low, dtype=np.float64)
    c = np.asarray(bars_data.close, dtype=np.float64)
    n = len(c)
    th = float(threshold) if math.isfinite(float(threshold)) else 1.0
    th = max(0.5, min(2.5, th))

    # Scale-free annualized factor heuristic for intraday/daily bars
    vi = compute_volatility_intelligence(o, h, l, c, iv_pct_points=iv_pct_points, ann_factor=252.0, rank_window=252)

    if family == "vi_vol_squeeze_breakout":
        rank_thresh = max(0.15, min(0.55, 0.35 * th))
        pos = generate_vol_squeeze_positions(c, vi, lookback=20, rank_thresh=rank_thresh, hold_bars=10)
    elif family == "vi_iv_spike_fade":
        spike_z = max(1.0, min(2.6, 1.5 * th))
        pos = generate_iv_spike_fade_positions(c, vi, spike_z=spike_z, ma_window=20, max_hold=10)
    elif family in ("vi_vrp_trend_filter", "vi_adaptive_vol_hybrid"):
        # Strictly causal dual-EMA trend gated OFF in CRISIS_EXTREME regime
        fast = 20
        slow = 60
        af = 2.0 / (fast + 1.0)
        as_ = 2.0 / (slow + 1.0)
        ema_f = np.full(n, np.nan, dtype=np.float64)
        ema_s = np.full(n, np.nan, dtype=np.float64)
        if n > 0 and np.isfinite(c[0]):
            ema_f[0] = c[0]
            ema_s[0] = c[0]
        for i in range(1, n):
            if np.isfinite(c[i]):
                ema_f[i] = af * c[i] + (1.0 - af) * (ema_f[i - 1] if np.isfinite(ema_f[i - 1]) else c[i])
                ema_s[i] = as_ * c[i] + (1.0 - as_) * (ema_s[i - 1] if np.isfinite(ema_s[i - 1]) else c[i])
            else:
                ema_f[i] = ema_f[i - 1]
                ema_s[i] = ema_s[i - 1]
        pos_trend = np.zeros(n, dtype=np.float64)
        for i in range(slow, n):
            if vi["vol_regime"][i] == REGIME_CRISIS_EXTREME:
                continue
            if np.isfinite(ema_f[i]) and np.isfinite(ema_s[i]):
                pos_trend[i] = 1.0 if ema_f[i] > ema_s[i] else -1.0
        if family == "vi_vrp_trend_filter":
            pos = pos_trend
        else:
            sq = generate_vol_squeeze_positions(c, vi, lookback=20, rank_thresh=max(0.15, min(0.55, 0.35 * th)), hold_bars=10)
            fd = generate_iv_spike_fade_positions(c, vi, spike_z=max(1.0, min(2.6, 1.5 * th)), ma_window=20, max_hold=10)
            blend = 0.60 * pos_trend + 0.25 * sq + 0.15 * fd
            pos = np.where(blend > 0.20, 1.0, np.where(blend < -0.20, -1.0, 0.0))
    else:
        raise ValueError(f"Unknown Volatility Intelligence family: {family}")

    sig = np.zeros(n, dtype=np.int8)
    long_e = np.zeros(n, dtype=bool)
    short_e = np.zeros(n, dtype=bool)
    for i in range(n):
        if pos[i] > 0.5:
            sig[i] = 1
            if i == 0 or pos[i - 1] <= 0.5:
                long_e[i] = True
        elif pos[i] < -0.5:
            sig[i] = -1
            if i == 0 or pos[i - 1] >= -0.5:
                short_e[i] = True
    return sig, long_e, short_e

