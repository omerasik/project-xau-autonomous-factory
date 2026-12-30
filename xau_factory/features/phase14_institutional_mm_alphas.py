"""Phase 14 Strictly Causal Institutional Market-Maker & Hedge-Fund Alpha Library.

Implements 6 genuinely distinct, scale-invariant, strictly causal institutional alpha
families combining market-making inventory/order-flow theory, Hawkes jump-clustering,
2D Kalman-OU statistical arbitrage, and hybrid evolutions of Phase 8 Champions:

  1. `mm_avellaneda_stoikov_inventory_skew` : Causal dealer inventory q_t (rolling 24-bar
     signed BVC volume z-score), rolling variance sigma_t^2, reservation price displacement
     (s_t - r_t) / ATR_t; fades extreme non-toxic inventory skew when jump toxicity is low.
  2. `mm_ofi_liquidity_vacuum_snipe`        : Causal Cont-style Order Flow Imbalance proxy
     + intrabar range-per-volume depth thinning (liquidity vacuum sweep of prior 16-bar H/L
     followed by immediate absorption close).
  3. `hf_hawkes_self_exciting_momentum`     : Causal exponential Hawkes jump-clustering
     intensity (lambda_t+, lambda_t-, beta = 0.25) triggered on |r_t| > 1.4 * sigma_{t-1}
     with positive net directional intensity & EMA trend confirmation.
  4. `hf_kalman_ou_stat_arb_spread`         : Causal 2D Kalman log-price/velocity filter
     paired with Ornstein-Uhlenbeck residual z-score & half-life gate (half_life in [3, 28]
     bars) trading pullbacks aligned with Kalman velocity.
  5. `hybrid_champion_tsmom_mm_filter`      : Evolves #1 Champion (`cross_horizon_tsmom_volscale`,
     horizons 16/64/192) by filtering out entries against extreme adverse VPIN/OFI toxicity
     and timing entries on favorable market-maker skew.
  6. `hybrid_champion_trend_hawkes_boost`   : Evolves #2/#3 Champions (fast/slow EMA + causal
     Ichimoku structural trend) gated by Hawkes self-exciting directional intensity and
     calm/favorable volatility regime.

STRICT CAUSALITY & BIT-FOR-BIT PREFIX-INVARIANCE GUARANTEE:
  - Every feature and signal obeys exact prefix invariance: `f(bars[:t]) == f(bars)[:t]`
    for ALL prefix lengths `0 <= t <= len(bars)`.
  - Fixed constant `warmup = DEFAULT_WARMUP = 120` (never depends on `n`).
  - Sequential Numba `@njit` kernels without `fastmath=True`.
  - Zero `np.roll`, zero future indexing, zero Chikou lookahead, zero full-series stats.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from xau_factory.data.timeframes import BarData
from xau_factory.features.phase3_alphas import DEFAULT_WARMUP
from xau_factory.features.phase11_participant_alphas import (
    _causal_atr,
    _causal_ema,
    _causal_rolling_mean_after,
    _causal_rolling_zscore_after,
    _compute_vpin_toxicity_z_numba,
    _prior_donchian,
    _safe_log_returns,
    _sanitize_ohlcv_numba,
)

PHASE14_MM_FAMILIES: tuple[str, ...] = (
    "mm_avellaneda_stoikov_inventory_skew",
    "mm_ofi_liquidity_vacuum_snipe",
    "hf_hawkes_self_exciting_momentum",
    "hf_kalman_ou_stat_arb_spread",
    "hybrid_champion_tsmom_mm_filter",
    "hybrid_champion_trend_hawkes_boost",
)


# ---------------------------------------------------------------------------
# Strictly Causal Primitive & Microstructure Kernels (NO fastmath=True)
# ---------------------------------------------------------------------------

@njit
def _causal_rolling_std_lr(log_ret: np.ndarray, w: int) -> np.ndarray:
    """Two-pass strictly causal trailing return std (ddof=0) over log_ret[1..i]."""
    n = len(log_ret)
    out = np.zeros(n, dtype=np.float64)
    if n < 3 or w < 2:
        return out
    for i in range(1, n):
        win_start = i - w + 1 if i >= w else 1
        cnt = i - win_start + 1
        if cnt < 2:
            continue
        s = 0.0
        for j in range(win_start, i + 1):
            s += log_ret[j]
        mu = s / float(cnt)
        sq = 0.0
        for j in range(win_start, i + 1):
            d = log_ret[j] - mu
            sq += d * d
        var = sq / float(cnt)
        out[i] = math.sqrt(var) if var > 0.0 else 0.0
    return out


@njit
def _causal_ichimoku_no_nan(
    high: np.ndarray,
    low: np.ndarray,
    t_len: int = 9,
    k_len: int = 26,
    b_len: int = 52,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal Ichimoku (no Chikou shift); returns 0.0 during warmup."""
    n = len(high)
    tenkan = np.zeros(n, dtype=np.float64)
    kijun = np.zeros(n, dtype=np.float64)
    span_a_raw = np.zeros(n, dtype=np.float64)
    span_b_raw = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i >= t_len - 1:
            mx = high[i - t_len + 1]
            mn = low[i - t_len + 1]
            for j in range(i - t_len + 2, i + 1):
                if high[j] > mx:
                    mx = high[j]
                if low[j] < mn:
                    mn = low[j]
            tenkan[i] = 0.5 * (mx + mn)
        if i >= k_len - 1:
            mx = high[i - k_len + 1]
            mn = low[i - k_len + 1]
            for j in range(i - k_len + 2, i + 1):
                if high[j] > mx:
                    mx = high[j]
                if low[j] < mn:
                    mn = low[j]
            kijun[i] = 0.5 * (mx + mn)
            span_a_raw[i] = 0.5 * (tenkan[i] + kijun[i])
        if i >= b_len - 1:
            mx = high[i - b_len + 1]
            mn = low[i - b_len + 1]
            for j in range(i - b_len + 2, i + 1):
                if high[j] > mx:
                    mx = high[j]
                if low[j] < mn:
                    mn = low[j]
            span_b_raw[i] = 0.5 * (mx + mn)

    span_a = np.zeros(n, dtype=np.float64)
    span_b = np.zeros(n, dtype=np.float64)
    for i in range(k_len, n):
        span_a[i] = span_a_raw[i - k_len]
        span_b[i] = span_b_raw[i - k_len]
    return tenkan, kijun, span_a, span_b


@njit
def _compute_bvc_and_as_skew_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    vol: np.ndarray,
    log_ret: np.ndarray,
    atr14: np.ndarray,
    ret_sigma32: np.ndarray,
    inv_w: int = 24,
    z_w: int = 64,
    var_w: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal dealer inventory q_t, variance sigma_t^2, and AS reservation displacement."""
    n = len(close)
    signed_bvc = np.zeros(n, dtype=np.float64)
    ret_var32 = np.zeros(n, dtype=np.float64)
    as_disp_atr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return np.zeros(0, dtype=np.float64), ret_var32, as_disp_atr, signed_bvc

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i in range(n):
        sigma = ret_sigma32[i]
        ret_var32[i] = sigma * sigma
        if i >= 1 and sigma > 1e-12:
            z_ret = log_ret[i] / sigma
            if z_ret > 8.0:
                z_ret = 8.0
            elif z_ret < -8.0:
                z_ret = -8.0
            p_ret = 0.5 * (1.0 + math.erf(z_ret * inv_sqrt2))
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
        signed_bvc[i] = vol[i] * (2.0 * p_buy - 1.0)

    # Dealer takes the opposite side of aggressive signed flow over rolling inv_w bars.
    imb_frac = np.zeros(n, dtype=np.float64)
    if n >= inv_w:
        for i in range(inv_w - 1, n):
            s_imb = 0.0
            s_vol = 0.0
            for j in range(i - inv_w + 1, i + 1):
                s_imb += signed_bvc[j]
                s_vol += vol[j]
            if s_vol > 1e-12:
                imb_frac[i] = -s_imb / s_vol

    dealer_q_z = _causal_rolling_zscore_after(imb_frac, inv_w - 1, z_w, clip_val=6.0, std_floor=1e-12)
    var_mean = _causal_rolling_mean_after(ret_var32, 2, var_w)

    start = 2 + var_w - 1
    if n > start:
        for i in range(start, n):
            vm = var_mean[i]
            atr = atr14[i]
            if vm <= 1e-18 or atr <= 1e-12:
                continue
            sv_ratio = ret_var32[i] / vm
            if sv_ratio < 0.25:
                sv_ratio = 0.25
            elif sv_ratio > 4.0:
                sv_ratio = 4.0

            vol_to_atr = (ret_sigma32[i] * close[i]) / atr
            if vol_to_atr < 0.1:
                vol_to_atr = 0.1
            elif vol_to_atr > 4.0:
                vol_to_atr = 4.0

            disp = dealer_q_z[i] * sv_ratio * vol_to_atr
            if disp > 8.0:
                disp = 8.0
            elif disp < -8.0:
                disp = -8.0
            as_disp_atr[i] = disp

    return dealer_q_z, ret_var32, as_disp_atr, signed_bvc


@njit
def _compute_ofi_and_vacuum_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    vol: np.ndarray,
    atr14: np.ndarray,
    vol_w: int = 32,
    z_w: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Cont-style OHLCV Order Flow Imbalance z-score and range-per-volume thinning z."""
    n = len(close)
    if n < vol_w + 1:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    vol_mean = _causal_rolling_mean_after(vol, 0, vol_w)
    ofi_raw = np.zeros(n, dtype=np.float64)
    thin_raw = np.zeros(n, dtype=np.float64)

    for i in range(vol_w - 1, n):
        vm = vol_mean[i]
        atr = atr14[i]
        if vm <= 1e-12 or atr <= 1e-12:
            continue

        v_norm = vol[i] / vm
        v_cap = v_norm if v_norm < 5.0 else 5.0
        dh = math.tanh((high[i] - high[i - 1]) / atr)
        dl = math.tanh((low[i] - low[i - 1]) / atr)
        rng = high[i] - low[i]
        clv_s = (2.0 * close[i] - high[i] - low[i]) / rng if rng > 1e-12 else 0.0
        ofi_raw[i] = v_cap * (0.5 * dh + 0.5 * dl + 0.75 * clv_s)

        rng_atr = rng / atr
        if rng_atr > 10.0:
            rng_atr = 10.0
        denom_v = v_norm if v_norm > 0.15 else 0.15
        thin_raw[i] = rng_atr / denom_v

    ofi_z = _causal_rolling_zscore_after(ofi_raw, vol_w - 1, z_w, clip_val=6.0, std_floor=1e-12)
    thin_z = _causal_rolling_zscore_after(thin_raw, vol_w - 1, z_w, clip_val=6.0, std_floor=1e-12)
    return ofi_z, thin_z


@njit
def _compute_hawkes_numba(
    log_ret: np.ndarray,
    ret_sigma32: np.ndarray,
    beta: float = 0.25,
    jump_mult: float = 1.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal exponential Hawkes jump-clustering intensity (lambda_+, lambda_-, net)."""
    n = len(log_ret)
    lam_pos = np.zeros(n, dtype=np.float64)
    lam_neg = np.zeros(n, dtype=np.float64)
    hawkes_net = np.zeros(n, dtype=np.float64)
    if n < 2:
        return lam_pos, lam_neg, hawkes_net

    decay = math.exp(-beta)
    for i in range(1, n):
        lp_v = decay * lam_pos[i - 1]
        ln_v = decay * lam_neg[i - 1]
        sig_prev = ret_sigma32[i - 1]
        if i >= 33 and sig_prev > 1e-12:
            z_r = log_ret[i] / sig_prev
            if z_r > jump_mult:
                ex = z_r - jump_mult
                if ex > 3.0:
                    ex = 3.0
                lp_v += 1.0 + 0.35 * ex
            elif z_r < -jump_mult:
                ex = -z_r - jump_mult
                if ex > 3.0:
                    ex = 3.0
                ln_v += 1.0 + 0.35 * ex
        lam_pos[i] = lp_v
        lam_neg[i] = ln_v
        hawkes_net[i] = lp_v - ln_v

    return lam_pos, lam_neg, hawkes_net


@njit
def _compute_kalman_ou_numba(
    close: np.ndarray,
    ret_sigma32: np.ndarray,
    ou_w: int = 48,
    z_w: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal 2D Kalman log-price/velocity filter paired with OU residual z-score & half-life."""
    n = len(close)
    kf_resid = np.zeros(n, dtype=np.float64)
    kf_vel_z = np.zeros(n, dtype=np.float64)
    ou_z = np.zeros(n, dtype=np.float64)
    ou_half_life = np.full(n, 999.0, dtype=np.float64)
    if n < 2:
        return kf_resid, kf_vel_z, ou_z, ou_half_life

    lp = np.empty(n, dtype=np.float64)
    for i in range(n):
        ci = close[i] if close[i] > 1e-12 else 1e-12
        lp[i] = math.log(ci)

    p_hat = lp[0]
    v_hat = 0.0
    P00 = 1e-4
    P01 = 0.0
    P11 = 1e-6

    for i in range(1, n):
        sig_prev = ret_sigma32[i - 1]
        s2 = sig_prev * sig_prev
        if s2 < 1e-10:
            s2 = 1e-10
        r_obs = s2
        q_pos = 0.02 * s2
        q_vel = 0.002 * s2

        # Predict step: F = [[1, 1], [0, 1]]
        p_pred = p_hat + v_hat
        v_pred = v_hat
        P00_p = P00 + 2.0 * P01 + P11 + q_pos
        P01_p = P01 + P11
        P11_p = P11 + q_vel

        # Update step: H = [1, 0]
        innov = lp[i] - p_pred
        s_inn = P00_p + r_obs
        k0 = P00_p / s_inn
        k1 = P01_p / s_inn

        p_hat = p_pred + k0 * innov
        v_hat = v_pred + k1 * innov

        p00_new = (1.0 - k0) * P00_p
        p01_new = (1.0 - k0) * P01_p
        p11_new = P11_p - k1 * P01_p
        P00 = p00_new if p00_new > 1e-12 else 1e-12
        P01 = p01_new
        P11 = p11_new if p11_new > 1e-12 else 1e-12

        kf_resid[i] = lp[i] - p_hat
        sig_cur = ret_sigma32[i]
        if sig_cur > 1e-12:
            vz = v_hat / sig_cur
            if vz > 6.0:
                vz = 6.0
            elif vz < -6.0:
                vz = -6.0
            kf_vel_z[i] = vz

    ou_z = _causal_rolling_zscore_after(kf_resid, 1, z_w, clip_val=6.0, std_floor=1e-12)

    # Causal rolling OLS of delta(res_t) = a + b * res_{t-1} for OU half-life
    if n > ou_w + 1:
        inv_w = 1.0 / float(ou_w)
        ln2 = math.log(2.0)
        for i in range(ou_w + 1, n):
            sx = 0.0
            sy = 0.0
            for j in range(i - ou_w + 1, i + 1):
                xj = kf_resid[j - 1]
                yj = kf_resid[j] - xj
                sx += xj
                sy += yj
            mx = sx * inv_w
            my = sy * inv_w
            sxx = 0.0
            sxy = 0.0
            for j in range(i - ou_w + 1, i + 1):
                dx = kf_resid[j - 1] - mx
                dy = (kf_resid[j] - kf_resid[j - 1]) - my
                sxx += dx * dx
                sxy += dx * dy
            if sxx > 1e-18:
                b = sxy / sxx
                phi = 1.0 + b
                if b < -1e-6 and phi > 1e-4:
                    hl = -ln2 / math.log(phi)
                    if hl > 999.0:
                        hl = 999.0
                    elif hl < 0.0:
                        hl = 0.0
                    ou_half_life[i] = hl
                else:
                    ou_half_life[i] = 999.0
            else:
                ou_half_life[i] = 999.0

    return kf_resid, kf_vel_z, ou_z, ou_half_life


@njit
def _compute_tsmom_16_64_192_numba(
    close: np.ndarray,
    sigma48: np.ndarray,
    h1: int = 16,
    h2: int = 64,
    h3: int = 192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal multi-horizon (16/64/192) vol-scaled TSMOM composite and t2/t3 legs."""
    n = len(close)
    comp = np.zeros(n, dtype=np.float64)
    t2_arr = np.zeros(n, dtype=np.float64)
    t3_arr = np.zeros(n, dtype=np.float64)
    if n <= h3:
        return comp, t2_arr, t3_arr

    lp = np.empty(n, dtype=np.float64)
    for i in range(n):
        ci = close[i] if close[i] > 1e-12 else 1e-12
        lp[i] = math.log(ci)

    inv_s1 = 1.0 / math.sqrt(float(h1))
    inv_s2 = 1.0 / math.sqrt(float(h2))
    inv_s3 = 1.0 / math.sqrt(float(h3))

    for i in range(h3, n):
        sd = sigma48[i]
        if sd <= 1e-9:
            continue
        t1 = (lp[i] - lp[i - h1]) * inv_s1 / sd
        t2 = (lp[i] - lp[i - h2]) * inv_s2 / sd
        t3 = (lp[i] - lp[i - h3]) * inv_s3 / sd
        comp[i] = 0.25 * math.tanh(0.45 * t1) + 0.35 * math.tanh(0.45 * t2) + 0.40 * math.tanh(0.45 * t3)
        t2_arr[i] = t2
        t3_arr[i] = t3

    return comp, t2_arr, t3_arr


# ---------------------------------------------------------------------------
# Public Feature Computation (Precomputable & Strictly Causal)
# ---------------------------------------------------------------------------

def compute_institutional_mm_features(bars: BarData) -> dict[str, np.ndarray]:
    """Compute all strictly causal Phase 14 market-maker & hedge-fund features.

    Every returned array is float64, C-contiguous, finite, and bit-for-bit
    prefix-invariant (`f(bars[:t]) == f(bars)[:t]`).
    """
    n = len(bars)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return {
            "high": z, "low": z, "close": z, "volume": z,
            "atr14": z, "atr_mean64": z, "vol_ratio": z, "log_ret": z,
            "ret_sigma32": z, "ret_var32": z, "ret_sigma48": z,
            "signed_bvc_vol": z, "dealer_q_z": z, "as_disp_atr": z,
            "vpin_toxicity_z": z, "ofi_z": z, "vacuum_thinning_z": z,
            "hh16": z, "ll16": z,
            "hawkes_pos": z, "hawkes_neg": z, "hawkes_net": z,
            "kf_resid": z, "kf_vel_z": z, "ou_z": z, "ou_half_life": z,
            "ema12": z, "ema20": z, "ema48": z, "ema60": z,
            "tenkan": z, "kijun": z, "span_a": z, "span_b": z,
            "tsmom_comp": z, "tsmom_t2": z, "tsmom_t3": z,
        }

    o_in = np.ascontiguousarray(bars.open, dtype=np.float64)
    h_in = np.ascontiguousarray(bars.high, dtype=np.float64)
    l_in = np.ascontiguousarray(bars.low, dtype=np.float64)
    c_in = np.ascontiguousarray(bars.close, dtype=np.float64)
    v_in = np.ascontiguousarray(bars.volume, dtype=np.float64)

    _, h, l, c, v = _sanitize_ohlcv_numba(o_in, h_in, l_in, c_in, v_in)
    lr = _safe_log_returns(c)
    atr14 = _causal_atr(h, l, c, 14)
    atr_mean64 = _causal_rolling_mean_after(atr14, 13, 64)
    vol_ratio = np.zeros(n, dtype=np.float64)
    ok_vr = atr_mean64 > 1e-12
    vol_ratio[ok_vr] = np.clip(atr14[ok_vr] / atr_mean64[ok_vr], 0.0, 10.0)

    ret_sigma32 = _causal_rolling_std_lr(lr, 32)
    ret_sigma48 = _causal_rolling_std_lr(lr, 48)

    dealer_q_z, ret_var32, as_disp_atr, signed_bvc = _compute_bvc_and_as_skew_numba(
        h, l, c, v, lr, atr14, ret_sigma32, 24, 64, 96,
    )
    vpin_toxicity_z = _compute_vpin_toxicity_z_numba(h, l, c, v, lr, 32, 64)
    ofi_z, vacuum_thinning_z = _compute_ofi_and_vacuum_numba(h, l, c, v, atr14, 32, 64)
    hh16_raw, ll16_raw = _prior_donchian(h, l, 16)
    hh16 = np.nan_to_num(hh16_raw, nan=0.0)
    ll16 = np.nan_to_num(ll16_raw, nan=0.0)

    hawkes_pos, hawkes_neg, hawkes_net = _compute_hawkes_numba(lr, ret_sigma32, 0.25, 1.4)
    kf_resid, kf_vel_z, ou_z, ou_half_life = _compute_kalman_ou_numba(c, ret_sigma32, 48, 32)

    ema12 = np.nan_to_num(_causal_ema(c, 12), nan=0.0)
    ema20 = np.nan_to_num(_causal_ema(c, 20), nan=0.0)
    ema48 = np.nan_to_num(_causal_ema(c, 48), nan=0.0)
    ema60 = np.nan_to_num(_causal_ema(c, 60), nan=0.0)
    tenkan, kijun, span_a, span_b = _causal_ichimoku_no_nan(h, l, 9, 26, 52)
    tsmom_comp, tsmom_t2, tsmom_t3 = _compute_tsmom_16_64_192_numba(c, ret_sigma48, 16, 64, 192)

    out = {
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "atr14": atr14,
        "atr_mean64": atr_mean64,
        "vol_ratio": vol_ratio,
        "log_ret": lr,
        "ret_sigma32": ret_sigma32,
        "ret_var32": ret_var32,
        "ret_sigma48": ret_sigma48,
        "signed_bvc_vol": signed_bvc,
        "dealer_q_z": dealer_q_z,
        "as_disp_atr": as_disp_atr,
        "vpin_toxicity_z": vpin_toxicity_z,
        "ofi_z": ofi_z,
        "vacuum_thinning_z": vacuum_thinning_z,
        "hh16": hh16,
        "ll16": ll16,
        "hawkes_pos": hawkes_pos,
        "hawkes_neg": hawkes_neg,
        "hawkes_net": hawkes_net,
        "kf_resid": kf_resid,
        "kf_vel_z": kf_vel_z,
        "ou_z": ou_z,
        "ou_half_life": ou_half_life,
        "ema12": ema12,
        "ema20": ema20,
        "ema48": ema48,
        "ema60": ema60,
        "tenkan": tenkan,
        "kijun": kijun,
        "span_a": span_a,
        "span_b": span_b,
        "tsmom_comp": tsmom_comp,
        "tsmom_t2": tsmom_t2,
        "tsmom_t3": tsmom_t3,
    }
    return {k: np.ascontiguousarray(arr, dtype=np.float64) for k, arr in out.items()}


# ---------------------------------------------------------------------------
# Six Strictly Causal Institutional Alpha Signal Kernels (NO fastmath=True)
# ---------------------------------------------------------------------------

@njit
def _mm_avellaneda_stoikov_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    log_ret: np.ndarray,
    ret_sigma32: np.ndarray,
    atr14: np.ndarray,
    dealer_q_z: np.ndarray,
    as_disp_atr: np.ndarray,
    vpin_toxicity_z: np.ndarray,
    threshold: float,
    warmup: int,
) -> np.ndarray:
    """(1) Fade extreme non-toxic dealer inventory skew below panic jump toxicity."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    th = threshold if threshold > 0.2 else 0.2
    start = warmup if warmup > 97 else 97
    disp_th = 0.85 * th
    q_th = 0.90 * th
    prev_state = 0

    for i in range(start, n):
        atr = atr14[i]
        rng = high[i] - low[i]
        sig_prev = ret_sigma32[i - 1]
        if atr <= 1e-12 or rng <= 1e-12 or sig_prev <= 1e-12:
            prev_state = 0
            continue

        # Block fading during informed/panic jump toxicity
        if vpin_toxicity_z[i] >= 1.8 or abs(log_ret[i]) > 2.8 * sig_prev:
            prev_state = 0
            continue

        clv = (close[i] - low[i]) / rng
        disp = as_disp_atr[i]
        qz = dealer_q_z[i]
        state = 0
        # Dealer absorbed aggressive selling (q_z > 0, disp > 0) -> fade sell pressure (LONG)
        if disp >= disp_th and qz >= q_th and clv >= 0.40:
            state = 1
        # Dealer short after aggressive buying (q_z < 0, disp < 0) -> fade buy euphoria (SHORT)
        elif disp <= -disp_th and qz <= -q_th and clv <= 0.60:
            state = -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig


@njit
def _mm_ofi_liquidity_vacuum_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr14: np.ndarray,
    hh16: np.ndarray,
    ll16: np.ndarray,
    ofi_z: np.ndarray,
    vacuum_thinning_z: np.ndarray,
    threshold: float,
    warmup: int,
) -> np.ndarray:
    """(2) Prior 16-bar H/L liquidity-vacuum sweep followed by immediate absorption close."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    th = threshold if threshold > 0.2 else 0.2
    start = warmup if warmup > 96 else 96
    prev_state = 0

    for i in range(start, n):
        atr = atr14[i]
        rng = high[i] - low[i]
        hh = hh16[i]
        ll = ll16[i]
        if atr <= 1e-12 or rng <= 1e-12 or hh <= 0.0 or ll <= 0.0:
            prev_state = 0
            continue

        rng_atr = rng / atr
        thin_ok = (vacuum_thinning_z[i] >= 0.25 * th) or (rng_atr >= 1.05 * th)
        if not thin_ok:
            prev_state = 0
            continue

        clv = (close[i] - low[i]) / rng
        c = close[i]
        ofi_i = ofi_z[i]
        ofi_prev = ofi_z[i - 1]
        min_exc = 0.10 * th

        swept_dn = (low[i] < ll) and (c > ll) and ((ll - low[i]) / atr >= min_exc)
        swept_up = (high[i] > hh) and (c < hh) and ((high[i] - hh) / atr >= min_exc)

        state = 0
        if swept_dn and not swept_up:
            if clv >= 0.48 and ofi_i >= -0.60 and ofi_i >= ofi_prev - 0.15:
                state = 1
        elif swept_up and not swept_dn:
            if clv <= 0.52 and ofi_i <= 0.60 and ofi_i <= ofi_prev + 0.15:
                state = -1
        elif swept_dn and swept_up:
            if clv >= 0.58:
                state = 1
            elif clv <= 0.42:
                state = -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig


@njit
def _hf_hawkes_momentum_kernel(
    close: np.ndarray,
    ema20: np.ndarray,
    ema60: np.ndarray,
    hawkes_pos: np.ndarray,
    hawkes_neg: np.ndarray,
    hawkes_net: np.ndarray,
    threshold: float,
    warmup: int,
) -> np.ndarray:
    """(3) Self-exciting Hawkes directional jump-clustering with EMA trend confirmation."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    th = threshold if threshold > 0.2 else 0.2
    start = warmup if warmup > 60 else 60
    net_th = 0.85 * th
    lam_th = 0.95 * th
    prev_state = 0

    for i in range(start, n):
        e20 = ema20[i]
        e60 = ema60[i]
        c = close[i]
        if e20 <= 0.0 or e60 <= 0.0:
            prev_state = 0
            continue

        hn = hawkes_net[i]
        state = 0
        if hn >= net_th and hawkes_pos[i] >= lam_th and e20 > e60 and c > e20:
            state = 1
        elif hn <= -net_th and hawkes_neg[i] >= lam_th and e20 < e60 and c < e20:
            state = -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig


@njit
def _hf_kalman_ou_kernel(
    kf_vel_z: np.ndarray,
    ou_z: np.ndarray,
    ou_half_life: np.ndarray,
    threshold: float,
    warmup: int,
) -> np.ndarray:
    """(4) 2D Kalman velocity-aligned pullbacks gated by OU half-life in [3, 28] bars."""
    n = len(kf_vel_z)
    sig = np.zeros(n, dtype=np.int8)
    th = threshold if threshold > 0.2 else 0.2
    start = warmup if warmup > 50 else 50
    z_th = 1.05 * th
    v_th = 0.08 * th
    prev_state = 0

    for i in range(start, n):
        hl = ou_half_life[i]
        if hl < 3.0 or hl > 28.0:
            prev_state = 0
            continue

        vz = kf_vel_z[i]
        oz = ou_z[i]
        state = 0
        if vz >= v_th and oz <= -z_th:
            state = 1
        elif vz <= -v_th and oz >= z_th:
            state = -1

        if state != 0 and state != prev_state:
            sig[i] = state
        prev_state = state

    return sig


@njit
def _hybrid_tsmom_mm_filter_kernel(
    tsmom_comp: np.ndarray,
    tsmom_t2: np.ndarray,
    tsmom_t3: np.ndarray,
    vpin_toxicity_z: np.ndarray,
    ofi_z: np.ndarray,
    as_disp_atr: np.ndarray,
    threshold: float,
    warmup: int,
) -> np.ndarray:
    """(5) #1 Champion TSMOM(16/64/192) filtered by adverse VPIN/OFI & timed on MM skew."""
    n = len(tsmom_comp)
    sig = np.zeros(n, dtype=np.int8)
    th = threshold if threshold > 0.2 else 0.2
    score_th = 0.40 * th
    if score_th < 0.20:
        score_th = 0.20
    start = warmup if warmup > 192 else 192
    prev_entered = 0

    for i in range(start, n):
        comp = tsmom_comp[i]
        t2 = tsmom_t2[i]
        t3 = tsmom_t3[i]
        mom_dir = 0
        if comp > score_th and t2 > 0.15 and t3 > 0.0:
            mom_dir = 1
        elif comp < -score_th and t2 < -0.15 and t3 < 0.0:
            mom_dir = -1

        if mom_dir == 0:
            prev_entered = 0
            continue

        if mom_dir == prev_entered:
            continue

        vpin = vpin_toxicity_z[i]
        ofi = ofi_z[i]
        disp = as_disp_atr[i]
        if mom_dir == 1:
            adverse_tox = (vpin >= 1.75 and ofi <= -1.25) or (ofi <= -2.0)
            skew_ok = disp >= -0.35
            if (not adverse_tox) and skew_ok:
                sig[i] = 1
                prev_entered = 1
        else:
            adverse_tox = (vpin >= 1.75 and ofi >= 1.25) or (ofi >= 2.0)
            skew_ok = disp <= 0.35
            if (not adverse_tox) and skew_ok:
                sig[i] = -1
                prev_entered = -1

    return sig


@njit
def _hybrid_trend_hawkes_boost_kernel(
    close: np.ndarray,
    ema12: np.ndarray,
    ema48: np.ndarray,
    tenkan: np.ndarray,
    kijun: np.ndarray,
    span_a: np.ndarray,
    span_b: np.ndarray,
    hawkes_net: np.ndarray,
    vol_ratio: np.ndarray,
    threshold: float,
    warmup: int,
) -> np.ndarray:
    """(6) EMA(12/48) + causal Ichimoku trend gated by Hawkes intensity & calm vol regime."""
    n = len(close)
    sig = np.zeros(n, dtype=np.int8)
    th = threshold if threshold > 0.2 else 0.2
    start = warmup if warmup > 80 else 80
    h_th = 0.30 * th
    prev_entered = 0

    for i in range(start, n):
        e12 = ema12[i]
        e48 = ema48[i]
        tk = tenkan[i]
        kj = kijun[i]
        sa = span_a[i]
        sb = span_b[i]
        if e12 <= 0.0 or e48 <= 0.0 or tk <= 0.0 or kj <= 0.0 or sa <= 0.0 or sb <= 0.0:
            prev_entered = 0
            continue

        c = close[i]
        cloud_top = sa if sa > sb else sb
        cloud_bot = sa if sa < sb else sb
        trend_dir = 0
        if e12 > e48 and c > cloud_top and tk >= kj:
            trend_dir = 1
        elif e12 < e48 and c < cloud_bot and tk <= kj:
            trend_dir = -1

        if trend_dir == 0:
            prev_entered = 0
            continue
        if trend_dir == prev_entered:
            continue

        vr = vol_ratio[i]
        vol_ok = 0.65 <= vr <= 1.75
        if not vol_ok:
            continue

        hn = hawkes_net[i]
        if trend_dir == 1 and hn >= h_th:
            sig[i] = 1
            prev_entered = 1
        elif trend_dir == -1 and hn <= -h_th:
            sig[i] = -1
            prev_entered = -1

    return sig


# ---------------------------------------------------------------------------
# Public Alpha Dispatcher
# ---------------------------------------------------------------------------

def compute_phase14_mm_alpha(
    bars: BarData,
    family: str,
    threshold: float = 1.0,
    cached_feats: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute any Phase 14 causal MM/HF alpha returning `int8` array in `{-1, 0, +1}`."""
    if family not in PHASE14_MM_FAMILIES:
        raise ValueError(
            f"Unknown Phase 14 MM family: {family!r}. Available: {PHASE14_MM_FAMILIES}"
        )
    n = len(bars)
    if n == 0:
        return np.zeros(0, dtype=np.int8)

    f = cached_feats if cached_feats is not None else compute_institutional_mm_features(bars)
    th = float(threshold) if math.isfinite(float(threshold)) else 1.0
    w = int(DEFAULT_WARMUP)

    if family == "mm_avellaneda_stoikov_inventory_skew":
        sig = _mm_avellaneda_stoikov_kernel(
            f["high"], f["low"], f["close"], f["log_ret"], f["ret_sigma32"],
            f["atr14"], f["dealer_q_z"], f["as_disp_atr"], f["vpin_toxicity_z"], th, w,
        )
    elif family == "mm_ofi_liquidity_vacuum_snipe":
        sig = _mm_ofi_liquidity_vacuum_kernel(
            f["high"], f["low"], f["close"], f["atr14"], f["hh16"], f["ll16"],
            f["ofi_z"], f["vacuum_thinning_z"], th, w,
        )
    elif family == "hf_hawkes_self_exciting_momentum":
        sig = _hf_hawkes_momentum_kernel(
            f["close"], f["ema20"], f["ema60"],
            f["hawkes_pos"], f["hawkes_neg"], f["hawkes_net"], th, w,
        )
    elif family == "hf_kalman_ou_stat_arb_spread":
        sig = _hf_kalman_ou_kernel(
            f["kf_vel_z"], f["ou_z"], f["ou_half_life"], th, w,
        )
    elif family == "hybrid_champion_tsmom_mm_filter":
        sig = _hybrid_tsmom_mm_filter_kernel(
            f["tsmom_comp"], f["tsmom_t2"], f["tsmom_t3"],
            f["vpin_toxicity_z"], f["ofi_z"], f["as_disp_atr"], th, w,
        )
    else:  # hybrid_champion_trend_hawkes_boost
        sig = _hybrid_trend_hawkes_boost_kernel(
            f["close"], f["ema12"], f["ema48"], f["tenkan"], f["kijun"],
            f["span_a"], f["span_b"], f["hawkes_net"], f["vol_ratio"], th, w,
        )

    wm = min(max(w, 0), n)
    if wm > 0:
        sig[:wm] = 0
    return np.ascontiguousarray(sig, dtype=np.int8)
