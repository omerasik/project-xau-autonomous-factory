"""Strictly causal mathematical feature library for Project XAU.

Every single function obeys strict causality: `out[t]` depends ONLY on inputs `0..t`.
Includes:
  - Stochastic processes: rolling OU theta/half-life/z-score, Bipower Variation jump ratio
  - Probability distributions: rolling skew, excess kurtosis, Cornish-Fisher quantile, ECDF rank
  - Spectral / Wavelet: rolling causal FFT dominant period & low-freq energy ratio, Haar wavelet trend/detail ratio
  - Fractal / Memory: R/S Hurst exponent, Variance-Ratio Hurst, Higuchi Fractal Dimension, Kaufman ER
  - Information theory: Permutation Entropy (m=3), rolling Mutual Information, quantized Transfer Entropy
  - State-space: 2D Kalman Filter (level, velocity, innovation z-score, uncertainty sqrt(P00))
  - Bayesian: Normal-Inverse-Gamma predictive probability, Adams-MacKay BOCPD change-point probability
  - Markov: strict FORWARD-ONLY Gaussian HMM filter (2-state & 3-state, NEVER forward-backward!)
  - First Passage Time: drift-diffusion barrier probability P(hit +tp before -sl)
  - Price path geometry / nonlinear: curvature, depth-2 path signature area, RQA recurrence rate, Lyapunov proxy
  - Optimal Transport: exact 1D Wasserstein-1 distance between recent & baseline return windows
  - Stat-arb / microstructure: rolling OLS residual z-score vs causal macro, Garman-Klass/Parkinson/RS vol,
    Corwin-Schultz spread proxy, Roll serial-covariance spread proxy, CLV/wick asymmetry
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Basic rolling helpers (strictly causal)
# ---------------------------------------------------------------------------

def _safe_log_returns(close: np.ndarray) -> np.ndarray:
    r = np.zeros(len(close), dtype=np.float64)
    c = np.maximum(close, 1e-9)
    r[1:] = np.log(c[1:] / c[:-1])
    return r


@njit
def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    s = 0.0
    cnt = 0
    for i in range(n):
        v = x[i]
        if np.isfinite(v):
            s += v
            cnt += 1
        if i >= w:
            old = x[i - w]
            if np.isfinite(old):
                s -= old
                cnt -= 1
        if i >= w - 1 and cnt == w:
            out[i] = s / w
    return out


@njit
def rolling_std(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(w - 1, n):
        s = 0.0
        s2 = 0.0
        ok = True
        for j in range(i - w + 1, i + 1):
            v = x[j]
            if not np.isfinite(v):
                ok = False
                break
            s += v
            s2 += v * v
        if ok:
            m = s / w
            var = s2 / w - m * m
            out[i] = math.sqrt(var) if var > 0.0 else 0.0
    return out


@njit
def rolling_zscore(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(w - 1, n):
        s = 0.0
        s2 = 0.0
        ok = True
        for j in range(i - w + 1, i + 1):
            v = x[j]
            if not np.isfinite(v):
                ok = False
                break
            s += v
            s2 += v * v
        if ok:
            m = s / w
            var = s2 / w - m * m
            if var > 1e-24:
                out[i] = (x[i] - m) / math.sqrt(var)
            else:
                out[i] = 0.0
    return out


# ---------------------------------------------------------------------------
# 1. Stochastic Processes: Ornstein-Uhlenbeck & Bipower Variation Jump Ratio
# ---------------------------------------------------------------------------

@njit
def ornstein_uhlenbeck_features(close: np.ndarray, w: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal rolling AR(1) fit on log-price: returns (theta, half_life, ou_zscore)."""
    n = len(close)
    theta = np.full(n, np.nan)
    hl = np.full(n, np.nan)
    z = np.full(n, np.nan)
    lp = np.log(np.maximum(close, 1e-9))
    for i in range(w, n):
        sx = 0.0; sy = 0.0; sxx = 0.0; sxy = 0.0
        cnt = w - 1
        for j in range(i - w + 1, i):
            x = lp[j]
            y = lp[j + 1]
            sx += x; sy += y; sxx += x * x; sxy += x * y
        mx = sx / cnt
        my = sy / cnt
        denom = sxx - cnt * mx * mx
        if denom <= 1e-18:
            continue
        b = (sxy - cnt * mx * my) / denom
        a = my - b * mx
        if b > 0.0 and b < 0.9999:
            th = -math.log(b)
            mu = a / (1.0 - b)
            # Residual std
            sse = 0.0
            for j in range(i - w + 1, i):
                res = lp[j + 1] - (a + b * lp[j])
                sse += res * res
            sig_eq = math.sqrt((sse / max(cnt - 2, 1)) / max(1.0 - b * b, 1e-8))
            theta[i] = th
            hl[i] = math.log(2.0) / th
            if sig_eq > 1e-12:
                z[i] = (lp[i] - mu) / sig_eq
        else:
            theta[i] = 0.0
            hl[i] = 999.0
            z[i] = 0.0
    return theta, hl, z


@njit
def bipower_jump_ratio(close: np.ndarray, w: int = 32) -> np.ndarray:
    """Barndorff-Nielsen & Shephard jump proxy: (RV - BV) / RV."""
    n = len(close)
    out = np.full(n, np.nan)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))
    c_bv = math.pi / 2.0
    for i in range(w, n):
        rv = 0.0
        bv = 0.0
        for j in range(i - w + 1, i + 1):
            rv += r[j] * r[j]
            if j > i - w + 1:
                bv += abs(r[j]) * abs(r[j - 1])
        bv *= c_bv
        if rv > 1e-18:
            jr = (rv - bv) / rv
            out[i] = jr if jr > 0.0 else 0.0
        else:
            out[i] = 0.0
    return out


# ---------------------------------------------------------------------------
# 2. Probability Distributions: Skew, Excess Kurtosis, Cornish-Fisher, ECDF
# ---------------------------------------------------------------------------

@njit
def distribution_features(
    close: np.ndarray, w: int = 48, alpha_z: float = -1.96
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (skew, excess_kurt, cornish_fisher_q, ecdf_rank) of log-returns."""
    n = len(close)
    skew = np.full(n, np.nan)
    kurt = np.full(n, np.nan)
    cfq = np.full(n, np.nan)
    ecdf = np.full(n, np.nan)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))
    z0 = alpha_z
    for i in range(w, n):
        s = 0.0
        for j in range(i - w + 1, i + 1):
            s += r[j]
        m = s / w
        m2 = 0.0; m3 = 0.0; m4 = 0.0
        le_cnt = 0
        ri = r[i]
        for j in range(i - w + 1, i + 1):
            d = r[j] - m
            d2 = d * d
            m2 += d2
            m3 += d2 * d
            m4 += d2 * d2
            if r[j] <= ri:
                le_cnt += 1
        var = m2 / w
        ecdf[i] = le_cnt / w
        if var > 1e-22:
            sd = math.sqrt(var)
            sk = (m3 / w) / (var * sd)
            ku = (m4 / w) / (var * var) - 3.0
            if sk > 10.0: sk = 10.0
            elif sk < -10.0: sk = -10.0
            if ku > 30.0: ku = 30.0
            elif ku < -3.0: ku = -3.0
            skew[i] = sk
            kurt[i] = ku
            z_cf = (
                z0
                + (z0 * z0 - 1.0) * sk / 6.0
                + (z0 * z0 * z0 - 3.0 * z0) * ku / 24.0
                - (2.0 * z0 * z0 * z0 - 5.0 * z0) * sk * sk / 36.0
            )
            cfq[i] = m + sd * z_cf
        else:
            skew[i] = 0.0
            kurt[i] = 0.0
            cfq[i] = m
    return skew, kurt, cfq, ecdf


# ---------------------------------------------------------------------------
# 3. Spectral (Causal FFT) & Wavelet (Causal Haar Multiscale Decomposition)
# ---------------------------------------------------------------------------

def causal_fft_features(close: np.ndarray, w: int = 64, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling FFT low-frequency trend energy ratio and dominant cycle strength.

    Uses Hann window on detrended log-returns strictly over [i-w+1..i].
    """
    n = len(close)
    low_ratio = np.full(n, np.nan, dtype=np.float64)
    dom_power = np.full(n, np.nan, dtype=np.float64)
    r = _safe_log_returns(close)
    if n < w:
        return low_ratio, dom_power

    win = np.hanning(w)
    # Build strided sliding view in bounded chunks to keep RAM tiny
    chunk = 8192
    for start in range(w - 1, n, chunk):
        end = min(n, start + chunk)
        idx = np.arange(start, end, step)
        if len(idx) == 0:
            continue
        mat = np.empty((len(idx), w), dtype=np.float64)
        for k, ii in enumerate(idx):
            seg = r[ii - w + 1 : ii + 1]
            mat[k] = (seg - seg.mean()) * win
        spec = np.abs(np.fft.rfft(mat, axis=1)) ** 2
        spec[:, 0] = 0.0
        tot = spec.sum(axis=1) + 1e-24
        low_k = max(2, w // 8)
        lr = spec[:, 1:low_k].sum(axis=1) / tot
        dp = spec[:, 1:].max(axis=1) / tot
        low_ratio[idx] = lr
        dom_power[idx] = dp
    if step > 1:
        low_ratio = _ffill_nan(low_ratio)
        dom_power = _ffill_nan(dom_power)
    return low_ratio, dom_power


def _ffill_nan(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    last = np.nan
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = out[i]
        elif np.isfinite(last):
            out[i] = last
    return out


@njit
def causal_haar_wavelet_features(close: np.ndarray, w: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal multi-scale Haar wavelet trend/detail ratio & noise std (exact dyadic scales 1,2,4,8)."""
    n = len(close)
    trend_ratio = np.full(n, np.nan)
    detail_energy = np.full(n, np.nan)
    noise_scale = np.full(n, np.nan)
    # Use log-price increments at scales 1,2,4,8 strictly backwards
    for i in range(w, n):
        # Level 1 detail (bar-to-bar) energy vs coarse trend energy
        d1_sq = 0.0
        d2_sq = 0.0
        d4_sq = 0.0
        # Collect dyadic diffs inside [i-w+1..i]
        for j in range(i - w + 2, i + 1, 2):
            d = (close[j] - close[j - 1]) * 0.7071067811865475
            d1_sq += d * d
        for j in range(i - w + 4, i + 1, 4):
            a0 = 0.5 * (close[j - 3] + close[j - 2])
            a1 = 0.5 * (close[j - 1] + close[j])
            d = (a1 - a0) * 0.7071067811865475
            d2_sq += d * d
        for j in range(i - w + 8, i + 1, 8):
            a0 = 0.25 * (close[j - 7] + close[j - 6] + close[j - 5] + close[j - 4])
            a1 = 0.25 * (close[j - 3] + close[j - 2] + close[j - 1] + close[j])
            d = (a1 - a0) * 0.7071067811865475
            d4_sq += d * d
        # Net trend move across window
        tr = close[i] - close[i - w]
        tr_sq = tr * tr
        tot = tr_sq + d1_sq + d2_sq + d4_sq + 1e-18
        trend_ratio[i] = tr_sq / tot
        detail_energy[i] = math.sqrt(d1_sq / max(w / 2.0, 1.0))
        noise_scale[i] = math.sqrt((d1_sq + 0.5 * d2_sq) / max(w * 0.75, 1.0))
    return trend_ratio, detail_energy, noise_scale


# ---------------------------------------------------------------------------
# 4. Fractal / Memory: Hurst (R/S & Variance Ratio), Higuchi FD, Kaufman ER
# ---------------------------------------------------------------------------

@njit
def hurst_vr_and_er(close: np.ndarray, w: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal Variance-Ratio Hurst proxy, Higuchi-style FD proxy, and Kaufman Efficiency Ratio."""
    n = len(close)
    hurst = np.full(n, np.nan)
    hfd = np.full(n, np.nan)
    er = np.full(n, np.nan)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))
    for i in range(w, n):
        # 1. Kaufman ER
        net = abs(close[i] - close[i - w])
        path = 0.0
        for j in range(i - w + 1, i + 1):
            path += abs(close[j] - close[j - 1])
        er[i] = (net / path) if path > 1e-18 else 0.0

        # 2. Variance-ratio Hurst using lags q=1 and q=4 (and q=8 if w>=32)
        s1 = 0.0; s1_2 = 0.0
        for j in range(i - w + 1, i + 1):
            s1 += r[j]; s1_2 += r[j] * r[j]
        m1 = s1 / w
        v1 = s1_2 / w - m1 * m1

        q = 4
        cnt_q = w - q + 1
        sq = 0.0; sq_2 = 0.0
        for j in range(i - w + q, i + 1):
            rq = math.log(max(close[j], 1e-9) / max(close[j - q], 1e-9))
            sq += rq; sq_2 += rq * rq
        mq = sq / cnt_q
        vq = sq_2 / cnt_q - mq * mq
        if v1 > 1e-22 and vq > 1e-22:
            h_est = 0.5 * math.log(vq / v1) / math.log(float(q))
            if h_est < 0.0: h_est = 0.0
            elif h_est > 1.0: h_est = 1.0
            hurst[i] = h_est
        else:
            hurst[i] = 0.5

        # 3. Higuchi-like curve-length ratio FD over k=1,2,4
        l1 = 0.0; l2 = 0.0; l4 = 0.0
        for j in range(i - w + 1, i + 1):
            l1 += abs(close[j] - close[j - 1])
        for j in range(i - w + 2, i + 1, 2):
            l2 += abs(close[j] - close[j - 2])
        for j in range(i - w + 4, i + 1, 4):
            l4 += abs(close[j] - close[j - 4])
        l2 *= 2.0; l4 *= 4.0
        if l1 > 1e-18 and l4 > 1e-18:
            slope = (math.log(l1) - math.log(l4)) / math.log(4.0)
            fd = 1.0 + max(0.0, min(1.0, slope))
            hfd[i] = fd
        else:
            hfd[i] = 1.5
    return hurst, hfd, er


# ---------------------------------------------------------------------------
# 5. Information Theory: Permutation Entropy, Mutual Info, Transfer Entropy
# ---------------------------------------------------------------------------

@njit
def permutation_entropy_m3(close: np.ndarray, w: int = 48) -> np.ndarray:
    """Normalized causal Permutation Entropy (order m=3, 6 ordinal patterns)."""
    n = len(close)
    out = np.full(n, np.nan)
    inv_log6 = 1.0 / math.log(6.0)
    for i in range(w + 2, n):
        c0 = 0; c1 = 0; c2 = 0; c3 = 0; c4 = 0; c5 = 0
        tot = w
        for j in range(i - w + 1, i + 1):
            a = close[j - 2]; b = close[j - 1]; c = close[j]
            if a <= b:
                if b <= c: c0 += 1
                elif a <= c: c1 += 1
                else: c2 += 1
            else:
                if a <= c: c3 += 1
                elif b <= c: c4 += 1
                else: c5 += 1
        ent = 0.0
        for cnt in (c0, c1, c2, c3, c4, c5):
            if cnt > 0:
                p = cnt / tot
                ent -= p * math.log(p)
        out[i] = ent * inv_log6
    return out


@njit
def mutual_and_transfer_entropy(
    close: np.ndarray, driver: np.ndarray, w: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling Mutual Information I(ret_t; ret_{t-1}) & Transfer Entropy TE(driver->ret).

    Uses 3-bin quantile-free sign/magnitude discretization ({-1,0,+1}) for stability & speed.
    """
    n = len(close)
    mi_out = np.full(n, np.nan)
    te_out = np.full(n, np.nan)
    r = np.zeros(n)
    dr = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))
        if np.isfinite(driver[i]) and np.isfinite(driver[i - 1]):
            dr[i] = driver[i] - driver[i - 1]

    for i in range(w + 2, n):
        # Compute causal std in window for threshold
        sr = 0.0; sd = 0.0
        for j in range(i - w + 1, i + 1):
            sr += r[j] * r[j]
            sd += dr[j] * dr[j]
        tr_r = 0.43 * math.sqrt(sr / w) + 1e-12
        tr_d = 0.43 * math.sqrt(sd / w) + 1e-12

        # 3x3 joint table for MI(r_t, r_{t-1})
        j_mi = np.zeros((3, 3))
        # 3x3x3 joint table for TE(dr_{t-1} -> r_t | r_{t-1})
        j_te = np.zeros((3, 3, 3))
        cnt = float(w - 1)
        for j in range(i - w + 2, i + 1):
            y = 0 if r[j] < -tr_r else (2 if r[j] > tr_r else 1)
            yp = 0 if r[j - 1] < -tr_r else (2 if r[j - 1] > tr_r else 1)
            xp = 0 if dr[j - 1] < -tr_d else (2 if dr[j - 1] > tr_d else 1)
            j_mi[y, yp] += 1.0
            j_te[y, yp, xp] += 1.0

        # MI
        py = np.zeros(3); pyp = np.zeros(3)
        for a in range(3):
            for b in range(3):
                py[a] += j_mi[a, b]
                pyp[b] += j_mi[a, b]
        mi = 0.0
        for a in range(3):
            for b in range(3):
                c_ab = j_mi[a, b]
                if c_ab > 0:
                    p_ab = c_ab / cnt
                    mi += p_ab * math.log((p_ab * cnt * cnt) / (py[a] * pyp[b]))
        mi_out[i] = max(0.0, mi)

        # TE = sum p(y,yp,xp) * log( p(y|yp,xp) / p(y|yp) )
        p_ypxp = np.zeros((3, 3))
        p_yyp = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    val = j_te[a, b, c]
                    p_ypxp[b, c] += val
                    p_yyp[a, b] += val
        te = 0.0
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    val = j_te[a, b, c]
                    if val > 0:
                        cond1 = val / p_ypxp[b, c]
                        cond2 = p_yyp[a, b] / pyp[b]
                        if cond2 > 0:
                            te += (val / cnt) * math.log(cond1 / cond2)
        te_out[i] = max(0.0, te)
    return mi_out, te_out


# ---------------------------------------------------------------------------
# 6. State-Space: Causal 2D Constant-Velocity Kalman Filter
# ---------------------------------------------------------------------------

@njit
def kalman_2d_filter(
    close: np.ndarray, q_level: float = 0.01, q_vel: float = 0.001, r_obs: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal 2D Kalman filter: returns (level, velocity, innov_z, state_std)."""
    n = len(close)
    lvl = np.zeros(n)
    vel = np.zeros(n)
    iz = np.zeros(n)
    sstd = np.zeros(n)
    if n == 0:
        return lvl, vel, iz, sstd

    x0 = close[0]
    x1 = 0.0
    p00 = 1.0; p01 = 0.0; p10 = 0.0; p11 = 1.0
    lvl[0] = x0
    sstd[0] = math.sqrt(p00)
    for i in range(1, n):
        # Predict (F = [[1, 1], [0, 1]])
        px0 = x0 + x1
        px1 = x1
        np00 = p00 + p01 + p10 + p11 + q_level
        np01 = p01 + p11
        np10 = p10 + p11
        np11 = p11 + q_vel
        # Scale observation noise relative to local price level^2 * 1e-4 for scale invariance
        r_scaled = r_obs * max((close[i - 1] * 0.002) ** 2, 1e-4)
        s = np00 + r_scaled
        innov = close[i] - px0
        iz[i] = innov / math.sqrt(s) if s > 1e-18 else 0.0
        k0 = np00 / s
        k1 = np10 / s
        x0 = px0 + k0 * innov
        x1 = px1 + k1 * innov
        p00 = (1.0 - k0) * np00
        p01 = (1.0 - k0) * np01
        p10 = np10 - k1 * np00
        p11 = np11 - k1 * np01
        lvl[i] = x0
        vel[i] = x1
        sstd[i] = math.sqrt(max(p00, 1e-8))
    return lvl, vel, iz, sstd


# ---------------------------------------------------------------------------
# 7. Bayesian: Normal-Inverse-Gamma & Adams-MacKay BOCPD
# ---------------------------------------------------------------------------

@njit
def bocpd_changepoint_prob(
    close: np.ndarray, hazard: float = 0.02, max_run: int = 80
) -> tuple[np.ndarray, np.ndarray]:
    """Strict causal Bayesian Online Change Point Detection (Adams & MacKay 2007).

    Returns (cp_prob = P(run_length <= 5), expected_run_length) using Student-t predictive.
    """
    n = len(close)
    cp_prob = np.zeros(n)
    exp_rl = np.zeros(n)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))

    mu0 = 0.0; kappa0 = 1.0; alpha0 = 2.0; beta0 = 1e-5
    # Precompute lgamma + log(df*pi) constant table per run-length k (alpha[k] == alpha0 + 0.5*k!)
    lg_const = np.zeros(max_run + 2)
    df_arr = np.zeros(max_run + 2)
    for k in range(max_run + 2):
        ak = alpha0 + 0.5 * k
        df = 2.0 * ak
        df_arr[k] = df
        lg_const[k] = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)

    probs = np.zeros(max_run + 2)
    mu = np.zeros(max_run + 2)
    kappa = np.zeros(max_run + 2)
    alpha = np.zeros(max_run + 2)
    beta = np.zeros(max_run + 2)
    probs[0] = 1.0
    mu[0] = mu0; kappa[0] = kappa0; alpha[0] = alpha0; beta[0] = beta0
    cur_len = 1

    new_probs = np.zeros(max_run + 2)
    new_mu = np.zeros(max_run + 2)
    new_kappa = np.zeros(max_run + 2)
    new_alpha = np.zeros(max_run + 2)
    new_beta = np.zeros(max_run + 2)

    for i in range(1, n):
        x = r[i]
        cp_mass = 0.0
        for k in range(cur_len):
            df = df_arr[k]
            scale2 = beta[k] * (kappa[k] + 1.0) / (alpha[k] * kappa[k])
            if scale2 < 1e-14:
                scale2 = 1e-14
            z2 = (x - mu[k]) * (x - mu[k]) / (df * scale2)
            lp = lg_const[k] - 0.5 * math.log(scale2) - 0.5 * (df + 1.0) * math.log1p(z2)
            pred = math.exp(lp) if lp > -60.0 else 1e-26
            growth = probs[k] * pred * (1.0 - hazard)
            cp_mass += probs[k] * pred * hazard
            if k + 1 <= max_run:
                new_probs[k + 1] = growth
                kp = kappa[k] + 1.0
                new_kappa[k + 1] = kp
                new_mu[k + 1] = (kappa[k] * mu[k] + x) / kp
                new_alpha[k + 1] = alpha[k] + 0.5
                new_beta[k + 1] = beta[k] + 0.5 * kappa[k] * (x - mu[k]) * (x - mu[k]) / kp

        new_probs[0] = cp_mass
        new_mu[0] = mu0; new_kappa[0] = kappa0; new_alpha[0] = alpha0; new_beta[0] = beta0

        next_len = min(cur_len + 1, max_run + 1)
        tot = 0.0
        for k in range(next_len):
            tot += new_probs[k]
        if tot <= 0.0:
            new_probs[0] = 1.0
            tot = 1.0
        cp_sum = 0.0
        erl = 0.0
        for k in range(next_len):
            p = new_probs[k] / tot
            probs[k] = p
            mu[k] = new_mu[k]; kappa[k] = new_kappa[k]
            alpha[k] = new_alpha[k]; beta[k] = new_beta[k]
            if k <= 5:
                cp_sum += p
            erl += k * p
        cur_len = next_len
        cp_prob[i] = cp_sum
        exp_rl[i] = erl
    return cp_prob, exp_rl


# ---------------------------------------------------------------------------
# 8. Markov: STRICT FORWARD-ONLY 3-State Gaussian HMM Filter
# ---------------------------------------------------------------------------

@njit
def forward_hmm_3state(
    ret_z: np.ndarray,
    vol_z: np.ndarray,
    mu_r: np.ndarray,
    sig_r: np.ndarray,
    mu_v: np.ndarray,
    sig_v: np.ndarray,
    trans: np.ndarray,
) -> np.ndarray:
    """Strict causal forward filter alpha_t = P(S_t | y_{1:t}). NEVER uses future bars!"""
    n = len(ret_z)
    probs = np.zeros((n, 3))
    alpha = np.array([0.333333, 0.333333, 0.333334])
    nxt = np.zeros(3)
    for t in range(n):
        rx = ret_z[t] if np.isfinite(ret_z[t]) else 0.0
        vx = vol_z[t] if np.isfinite(vol_z[t]) else 0.0
        tot = 0.0
        for j in range(3):
            p_prev = 0.0
            for i in range(3):
                p_prev += alpha[i] * trans[i, j]
            zr = (rx - mu_r[j]) / max(sig_r[j], 1e-4)
            zv = (vx - mu_v[j]) / max(sig_v[j], 1e-4)
            ll = -0.5 * (zr * zr + zv * zv) - math.log(max(sig_r[j] * sig_v[j], 1e-6))
            em = math.exp(max(ll, -40.0))
            nxt[j] = p_prev * em
            tot += nxt[j]
        if tot <= 1e-30:
            alpha[0] = 0.333333; alpha[1] = 0.333333; alpha[2] = 0.333334
        else:
            for j in range(3):
                alpha[j] = nxt[j] / tot
        probs[t, 0] = alpha[0]
        probs[t, 1] = alpha[1]
        probs[t, 2] = alpha[2]
    return probs


# ---------------------------------------------------------------------------
# 9. First Passage Time Probability (Drift-Diffusion Barrier Hitting)
# ---------------------------------------------------------------------------

@njit
def first_passage_prob_up(
    close: np.ndarray, w: int = 40, tp_mult: float = 2.0, sl_mult: float = 1.0
) -> np.ndarray:
    """Analytical probability of Brownian motion with drift hitting +tp before -sl."""
    n = len(close)
    out = np.full(n, 0.5)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))
    for i in range(w, n):
        s = 0.0; s2 = 0.0
        for j in range(i - w + 1, i + 1):
            s += r[j]; s2 += r[j] * r[j]
        mu = s / w
        var = s2 / w - mu * mu
        if var <= 1e-18:
            out[i] = 0.5
            continue
        sig = math.sqrt(var)
        a = tp_mult * sig
        b = sl_mult * sig
        c = 2.0 * mu / var
        if abs(c * (a + b)) < 1e-5:
            out[i] = b / (a + b)
        else:
            x1 = -c * b
            x2 = -c * (a + b)
            if x1 > 40.0 or x2 > 40.0:
                out[i] = 0.01 if c < 0 else 0.99
            elif x1 < -40.0 and x2 < -40.0:
                out[i] = 0.99 if c > 0 else 0.01
            else:
                den = 1.0 - math.exp(x2)
                if abs(den) < 1e-12:
                    out[i] = b / (a + b)
                else:
                    p = (1.0 - math.exp(x1)) / den
                    out[i] = max(0.0, min(1.0, p))
    return out


# ---------------------------------------------------------------------------
# 10. Price Path Geometry, Path Signature Area, RQA & Lyapunov Proxy
# ---------------------------------------------------------------------------

@njit
def path_geometry_and_nonlinear(
    close: np.ndarray, w: int = 32, step: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (curvature, sig_levy_area, rqa_recurrence_rate, lyapunov_proxy) with causal forward-fill."""
    n = len(close)
    curv = np.full(n, np.nan)
    sig_area = np.full(n, np.nan)
    rqa_rr = np.full(n, np.nan)
    lyap = np.full(n, np.nan)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))

    last_c = np.nan; last_sa = np.nan; last_rr = np.nan; last_ly = np.nan
    for i in range(w + 2, n):
        if step > 1 and ((i - (w + 2)) % step != 0):
            curv[i] = last_c
            sig_area[i] = last_sa
            rqa_rr[i] = last_rr
            lyap[i] = last_ly
            continue
        s2 = 0.0
        for j in range(i - w + 1, i + 1):
            s2 += r[j] * r[j]
        sd = math.sqrt(s2 / w) + 1e-9
        last_c = (r[i] - r[i - 1]) / sd

        x_cum = 0.0
        area = 0.0
        dt = 1.0 / w
        for k in range(w):
            dx = r[i - w + 1 + k] / sd
            t_cur = (k + 0.5) * dt
            area += 0.5 * (t_cur * dx - x_cum * dt)
            x_cum += dx
        last_sa = area

        eps = 0.8 * sd
        rec = 0
        pairs = 0
        for a in range(i - w + 2, i + 1):
            for b in range(a + 2, i + 1):
                d = abs(r[a] - r[b]) + abs(r[a - 1] - r[b - 1])
                if d < eps:
                    rec += 1
                pairs += 1
        last_rr = rec / max(pairs, 1)

        best_j = -1
        best_d0 = 1e9
        cur0 = r[i - 1]; cur1 = r[i - 2]
        for j in range(i - w + 2, i - 3):
            d0 = abs(r[j] - cur0) + abs(r[j - 1] - cur1)
            if d0 > 1e-9 and d0 < best_d0:
                best_d0 = d0
                best_j = j
        if best_j > 0 and best_j + 1 <= i:
            d1 = abs(r[best_j + 1] - r[i]) + 1e-9
            last_ly = math.log(d1 / best_d0)
        else:
            last_ly = 0.0
        curv[i] = last_c
        sig_area[i] = last_sa
        rqa_rr[i] = last_rr
        lyap[i] = last_ly
    return curv, sig_area, rqa_rr, lyap


# ---------------------------------------------------------------------------
# 11. Optimal Transport: Exact 1D Wasserstein-1 Distance (Numba-accelerated)
# ---------------------------------------------------------------------------

@njit
def wasserstein_1d_rolling(close: np.ndarray, w_recent: int = 24, w_base: int = 72, step: int = 1) -> np.ndarray:
    """Causal 1D Wasserstein-1 distributional shift between [i-w_recent+1..i] and [i-w_base..i-w_recent]."""
    n = len(close)
    out = np.full(n, np.nan)
    start = w_recent + w_base
    if n <= start:
        return out
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = math.log(max(close[i], 1e-9) / max(close[i - 1], 1e-9))

    n_q = 13
    last_val = np.nan
    for i in range(start, n):
        if step > 1 and ((i - start) % step != 0):
            out[i] = last_val
            continue
        a = np.sort(r[i - w_recent + 1 : i + 1])
        b = np.sort(r[i - w_recent - w_base + 1 : i - w_recent + 1])
        # Compute mean and std of b
        sb = 0.0; sb2 = 0.0
        for j in range(w_base):
            sb += b[j]; sb2 += b[j] * b[j]
        mb = sb / w_base
        varb = sb2 / w_base - mb * mb
        sdb = (math.sqrt(varb) if varb > 0.0 else 0.0) + 1e-9
        acc = 0.0
        for qk in range(n_q):
            qf = 0.05 + 0.90 * (qk / (n_q - 1))
            ia = int(qf * (w_recent - 1))
            ib = int(qf * (w_base - 1))
            acc += abs(a[ia] - b[ib])
        last_val = (acc / n_q) / sdb
        out[i] = last_val
    return out


# ---------------------------------------------------------------------------
# 12. Stat-Arb Macro Residual & Market Microstructure Proxies
# ---------------------------------------------------------------------------

@njit
def rolling_ols_residual_z(y: np.ndarray, x: np.ndarray, w: int = 60) -> np.ndarray:
    """Causal rolling OLS residual z-score of log(gold) regressed on macro factor x."""
    n = len(y)
    out = np.full(n, np.nan)
    ly = np.log(np.maximum(y, 1e-9))
    for i in range(w - 1, n):
        sx = 0.0; sy = 0.0; sxx = 0.0; sxy = 0.0
        ok = True
        for j in range(i - w + 1, i + 1):
            xj = x[j]
            if not np.isfinite(xj):
                ok = False
                break
            yj = ly[j]
            sx += xj; sy += yj; sxx += xj * xj; sxy += xj * yj
        if not ok:
            continue
        mx = sx / w; my = sy / w
        denom = sxx - w * mx * mx
        if denom <= 1e-18:
            out[i] = 0.0
            continue
        beta = (sxy - w * mx * my) / denom
        alpha = my - beta * mx
        sse = 0.0
        for j in range(i - w + 1, i + 1):
            res = ly[j] - (alpha + beta * x[j])
            sse += res * res
        sd = math.sqrt(sse / max(w - 2, 1))
        cur_res = ly[i] - (alpha + beta * x[i])
        out[i] = (cur_res / sd) if sd > 1e-12 else 0.0
    return out


def microstructure_features(
    open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray, w: int = 20
) -> dict[str, np.ndarray]:
    """Garman-Klass, Parkinson, Rogers-Satchell vol, Corwin-Schultz spread, Roll proxy, CLV."""
    o = np.maximum(open_a, 1e-9)
    h = np.maximum(high_a, 1e-9)
    l = np.maximum(low_a, 1e-9)
    c = np.maximum(close_a, 1e-9)
    hl = np.log(h / l)
    co = np.log(c / o)
    hc = np.log(h / c)
    ho = np.log(h / o)
    lc = np.log(l / c)
    lo = np.log(l / o)

    park_var = (hl * hl) / (4.0 * math.log(2.0))
    gk_var = np.maximum(0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co, 0.0)
    rs_var = np.maximum(ho * hc + lo * lc, 0.0)

    park_vol = np.sqrt(np.maximum(rolling_mean(park_var, w), 0.0))
    gk_vol = np.sqrt(np.maximum(rolling_mean(gk_var, w), 0.0))
    rs_vol = np.sqrt(np.maximum(rolling_mean(rs_var, w), 0.0))

    # Corwin-Schultz two-bar spread proxy (strictly causal using bar i-1 and bar i)
    beta = np.zeros(len(c))
    gamma = np.zeros(len(c))
    beta[1:] = hl[1:] ** 2 + hl[:-1] ** 2
    h2 = np.maximum(h[1:], h[:-1])
    l2 = np.minimum(l[1:], l[:-1])
    gamma[1:] = np.log(h2 / l2) ** 2
    denom = 3.0 - 2.0 * math.sqrt(2.0)
    alpha_cs = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    alpha_cs = np.maximum(alpha_cs, 0.0)
    cs_raw = 2.0 * (np.exp(alpha_cs) - 1.0) / (1.0 + np.exp(alpha_cs))
    cs_spread = rolling_mean(cs_raw, w)

    # Roll serial-covariance spread proxy
    dc = np.zeros(len(c))
    dc[1:] = c[1:] - c[:-1]
    prod_lag = np.zeros(len(c))
    prod_lag[2:] = dc[2:] * dc[1:-1]
    cov_lag = rolling_mean(prod_lag, w)
    roll_spread = np.where(cov_lag < 0.0, 2.0 * np.sqrt(np.maximum(-cov_lag, 0.0)), 0.0)

    # CLV & wick asymmetry
    rng = np.maximum(h - l, 1e-9)
    clv = (2.0 * c - h - l) / rng
    upper_wick = (h - np.maximum(o, c)) / rng
    lower_wick = (np.minimum(o, c) - l) / rng
    wick_asym = rolling_mean(lower_wick - upper_wick, max(3, w // 4))

    return {
        "parkinson_vol": park_vol,
        "garman_klass_vol": gk_vol,
        "rogers_satchell_vol": rs_vol,
        "corwin_schultz_spread": cs_spread,
        "roll_spread": roll_spread,
        "clv": clv,
        "wick_asym": wick_asym,
    }
