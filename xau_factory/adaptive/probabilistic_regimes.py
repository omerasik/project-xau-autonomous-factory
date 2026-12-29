"""Strictly causal probabilistic regime simplex, online learner, and crisis throttle.

Canonical 5-regime taxonomy (`PROB_REGIME_NAMES`):
  0: BULL_TREND
  1: BEAR_TREND
  2: SIDEWAYS_RANGE
  3: HIGH_VOLATILITY
  4: LIQUIDITY_CRISIS

STRICT CAUSALITY:
  - `causal_garch11_filter`: uses strictly past returns (`r[:t]`) and either expanding
    warmup (`<= 30` bars) or frozen parameters fit strictly on `r[:train_end_idx]`.
  - `causal_mahalanobis_anomaly_score`: mean and ridge-shrunk covariance estimated
    strictly on `feat_mat[max(0, t - window):t]`.
  - `CausalOnlineRegimeLearner`: prequential `predict_proba` BEFORE `partial_fit`.
  - `compute_probabilistic_regime_simplex`: combines forward-only HMM, BOCPD, causal
    GARCH(1,1), 2D Kalman filter, variance-ratio Hurst, Mahalanobis anomaly, and the
    online learner with zero lookahead.
  - `compute_daily_portfolio_regime_simplex`: day `t` uses strictly lagged sleeve
    returns `mat[0..t-1]` and strictly prior macro publications (`available_ts_ns < day_start_ns`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase4_engine import _build_causal_macro_states
from xau_factory.adaptive.regimes import fit_and_filter_causal_hmm
from xau_factory.data.timeframes import BarData
from xau_factory.features.math_features import (
    bocpd_changepoint_prob,
    hurst_vr_and_er,
    kalman_2d_filter,
    microstructure_features,
    rolling_mean,
    rolling_std,
    rolling_zscore,
)

PROB_REGIME_NAMES: dict[int, str] = {
    0: "BULL_TREND",
    1: "BEAR_TREND",
    2: "SIDEWAYS_RANGE",
    3: "HIGH_VOLATILITY",
    4: "LIQUIDITY_CRISIS",
}

_N_REGIMES = 5
_NS_PER_DAY = 86_400_000_000_000
_MIN_VAR = 1e-16
_MAX_VAR = 1e6
_GARCH_WARMUP = 30
_MAHAL_WARMUP = 15


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_v = np.exp(np.clip(shifted, -60.0, 0.0))
    denom = np.sum(exp_v, axis=-1, keepdims=True)
    k = arr.shape[-1]
    out = np.where(denom > 1e-30, exp_v / np.maximum(denom, 1e-30), 1.0 / max(k, 1))
    return np.ascontiguousarray(out, dtype=np.float64)


def _normalize_simplex_rows(probs: np.ndarray) -> np.ndarray:
    """Clamp to non-negative finite simplex rows summing to 1.0."""
    p = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if p.ndim == 1:
        p = np.maximum(p, 0.0)
        s = float(np.sum(p))
        if s <= 1e-30:
            return np.full(p.shape[0], 1.0 / max(p.shape[0], 1), dtype=np.float64)
        return np.ascontiguousarray(p / s, dtype=np.float64)
    if p.shape[0] == 0:
        return np.zeros(p.shape, dtype=np.float64)
    p = np.maximum(p, 0.0)
    row_sum = np.sum(p, axis=1, keepdims=True)
    k = p.shape[1]
    uniform = np.full(p.shape, 1.0 / max(k, 1), dtype=np.float64)
    out = np.where(row_sum > 1e-30, p / np.maximum(row_sum, 1e-30), uniform)
    return np.ascontiguousarray(out, dtype=np.float64)


def _normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0.0, 1.0] per row."""
    if probs.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    k = probs.shape[1]
    if k <= 1:
        return np.zeros(probs.shape[0], dtype=np.float64)
    safe_p = np.clip(probs, 1e-15, 1.0)
    h = -np.sum(np.where(probs > 0.0, probs * np.log(safe_p), 0.0), axis=1)
    return np.ascontiguousarray(np.clip(h / math.log(k), 0.0, 1.0), dtype=np.float64)


def _crisis_throttle_curve(
    p_crisis: np.ndarray,
    low: float = 0.25,
    high: float = 0.65,
    min_mult: float = 0.0,
) -> np.ndarray:
    """Smoothstep capital preservation multiplier: 1.0 at <= low, min_mult at >= high."""
    if len(p_crisis) == 0:
        return np.zeros(0, dtype=np.float64)
    p = np.nan_to_num(np.asarray(p_crisis, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    span = max(high - low, 1e-9)
    u = np.clip((p - low) / span, 0.0, 1.0)
    smooth = 1.0 - (3.0 * u * u - 2.0 * u * u * u)
    mult = min_mult + (1.0 - min_mult) * smooth
    return np.ascontiguousarray(np.clip(mult, 0.0, 1.0), dtype=np.float64)


def causal_garch11_filter(
    returns: np.ndarray,
    train_end_idx: int | None = None,
    omega: float | None = None,
    alpha: float = 0.09,
    beta: float = 0.89,
) -> dict[str, np.ndarray]:
    """Strictly causal GARCH(1,1) conditional volatility filter.

    Uses strictly lagged returns `r[t-1]` for `sigma2[t]`. Never inspects future bars:
    - If `train_end_idx is None` or `< 30`: causal expanding second moment up to warmup 30,
      freezing `omega = (1 - alpha - beta) * sigma2_init` once warmup completes (unless `omega`
      is explicitly passed).
    - If `train_end_idx >= 30`: baseline unconditional variance is fit strictly on
      `returns[:train_end_idx]`.
    """
    r = np.nan_to_num(
        np.asarray(returns, dtype=np.float64).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    n = len(r)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {"cond_vol": empty, "innov_z": empty.copy(), "vol_of_vol_z": empty.copy()}

    a = max(float(alpha), 0.0)
    b = max(float(beta), 0.0)
    if a + b >= 0.999:
        scale = 0.998 / (a + b)
        a *= scale
        b *= scale
    gap = max(1.0 - a - b, 1e-3)

    sigma2 = np.empty(n, dtype=np.float64)
    has_fixed_omega = omega is not None
    omega_user = max(float(omega), 0.0) if has_fixed_omega else 0.0

    if train_end_idx is not None and int(train_end_idx) >= _GARCH_WARMUP:
        fit_end = min(int(train_end_idx), n)
        raw_var = float(np.var(r[:fit_end])) if fit_end > 1 else r[0] * r[0]
        sigma2_init = float(np.clip(raw_var, _MIN_VAR, _MAX_VAR))
        omega_eff = omega_user if has_fixed_omega else gap * sigma2_init
        sigma2[0] = sigma2_init
        prev_s2 = sigma2_init
        for t in range(1, n):
            rm1 = r[t - 1]
            s2 = omega_eff + a * (rm1 * rm1) + b * prev_s2
            prev_s2 = _MIN_VAR if s2 < _MIN_VAR else (_MAX_VAR if s2 > _MAX_VAR else s2)
            sigma2[t] = prev_s2
    else:
        r0_sq = r[0] * r[0]
        prev_s2 = float(np.clip(r0_sq, _MIN_VAR, _MAX_VAR))
        sigma2[0] = prev_s2
        sum_r2 = r0_sq
        omega_frozen = omega_user
        for t in range(1, n):
            rm1 = r[t - 1]
            if has_fixed_omega:
                omega_t = omega_user
            elif t < _GARCH_WARMUP:
                var_exp = max(sum_r2 / float(t), _MIN_VAR)
                omega_t = gap * min(var_exp, _MAX_VAR)
            else:
                if t == _GARCH_WARMUP:
                    var_init = max(sum_r2 / float(_GARCH_WARMUP), _MIN_VAR)
                    omega_frozen = gap * min(var_init, _MAX_VAR)
                omega_t = omega_frozen
            s2 = omega_t + a * (rm1 * rm1) + b * prev_s2
            prev_s2 = _MIN_VAR if s2 < _MIN_VAR else (_MAX_VAR if s2 > _MAX_VAR else s2)
            sigma2[t] = prev_s2
            sum_r2 += r[t] * r[t]

    cond_vol = np.sqrt(sigma2)
    innov_z = np.clip(r / np.maximum(cond_vol, 1e-8), -20.0, 20.0)
    log_vol = np.log(np.maximum(cond_vol, 1e-8))
    vov_z = np.clip(
        np.nan_to_num(rolling_zscore(log_vol, 48), nan=0.0, posinf=0.0, neginf=0.0),
        -20.0,
        20.0,
    )
    return {
        "cond_vol": np.ascontiguousarray(cond_vol, dtype=np.float64),
        "innov_z": np.ascontiguousarray(innov_z, dtype=np.float64),
        "vol_of_vol_z": np.ascontiguousarray(vov_z, dtype=np.float64),
    }


def causal_mahalanobis_anomaly_score(
    feat_mat: np.ndarray,
    window: int = 96,
    ridge: float = 0.15,
) -> np.ndarray:
    """Strictly causal Mahalanobis distance using ridge-shrunk trailing covariance.

    At step `t`, mean and covariance `(1 - ridge) * cov + ridge * diag(var_floor)` are
    computed strictly on `feat_mat[max(0, t - window):t]`. Returns `0.0` for `t < 15`.
    """
    arr = np.asarray(feat_mat, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0 if arr.ndim <= 1 else arr.shape[0], dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D feat_mat, got shape {arr.shape}")

    n, d = arr.shape
    if n == 0 or d == 0:
        return np.zeros(n, dtype=np.float64)

    x = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
    win = max(int(window), _MAHAL_WARMUP)
    r_c = float(np.clip(ridge, 1e-4, 1.0))
    scores = np.zeros(n, dtype=np.float64)

    if d == 1:
        col = x[:, 0]
        for t in range(_MAHAL_WARMUP, n):
            hist = col[max(0, t - win) : t]
            mu = float(np.mean(hist))
            var = float(np.var(hist, ddof=1)) if len(hist) > 1 else 0.0
            target = var if var > 1e-12 else 1.0
            eff_var = (1.0 - r_c) * var + r_c * target
            scores[t] = abs(float(col[t]) - mu) / math.sqrt(max(eff_var, 1e-12))
        return np.ascontiguousarray(np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=0.0), dtype=np.float64)

    for t in range(_MAHAL_WARMUP, n):
        hist = x[max(0, t - win) : t]
        mu = np.mean(hist, axis=0)
        centered = hist - mu
        denom = float(max(hist.shape[0] - 1, 1))
        cov = (centered.T @ centered) / denom
        diag_var = np.diag(cov)
        target_diag = np.where(diag_var > 1e-12, diag_var, 1.0)
        cov_shrunk = (1.0 - r_c) * cov + r_c * np.diag(target_diag)
        diff = x[t] - mu
        try:
            sol = np.linalg.solve(cov_shrunk, diff)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(cov_shrunk, diff, rcond=None)
        d2 = float(np.dot(diff, sol))
        if math.isfinite(d2) and d2 > 0.0:
            scores[t] = math.sqrt(d2)

    return np.ascontiguousarray(np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=0.0), dtype=np.float64)


class CausalOnlineRegimeLearner:
    """Prequential online softmax/SGD + exponentially-weighted Gaussian prototype filter."""

    def __init__(
        self,
        n_regimes: int = _N_REGIMES,
        feature_dim: int | None = None,
        lr: float = 0.10,
        proto_decay: float = 0.08,
        l2: float = 1e-3,
        proto_weight: float = 0.55,
    ) -> None:
        if n_regimes < 2:
            raise ValueError("n_regimes must be >= 2")
        self.n_regimes = int(n_regimes)
        self.feature_dim: int | None = int(feature_dim) if feature_dim is not None else None
        self.lr = float(lr)
        self.proto_decay = float(np.clip(proto_decay, 1e-4, 0.5))
        self.l2 = max(float(l2), 0.0)
        self.proto_weight = float(np.clip(proto_weight, 0.0, 1.0))

        self._initialized = False
        self._w = np.zeros((0, 0), dtype=np.float64)
        self._b = np.zeros(self.n_regimes, dtype=np.float64)
        self._means = np.zeros((0, 0), dtype=np.float64)
        self._vars = np.zeros((0, 0), dtype=np.float64)
        self._counts = np.zeros(self.n_regimes, dtype=np.float64)
        self._prior = np.full(self.n_regimes, 1.0 / self.n_regimes, dtype=np.float64)
        self._total_seen = 0

        if self.feature_dim is not None:
            self._init_params(self.feature_dim)

    def _init_params(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("feature_dim must be >= 1")
        self.feature_dim = dim
        self._w = np.zeros((self.n_regimes, dim), dtype=np.float64)
        self._b = np.zeros(self.n_regimes, dtype=np.float64)
        self._means = np.zeros((self.n_regimes, dim), dtype=np.float64)
        self._vars = np.ones((self.n_regimes, dim), dtype=np.float64)
        self._counts = np.zeros(self.n_regimes, dtype=np.float64)
        self._prior = np.full(self.n_regimes, 1.0 / self.n_regimes, dtype=np.float64)
        self._total_seen = 0
        self._initialized = True

    def _sanitize_x(self, x: np.ndarray) -> np.ndarray:
        xc = np.nan_to_num(
            np.asarray(x, dtype=np.float64).ravel(),
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        xc = np.clip(xc, -10.0, 10.0)
        if not self._initialized:
            self._init_params(len(xc))
        elif len(xc) != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {len(xc)}")
        return xc

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict regime probability simplex strictly BEFORE updating on `x`."""
        xc = self._sanitize_x(x)
        if self._total_seen == 0:
            return np.full(self.n_regimes, 1.0 / self.n_regimes, dtype=np.float64)

        p_sgd = _softmax(self._w @ xc + self._b)

        # Mild prior floor prevents dormant/rare regimes (e.g. crisis) from collapsing to zero.
        d = max(len(xc), 1)
        temp = 1.0 / math.sqrt(float(d))
        safe_prior = 0.5 * self._prior + 0.5 / self.n_regimes
        diff = xc[None, :] - self._means
        v = np.maximum(self._vars, 0.08)
        log_lik = -0.5 * np.sum((diff * diff) / v + np.log(v), axis=1) * temp + np.log(safe_prior)
        p_proto = _softmax(log_lik)

        blended = (1.0 - self.proto_weight) * p_sgd + self.proto_weight * p_proto
        return _normalize_simplex_rows(blended)

    def partial_fit(self, x: np.ndarray, label: int) -> None:
        """Update online SGD weights and exponential Gaussian prototypes with `(x, label)`."""
        lbl = int(label)
        if lbl < 0 or lbl >= self.n_regimes:
            raise ValueError(f"label {lbl} out of range [0, {self.n_regimes - 1}]")
        xc = self._sanitize_x(x)

        # 1. Online softmax / logistic SGD step
        p_sgd = _softmax(self._w @ xc + self._b)
        grad = p_sgd.copy()
        grad[lbl] -= 1.0
        self._w -= self.lr * (np.outer(grad, xc) + self.l2 * self._w)
        self._b -= self.lr * grad
        np.clip(self._w, -10.0, 10.0, out=self._w)
        np.clip(self._b, -10.0, 10.0, out=self._b)

        # 2. Exponentially-weighted diagonal Gaussian prototype update
        if self._counts[lbl] == 0.0:
            self._means[lbl] = xc.copy()
            self._vars[lbl] = np.ones(len(xc), dtype=np.float64)
            self._counts[lbl] = 1.0
        else:
            eff_a = min(0.5, max(self.proto_decay, 1.0 / (self._counts[lbl] + 1.0)))
            d1 = xc - self._means[lbl]
            self._means[lbl] += eff_a * d1
            d2 = xc - self._means[lbl]
            self._vars[lbl] = np.clip(
                (1.0 - eff_a) * self._vars[lbl] + eff_a * (d1 * d2),
                0.08,
                25.0,
            )
            self._counts[lbl] += 1.0

        self._total_seen += 1
        onehot = np.zeros(self.n_regimes, dtype=np.float64)
        onehot[lbl] = 1.0
        p_alpha = max(self.proto_decay * 0.5, 1.0 / (self._total_seen + self.n_regimes))
        self._prior = (1.0 - p_alpha) * self._prior + p_alpha * onehot
        self._prior /= max(float(np.sum(self._prior)), 1e-30)

    def fit_transform_prequential(
        self,
        X: np.ndarray,
        pseudo_labels: np.ndarray,
    ) -> np.ndarray:
        """Strictly prequential pass: at each `t`, predict BEFORE fitting on `(X[t], y[t])`."""
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(pseudo_labels, dtype=np.int64).ravel()
        if x_arr.size == 0:
            return np.zeros((0, self.n_regimes), dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        elif x_arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D X, got shape {x_arr.shape}")
        if x_arr.shape[0] != len(y_arr):
            raise ValueError(f"Length mismatch: X has {x_arr.shape[0]} rows, pseudo_labels has {len(y_arr)}")

        n = x_arr.shape[0]
        probs = np.empty((n, self.n_regimes), dtype=np.float64)
        for t in range(n):
            probs[t] = self.predict_proba(x_arr[t])
            self.partial_fit(x_arr[t], int(y_arr[t]))
        return np.ascontiguousarray(probs, dtype=np.float64)


def compute_probabilistic_regime_simplex(
    bars: BarData,
    train_end_idx: int = 250,
) -> dict[str, np.ndarray]:
    """Compute strictly causal 5-regime probability simplex and crisis kill-switch multiplier."""
    n = len(bars)
    if n == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "probs": np.zeros((0, _N_REGIMES), dtype=np.float64),
            "dominant_regime": np.zeros(0, dtype=np.int8),
            "entropy": empty_f.copy(),
            "crisis_throttle": empty_f.copy(),
            "garch_cond_vol": empty_f.copy(),
            "anomaly_score": empty_f.copy(),
            "bocpd_cp_prob": empty_f.copy(),
        }

    eff_train_end = min(max(int(train_end_idx), 0), n)
    o = np.asarray(bars.open, dtype=np.float64)
    h = np.asarray(bars.high, dtype=np.float64)
    l = np.asarray(bars.low, dtype=np.float64)
    c = np.asarray(bars.close, dtype=np.float64)

    r = np.zeros(n, dtype=np.float64)
    if n > 1:
        r[1:] = np.log(np.maximum(c[1:], 1e-9) / np.maximum(c[:-1], 1e-9))

    # 1. Forward-only 3-state HMM (params strictly fit on [0:eff_train_end])
    _, hmm_probs = fit_and_filter_causal_hmm(bars, train_end_idx=eff_train_end, w_z=96)
    hmm_probs = np.nan_to_num(hmm_probs, nan=1.0 / 3.0, posinf=1.0, neginf=0.0)

    # 2. BOCPD change-point probability
    cp_prob, _ = bocpd_changepoint_prob(c, hazard=0.02, max_run=64)
    cp_prob = np.clip(np.nan_to_num(cp_prob, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    # 3. Causal GARCH(1,1) conditional vol & innovation z-score
    garch = causal_garch11_filter(r, train_end_idx=eff_train_end)
    innov_z = garch["innov_z"]
    vov_z = garch["vol_of_vol_z"]

    # 4. 2D Kalman velocity z-score & Lo-MacKinlay VR Hurst / ER
    _, kal_vel, _, _ = kalman_2d_filter(c)
    kal_vel_z = np.clip(
        np.nan_to_num(rolling_zscore(kal_vel, 64), nan=0.0, posinf=0.0, neginf=0.0),
        -10.0,
        10.0,
    )
    hurst, _, er = hurst_vr_and_er(c, w=64)
    hurst_c = np.clip(np.nan_to_num(hurst, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    er_c = np.clip(np.nan_to_num(er, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    # 5. Bar range expansion & Garman-Klass vol z-score
    bar_rng = np.maximum(h - l, 0.0) / np.maximum(c, 1e-9)
    rng_z = np.clip(
        np.nan_to_num(rolling_zscore(bar_rng, 64), nan=0.0, posinf=0.0, neginf=0.0),
        -10.0,
        10.0,
    )
    micro = microstructure_features(o, h, l, c, w=20)
    gk_vol_z = np.clip(
        np.nan_to_num(rolling_zscore(micro["garman_klass_vol"], 64), nan=0.0, posinf=0.0, neginf=0.0),
        -10.0,
        10.0,
    )

    # 6. Causal Mahalanobis liquidity-shock anomaly score
    anom_feats = np.column_stack([innov_z, vov_z, kal_vel_z, hurst_c, rng_z, gk_vol_z])
    anomaly_score = causal_mahalanobis_anomaly_score(anom_feats, window=96, ridge=0.15)

    # 7. Evidence-driven base logits aligned to PROB_REGIME_NAMES (0..4)
    anom_excess = np.maximum(anomaly_score - 3.6, 0.0)
    innov_excess = np.maximum(np.abs(innov_z) - 2.6, 0.0)
    rng_excess = np.maximum(rng_z - 2.6, 0.0)
    vov_excess = np.maximum(vov_z - 1.5, 0.0)

    bull_logit = (
        0.85 * np.maximum(kal_vel_z, 0.0)
        + 0.45 * np.maximum(kal_vel_z, 0.0) * (0.5 + er_c)
        + 1.60 * np.maximum(hurst_c - 0.50, 0.0)
        + 0.65 * er_c
        - 0.35 * np.maximum(-kal_vel_z, 0.0)
        - 0.90 * hmm_probs[:, 2]
        - 0.20
    )
    bear_logit = (
        0.85 * np.maximum(-kal_vel_z, 0.0)
        + 0.45 * np.maximum(-kal_vel_z, 0.0) * (0.5 + er_c)
        + 1.60 * np.maximum(hurst_c - 0.50, 0.0)
        + 0.65 * er_c
        - 0.35 * np.maximum(kal_vel_z, 0.0)
        - 0.60 * hmm_probs[:, 2]
        - 0.20
    )
    range_logit = (
        1.50 * hmm_probs[:, 0]
        + 1.60 * np.maximum(0.55 - hurst_c, 0.0)
        + 0.85 * (1.0 - er_c)
        - 0.55 * np.abs(kal_vel_z)
        - 0.90 * hmm_probs[:, 2]
        - 0.35 * np.maximum(gk_vol_z, 0.0)
        - 0.15
    )
    high_vol_logit = (
        1.90 * hmm_probs[:, 2]
        + 0.70 * np.maximum(gk_vol_z, 0.0)
        + 0.55 * vov_excess
        + 1.10 * cp_prob
        - 0.40 * hmm_probs[:, 0]
        - 0.95
    )
    crisis_logit = (
        1.45 * anom_excess
        + 1.20 * innov_excess
        + 0.85 * rng_excess
        + 1.80 * cp_prob * hmm_probs[:, 2]
        + 0.45 * hmm_probs[:, 2] * vov_excess
        - 2.25
    )

    logits = np.clip(
        np.column_stack([bull_logit, bear_logit, range_logit, high_vol_logit, crisis_logit]),
        -15.0,
        25.0,
    )
    base_probs = _softmax(logits)

    # 8. Prequential online learner refinement (crisis-gated so calm history never delays kill-switch)
    learner_x = np.column_stack(
        [
            innov_z,
            vov_z,
            kal_vel_z,
            (hurst_c - 0.5) * 4.0,
            rng_z,
            gk_vol_z,
            (cp_prob - 0.15) * 4.0,
        ]
    )
    pseudo_labels = np.argmax(base_probs, axis=1).astype(np.int64)
    learner = CausalOnlineRegimeLearner(n_regimes=_N_REGIMES, feature_dim=learner_x.shape[1])
    online_probs = learner.fit_transform_prequential(learner_x, pseudo_labels)

    online_w = (0.25 * (1.0 - 0.80 * base_probs[:, 4]))[:, None]
    probs = _normalize_simplex_rows((1.0 - online_w) * base_probs + online_w * online_probs)
    dominant = np.ascontiguousarray(np.argmax(probs, axis=1), dtype=np.int8)
    entropy = _normalized_entropy(probs)
    crisis_throttle = _crisis_throttle_curve(probs[:, 4], low=0.25, high=0.65, min_mult=0.0)

    return {
        "probs": probs,
        "dominant_regime": dominant,
        "entropy": entropy,
        "crisis_throttle": crisis_throttle,
        "garch_cond_vol": garch["cond_vol"],
        "anomaly_score": anomaly_score,
        "bocpd_cp_prob": np.ascontiguousarray(cp_prob, dtype=np.float64),
    }


def _extract_day_ids(index: pd.Index) -> np.ndarray:
    """Convert DatetimeIndex or integer day_id index to UTC epoch day int64."""
    if isinstance(index, pd.DatetimeIndex):
        idx_utc = index.tz_convert("UTC") if index.tz is not None else index.tz_localize("UTC")
        return (idx_utc.as_unit("ns").astype("int64").to_numpy() // _NS_PER_DAY).astype(np.int64)
    return index.to_numpy(np.int64)


def _causal_prior_vix(
    day_ids: np.ndarray,
    macro_df_causal: pd.DataFrame | None,
) -> np.ndarray:
    """Strictly prior-day VIXCLS lookup (`m_day < day_ids[t]`)."""
    n = len(day_ids)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or macro_df_causal is None or macro_df_causal.empty or "VIXCLS" not in macro_df_causal.columns:
        return out

    if "available_ts_ns" in macro_df_causal.columns:
        m_days = (macro_df_causal["available_ts_ns"].to_numpy(np.int64) // _NS_PER_DAY).astype(np.int64)
    elif "ts_ns" in macro_df_causal.columns:
        m_days = (macro_df_causal["ts_ns"].to_numpy(np.int64) // _NS_PER_DAY).astype(np.int64)
    elif "date" in macro_df_causal.columns:
        m_days = (
            pd.to_datetime(macro_df_causal["date"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
            // _NS_PER_DAY
        ).astype(np.int64)
    else:
        return out

    order = np.argsort(m_days)
    m_days = m_days[order]
    vix_vals = pd.Series(macro_df_causal["VIXCLS"].to_numpy(np.float64)[order]).ffill().to_numpy(np.float64)
    idxs = np.searchsorted(m_days, day_ids, side="left") - 1
    valid = idxs >= 0
    out[valid] = vix_vals[idxs[valid]]
    return out


def compute_daily_portfolio_regime_simplex(
    daily_df: pd.DataFrame,
    macro_df_causal: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Portfolio-level daily 5-regime probability simplex using ONLY lagged data.

    Day `t` probabilities depend strictly on `daily_df.iloc[:t]` (`mat[0..t-1]`) and
    macro publications strictly prior to day `t` midnight UTC (`available_ts_ns < day_start_ns`).
    """
    if daily_df is None or daily_df.empty:
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "probs": np.zeros((0, _N_REGIMES), dtype=np.float64),
            "dominant_regime": np.zeros(0, dtype=np.int8),
            "regime_names": dict(PROB_REGIME_NAMES),
            "crisis_prob": empty_f.copy(),
            "entropy": empty_f.copy(),
            "risk_throttle": empty_f.copy(),
        }

    day_ids = _extract_day_ids(daily_df.index)
    t_days = len(day_ids)
    mat = np.nan_to_num(
        daily_df.to_numpy(dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    n_cols = mat.shape[1]

    if n_cols > 0:
        port_r = np.mean(mat, axis=1)
        disp = np.std(mat, axis=1) if n_cols > 1 else np.zeros(t_days, dtype=np.float64)
        neg_frac = np.mean(mat < 0.0, axis=1)
        worst_r = np.min(mat, axis=1)
    else:
        port_r = np.zeros(t_days, dtype=np.float64)
        disp = np.zeros(t_days, dtype=np.float64)
        neg_frac = np.full(t_days, 0.5, dtype=np.float64)
        worst_r = np.zeros(t_days, dtype=np.float64)

    # Strictly lag ALL return-derived statistics by 1 day so day t never peeks at mat[t].
    lag_port_r = np.zeros(t_days, dtype=np.float64)
    lag_disp = np.zeros(t_days, dtype=np.float64)
    lag_neg_frac = np.full(t_days, 0.5, dtype=np.float64)
    lag_worst_r = np.zeros(t_days, dtype=np.float64)
    if t_days > 1:
        lag_port_r[1:] = port_r[:-1]
        lag_disp[1:] = disp[:-1]
        lag_neg_frac[1:] = neg_frac[:-1]
        lag_worst_r[1:] = worst_r[:-1]

    # Causal time-series filters on strictly lagged series
    garch = causal_garch11_filter(lag_port_r, train_end_idx=None)
    cond_vol = garch["cond_vol"]
    innov_z = garch["innov_z"]
    vov_z = garch["vol_of_vol_z"]

    pseudo_close = np.exp(np.cumsum(np.clip(lag_port_r, -0.5, 0.5)))
    hurst, _, er = hurst_vr_and_er(pseudo_close, w=40)
    hurst_c = np.clip(np.nan_to_num(hurst, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    er_c = np.clip(np.nan_to_num(er, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    cp_prob, _ = bocpd_changepoint_prob(pseudo_close, hazard=0.03, max_run=64)
    cp_prob = np.clip(np.nan_to_num(cp_prob, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    mom20 = np.nan_to_num(rolling_mean(lag_port_r, 20), nan=0.0, posinf=0.0, neginf=0.0)
    vol20 = np.nan_to_num(rolling_std(lag_port_r, 20), nan=0.0, posinf=0.0, neginf=0.0)
    mom20_z = np.clip(mom20 / np.maximum(vol20, 1e-4), -10.0, 10.0)

    vol_z = np.clip(
        np.nan_to_num(rolling_zscore(cond_vol, 60), nan=0.0, posinf=0.0, neginf=0.0),
        -10.0,
        10.0,
    )
    disp_z = np.clip(
        np.nan_to_num(rolling_zscore(lag_disp, 60), nan=0.0, posinf=0.0, neginf=0.0),
        -10.0,
        10.0,
    )
    worst_z = np.clip(
        np.nan_to_num(rolling_zscore(-lag_worst_r, 60), nan=0.0, posinf=0.0, neginf=0.0),
        -10.0,
        10.0,
    )

    anom_mat = np.column_stack([innov_z, vol_z, disp_z, worst_z, lag_neg_frac - 0.5])
    anomaly_score = causal_mahalanobis_anomaly_score(anom_mat, window=60, ridge=0.20)

    # Strictly causal macro state & VIX magnitude (m_day < day_ids[t])
    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)
    vix_prev = _causal_prior_vix(day_ids, macro_df_causal)

    is_high_vix = np.asarray(macro_states == "HIGH_VIX_STRESS", dtype=np.float64)
    is_rate_hike = np.asarray(macro_states == "RATE_HIKE_DOLLAR_SURGE", dtype=np.float64)
    is_risk_on = np.asarray(macro_states == "RISK_ON_EXPANSION", dtype=np.float64)
    vix_extreme = np.where(
        np.isfinite(vix_prev),
        np.minimum(np.maximum(vix_prev - 30.0, 0.0), 40.0),
        0.0,
    )
    macro_crisis_boost = 0.95 * is_high_vix + 0.18 * vix_extreme

    anom_excess = np.maximum(anomaly_score - 3.3, 0.0)
    innov_excess = np.maximum(np.abs(innov_z) - 2.6, 0.0)
    down_shock = np.maximum(-innov_z - 2.4, 0.0)
    worst_excess = np.maximum(worst_z - 2.2, 0.0)
    broad_selloff = np.maximum(lag_neg_frac - 0.75, 0.0) * 4.0 * np.where(lag_port_r < -0.015, 1.0, 0.0)

    bull_logit = (
        1.60 * np.maximum(mom20_z, 0.0)
        + 1.40 * np.maximum(hurst_c - 0.50, 0.0)
        + 0.70 * er_c
        + 0.65 * is_risk_on
        - 0.60 * np.maximum(-mom20_z, 0.0)
        - 0.60 * is_high_vix
        - 0.15
    )
    bear_logit = (
        1.60 * np.maximum(-mom20_z, 0.0)
        + 1.40 * np.maximum(hurst_c - 0.50, 0.0)
        + 0.70 * er_c
        + 0.45 * is_rate_hike
        - 0.60 * np.maximum(mom20_z, 0.0)
        - 0.15
    )
    range_logit = (
        1.50 * np.maximum(0.55 - hurst_c, 0.0)
        + 0.90 * (1.0 - er_c)
        - 0.80 * np.abs(mom20_z)
        - 0.60 * np.maximum(vol_z, 0.0)
        - 1.00 * is_high_vix
        + 0.25
    )
    high_vol_logit = (
        0.95 * np.maximum(vol_z, 0.0)
        + 0.60 * np.maximum(disp_z, 0.0)
        + 0.40 * np.maximum(vov_z - 1.2, 0.0)
        + 1.15 * cp_prob
        + 1.25 * is_high_vix
        + 0.65 * is_rate_hike
        - 0.65
    )
    crisis_logit = (
        1.25 * anom_excess
        + 1.10 * innov_excess
        + 0.70 * down_shock
        + 0.60 * worst_excess
        + 2.20 * broad_selloff
        + 1.50 * cp_prob * np.where(vol_z > 1.0, 1.0, 0.0)
        + macro_crisis_boost
        - 2.35
    )

    logits = np.clip(
        np.column_stack([bull_logit, bear_logit, range_logit, high_vol_logit, crisis_logit]),
        -15.0,
        25.0,
    )
    base_probs = _softmax(logits)

    learner_x = np.column_stack(
        [
            innov_z,
            vol_z,
            disp_z,
            mom20_z,
            (hurst_c - 0.5) * 4.0,
            (lag_neg_frac - 0.5) * 4.0,
            is_high_vix * 2.0,
        ]
    )
    pseudo_labels = np.argmax(base_probs, axis=1).astype(np.int64)
    learner = CausalOnlineRegimeLearner(n_regimes=_N_REGIMES, feature_dim=learner_x.shape[1])
    online_probs = learner.fit_transform_prequential(learner_x, pseudo_labels)

    online_w = (0.20 * (1.0 - 0.85 * base_probs[:, 4]))[:, None]
    probs = _normalize_simplex_rows((1.0 - online_w) * base_probs + online_w * online_probs)
    dominant = np.ascontiguousarray(np.argmax(probs, axis=1), dtype=np.int8)
    entropy = _normalized_entropy(probs)
    crisis_prob = np.ascontiguousarray(probs[:, 4], dtype=np.float64)
    risk_throttle = _crisis_throttle_curve(crisis_prob, low=0.25, high=0.65, min_mult=0.0)

    return {
        "probs": probs,
        "dominant_regime": dominant,
        "regime_names": dict(PROB_REGIME_NAMES),
        "crisis_prob": crisis_prob,
        "entropy": entropy,
        "risk_throttle": risk_throttle,
    }


def regime_family_affinity_matrix() -> dict[str, np.ndarray]:
    """Normalized strategy-family affinity vectors aligned to `PROB_REGIME_NAMES` (0..4)."""
    raw: dict[str, list[float]] = {
        "trend": [0.40, 0.36, 0.05, 0.14, 0.05],
        "momentum": [0.42, 0.33, 0.05, 0.16, 0.04],
        "breakout": [0.28, 0.25, 0.05, 0.32, 0.10],
        "mean_reversion": [0.10, 0.09, 0.62, 0.16, 0.03],
        "stat_arb": [0.12, 0.12, 0.56, 0.16, 0.04],
        "volatility_crisis": [0.04, 0.08, 0.03, 0.38, 0.47],
        "participant_flow": [0.27, 0.25, 0.20, 0.18, 0.10],
    }
    return {
        family: _normalize_simplex_rows(np.asarray(vec, dtype=np.float64))
        for family, vec in raw.items()
    }
