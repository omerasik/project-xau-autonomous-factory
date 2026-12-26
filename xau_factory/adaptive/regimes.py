"""Causal 8-regime taxonomy and head-to-head detectors (Forward-Only HMM, BOCPD, Composite Math).

Regime IDs:
  0: RANGE (quiet sideways)
  1: TREND (persistent directional move, Hurst > 0.52, high ER)
  2: MEAN_REVERSION (anti-persistent, Hurst < 0.45)
  3: HIGH_VOL (elevated volatility)
  4: LOW_VOL (compressed volatility)
  5: LIQUIDITY_SHOCK (jump / extreme bar shock)
  6: BREAKOUT (range expansion + high directional impulse)
  7: REGIME_TRANSITION (high BOCPD change-point probability)

STRICT CAUSALITY:
  - HMM uses explicit forward filter `alpha_t = P(S_t | y_{1:t})` with parameters fit ONLY on past training bars!
  - All rolling quantiles/thresholds use strictly past windows.
"""

from __future__ import annotations

import numpy as np

from xau_factory.data.timeframes import BarData
from xau_factory.features.math_features import (
    bipower_jump_ratio,
    bocpd_changepoint_prob,
    forward_hmm_3state,
    hurst_vr_and_er,
    microstructure_features,
    rolling_mean,
    rolling_std,
    rolling_zscore,
)
from xau_factory.features.tech_features import adx_dmi, wilder_atr

REGIME_NAMES: dict[int, str] = {
    0: "RANGE",
    1: "TREND",
    2: "MEAN_REVERSION",
    3: "HIGH_VOL",
    4: "LOW_VOL",
    5: "LIQUIDITY_SHOCK",
    6: "BREAKOUT",
    7: "REGIME_TRANSITION",
}


def compute_composite_regimes(bars: BarData, w_vol: int = 96, w_mem: int = 64) -> dict[str, np.ndarray]:
    """Causal 8-regime classifier combining Hurst, ER, ADX, GK volatility, jump ratio, and BOCPD."""
    c = bars.close
    h = bars.high
    l = bars.low
    n = len(c)

    hurst, _, er = hurst_vr_and_er(c, w=w_mem)
    adx, _, _ = adx_dmi(h, l, c, 14)
    atr = wilder_atr(h, l, c, 14)
    atr_pct = atr / np.maximum(c, 1e-9)
    vol_z = rolling_zscore(atr_pct, w_vol)
    jr = bipower_jump_ratio(c, w=32)
    cp_prob, _ = bocpd_changepoint_prob(c, hazard=0.02, max_run=64)

    # Bar range expansion breakout indicator
    rng = h - l
    rng_z = rolling_zscore(rng, w_vol)

    regime = np.zeros(n, dtype=np.int8)  # default 0 = RANGE
    # Precedence: Transition > Shock > Breakout > HighVol > LowVol > Trend > MeanRev > Range
    is_mr = np.isfinite(hurst) & (hurst < 0.45) & (np.nan_to_num(adx, nan=0.0) < 22.0)
    is_tr = (np.nan_to_num(hurst, nan=0.5) > 0.53) & (np.nan_to_num(er, nan=0.0) > 0.30) | (np.nan_to_num(adx, nan=0.0) > 26.0)
    is_lv = np.nan_to_num(vol_z, nan=0.0) < -0.75
    is_hv = np.nan_to_num(vol_z, nan=0.0) > 1.25
    is_bo = (np.nan_to_num(rng_z, nan=0.0) > 2.0) & (np.nan_to_num(er, nan=0.0) > 0.35)
    is_sh = (np.nan_to_num(jr, nan=0.0) > 0.45) | (np.nan_to_num(rng_z, nan=0.0) > 3.5)
    is_tx = np.nan_to_num(cp_prob, nan=0.0) > 0.35

    regime[is_mr] = 2
    regime[is_tr] = 1
    regime[is_lv] = 4
    regime[is_hv] = 3
    regime[is_bo] = 6
    regime[is_sh] = 5
    regime[is_tx] = 7

    return {
        "regime_id": regime,
        "hurst": hurst,
        "er": er,
        "adx": adx,
        "vol_z": vol_z,
        "jump_ratio": jr,
        "bocpd_cp_prob": cp_prob,
    }


def fit_and_filter_causal_hmm(
    bars: BarData,
    train_end_idx: int,
    w_z: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 3-state Gaussian emission params STRICTLY on [0:train_end_idx], then forward-filter ALL bars.

    States ordered strictly by training volatility:
      0 = LOW_VOL_RANGE
      1 = NORMAL_TRANSITION
      2 = HIGH_VOL_SHOCK
    """
    c = bars.close
    r = np.zeros(len(c), dtype=np.float64)
    r[1:] = np.log(np.maximum(c[1:], 1e-9) / np.maximum(c[:-1], 1e-9))
    abs_r = np.abs(r)
    ret_z = np.nan_to_num(rolling_zscore(r, w_z), nan=0.0)
    vol_z = np.nan_to_num(rolling_zscore(abs_r, w_z), nan=0.0)

    # Fit quantile-clustered emission parameters strictly on training slice
    vz_tr = vol_z[w_z:train_end_idx]
    rz_tr = ret_z[w_z:train_end_idx]
    if len(vz_tr) < 100:
        q1, q2 = -0.4, 0.8
        mu_r = np.array([0.0, 0.0, 0.0])
        sig_r = np.array([0.6, 1.0, 1.8])
        mu_v = np.array([-0.7, 0.0, 1.5])
        sig_v = np.array([0.4, 0.6, 1.2])
    else:
        q1, q2 = np.quantile(vz_tr, [0.33, 0.72])
        labels = np.where(vz_tr <= q1, 0, np.where(vz_tr <= q2, 1, 2))
        mu_r = np.zeros(3); sig_r = np.ones(3)
        mu_v = np.zeros(3); sig_v = np.ones(3)
        for s in range(3):
            m = labels == s
            if m.sum() > 20:
                mu_r[s] = float(np.mean(rz_tr[m]))
                sig_r[s] = max(float(np.std(rz_tr[m])), 0.25)
                mu_v[s] = float(np.mean(vz_tr[m]))
                sig_v[s] = max(float(np.std(vz_tr[m])), 0.25)

    # Estimate sticky empirical transition matrix strictly on training labels
    trans = np.array([
        [0.92, 0.06, 0.02],
        [0.05, 0.90, 0.05],
        [0.02, 0.08, 0.90],
    ], dtype=np.float64)
    if len(vz_tr) >= 100:
        cnt = np.ones((3, 3), dtype=np.float64)
        np.add.at(cnt, (labels[:-1], labels[1:]), 1.0)
        trans = cnt / cnt.sum(axis=1, keepdims=True)

    probs = forward_hmm_3state(ret_z, vol_z, mu_r, sig_r, mu_v, sig_v, trans)
    hmm_state = np.argmax(probs, axis=1).astype(np.int8)
    return hmm_state, probs


def compute_bocpd_regimes(bars: BarData, hazard: float = 0.02, cp_thresh: float = 0.30) -> tuple[np.ndarray, np.ndarray]:
    """Causal BOCPD 2-state regime (0 = STABLE, 1 = TRANSITION/CHANGEPOINT)."""
    cp_prob, erl = bocpd_changepoint_prob(bars.close, hazard=hazard, max_run=64)
    state = (cp_prob >= cp_thresh).astype(np.int8)
    return state, cp_prob
