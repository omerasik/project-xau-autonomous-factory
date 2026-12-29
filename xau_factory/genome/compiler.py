"""Causal FeatureBank and ultra-fast StrategyGenome compiler.

Precomputes all mathematical, technical, DST session, regime, and causal FRED macro
series ONCE per timeframe (including strictly aligned HTF trend/regime/ATR series).
Compiling any StrategyGenome then executes in microseconds!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.regimes import (
    REGIME_NAMES,
    compute_bocpd_regimes,
    compute_composite_regimes,
    fit_and_filter_causal_hmm,
)
from xau_factory.backtest.models import SimParams
from xau_factory.data.ingest_fred import align_macro_causal
from xau_factory.data.timeframes import BarData, align_htf_causal, align_htf_causal_int
from xau_factory.exits.stop_loss import compute_sl_distance
from xau_factory.exits.take_profit import build_probability_exit_signals
from xau_factory.features.math_features import (
    bipower_jump_ratio,
    causal_fft_features,
    causal_haar_wavelet_features,
    distribution_features,
    first_passage_prob_up,
    hurst_vr_and_er,
    kalman_2d_filter,
    microstructure_features,
    mutual_and_transfer_entropy,
    ornstein_uhlenbeck_features,
    path_geometry_and_nonlinear,
    permutation_entropy_m3,
    rolling_ols_residual_z,
    rolling_zscore,
    wasserstein_1d_rolling,
)
from xau_factory.adaptive.probabilistic_regimes import causal_garch11_filter
from xau_factory.features.phase3_alphas import PHASE3_ALPHA_REGISTRY, compute_phase3_alpha
from xau_factory.features.phase5_alphas import PHASE5_ALPHA_REGISTRY, compute_phase5_alpha
from xau_factory.features.phase11_participant_alphas import (
    PHASE11_ALPHA_REGISTRY,
    compute_participant_behavior_features,
    compute_phase11_alpha,
)
from xau_factory.features.tech_features import (
    adx_dmi,
    bollinger_bands,
    causal_ichimoku,
    causal_rsi_divergence,
    donchian,
    ema,
    engulfing_patterns,
    hma,
    macd,
    parabolic_sar,
    prior_day_pivots,
    session_vwap,
    sma,
    stochastic_kd,
    volume_zscore,
    wilder_atr,
    wilder_rsi,
)
from xau_factory.genome.schema import StrategyGenome
from xau_factory.genome.symbolic import ExprNode, eval_expr
from xau_factory.sessions import compute_session_masks

REGIME_NAME_TO_ID = {v: k for k, v in REGIME_NAMES.items()}


@dataclass(slots=True)
class FeatureBank:
    tf: str
    bars: BarData
    atr14: np.ndarray
    atr_cache: dict[int, np.ndarray]
    sessions: dict[str, np.ndarray]
    regime_id: np.ndarray
    hmm_state: np.ndarray
    bocpd_state: np.ndarray
    feats: dict[str, np.ndarray]           # normalized causal series for signals & symbolic GP
    raw: dict[str, np.ndarray]             # raw price-scale series (EMAs, Donchian, Pivots, etc.)
    sl_cache: dict[tuple[str, float, int], np.ndarray]
    htf_trend_by_tf: dict[str, np.ndarray] # aligned causal HTF trend (-1/0/+1)
    htf_regime_by_tf: dict[str, np.ndarray]
    min_sl_dist: float = 0.10


def build_feature_bank(
    bars: BarData,
    fred_df: pd.DataFrame | None = None,
    hmm_train_end_idx: int | None = None,
    htf_bars_map: dict[str, BarData] | None = None,
    fast_intraday: bool = False,
    min_sl_dist: float = 0.10,
) -> FeatureBank:
    """Compute full causal FeatureBank for one timeframe (strictly zero lookahead)."""
    c = bars.close
    h = bars.high
    l = bars.low
    o = bars.open
    v = bars.volume
    n = len(c)

    if hmm_train_end_idx is None:
        hmm_train_end_idx = max(500, n // 3)

    atr14 = wilder_atr(h, l, c, 14)
    atr_cache = {
        10: wilder_atr(h, l, c, 10),
        14: atr14,
        20: wilder_atr(h, l, c, 20),
        30: wilder_atr(h, l, c, 30),
    }
    sessions = compute_session_masks(bars.open_ts_ns, bars.dow, bars.hour_utc, atr14)

    comp = compute_composite_regimes(bars)
    regime_id = comp["regime_id"]
    hmm_state, hmm_probs = fit_and_filter_causal_hmm(bars, train_end_idx=hmm_train_end_idx)
    bocpd_cp = comp["bocpd_cp_prob"]
    bocpd_state = (bocpd_cp >= 0.30).astype(np.int8)

    # Returns
    lr1 = np.zeros(n); lr1[1:] = np.log(np.maximum(c[1:], 1e-9) / np.maximum(c[:-1], 1e-9))
    lr5 = np.zeros(n); lr5[5:] = np.log(np.maximum(c[5:], 1e-9) / np.maximum(c[:-5], 1e-9))
    lr20 = np.zeros(n); lr20[20:] = np.log(np.maximum(c[20:], 1e-9) / np.maximum(c[:-20], 1e-9))

    # Math features (fast_intraday skips O(n*w^2) RQA/Lyapunov & heavy FFT/Wasserstein on >1M bar sub-10m series)
    heavy_step = 1 if n <= 150_000 else max(1, n // 80_000)
    ou_th, ou_hl, ou_z = ornstein_uhlenbeck_features(c, w=60)
    skew, kurt, cfq, ecdf = distribution_features(c, w=48)
    wav_tr, wav_det, wav_noise = causal_haar_wavelet_features(c, w=32)
    hurst, hfd, er = hurst_vr_and_er(c, w=64)
    perm_ent = permutation_entropy_m3(c, w=48)
    kal_lvl, kal_vel, kal_iz, kal_std = kalman_2d_filter(c)
    fpt_up = first_passage_prob_up(c, w=40, tp_mult=2.0, sl_mult=1.0)
    ms = microstructure_features(o, h, l, c, w=20)
    if fast_intraday:
        fft_low = np.full(n, 0.5, dtype=np.float64)
        fft_dom = np.zeros(n, dtype=np.float64)
        curv = np.zeros(n, dtype=np.float64)
        levy_area = np.zeros(n, dtype=np.float64)
        rqa_rr = np.zeros(n, dtype=np.float64)
        lyap = np.zeros(n, dtype=np.float64)
        wass = np.zeros(n, dtype=np.float64)
    else:
        fft_low, fft_dom = causal_fft_features(c, w=64, step=heavy_step)
        curv, levy_area, rqa_rr, lyap = path_geometry_and_nonlinear(c, w=32, step=heavy_step)
        wass = wasserstein_1d_rolling(c, w_recent=24, w_base=72, step=heavy_step)

    # Macro causal FRED series (if provided)
    if fred_df is not None:
        dxy = align_macro_causal(bars.close_ts_ns, fred_df, "DTWEXBGS")
        dfii10 = align_macro_causal(bars.close_ts_ns, fred_df, "DFII10")
        dgs10 = align_macro_causal(bars.close_ts_ns, fred_df, "DGS10")
        vix = align_macro_causal(bars.close_ts_ns, fred_df, "VIXCLS")
        ols_dxy_z = rolling_ols_residual_z(c, dxy, w=60)
        ols_dfii_z = rolling_ols_residual_z(c, dfii10, w=60)
        mi, te_dxy = mutual_and_transfer_entropy(c, np.nan_to_num(dxy, nan=100.0), w=64)
    else:
        dxy = np.full(n, np.nan); dfii10 = np.full(n, np.nan); dgs10 = np.full(n, np.nan); vix = np.full(n, np.nan)
        ols_dxy_z = np.zeros(n); ols_dfii_z = np.zeros(n)
        mi, te_dxy = mutual_and_transfer_entropy(c, v, w=64)

    # Classic technical features
    ema8 = ema(c, 8); ema12 = ema(c, 12); ema20 = ema(c, 20); ema50 = ema(c, 50); ema100 = ema(c, 100); ema200 = ema(c, 200)
    sma20 = sma(c, 20); sma50 = sma(c, 50)
    hma20 = hma(c, 20)
    rsi14 = wilder_rsi(c, 14)
    rsi_div = causal_rsi_divergence(c, rsi14, lookback=20)
    macd_l, macd_s, macd_h = macd(c, 12, 26, 9)
    adx14, pdi14, ndi14 = adx_dmi(h, l, c, 14)
    stoch_k, stoch_d = stochastic_kd(h, l, c, 14, 3)
    bb_mid, bb_pctb, bb_w, bb_sd = bollinger_bands(c, 20, 2.0)
    tenkan, kijun, span_a, span_b = causal_ichimoku(h, l, 9, 26, 52)
    psar_val, psar_dir = parabolic_sar(h, l, 0.02, 0.2)
    hh20, ll20 = donchian(h, l, 20)
    hh40, ll40 = donchian(h, l, 40)
    eng = engulfing_patterns(o, h, l, c)
    pp, r1, s1 = prior_day_pivots(h, l, c, bars.day_id)
    vwap = session_vwap(h, l, c, v, bars.day_id)
    vol_z = volume_zscore(v, 48)

    # HTF strictly causal alignments
    htf_trend_by_tf: dict[str, np.ndarray] = {}
    htf_regime_by_tf: dict[str, np.ndarray] = {}
    if htf_bars_map:
        for htf_name, hbars in htf_bars_map.items():
            hef = ema(hbars.close, 20)
            hes = ema(hbars.close, 50)
            ht_raw = np.where(hef > hes, 1.0, np.where(hef < hes, -1.0, 0.0))
            htf_trend_by_tf[htf_name] = align_htf_causal(bars.close_ts_ns, hbars.close_ts_ns, ht_raw, fill_value=0.0)
            hr_raw = compute_composite_regimes(hbars)["regime_id"]
            htf_regime_by_tf[htf_name] = align_htf_causal_int(bars.close_ts_ns, hbars.close_ts_ns, hr_raw, fill_value=0)

    default_htf_trend = htf_trend_by_tf.get("4H", htf_trend_by_tf.get("1D", np.where(ema50 > ema200, 1.0, -1.0)))

    feats: dict[str, np.ndarray] = {
        "ret1_z": np.nan_to_num(rolling_zscore(lr1, 64)),
        "ret5_z": np.nan_to_num(rolling_zscore(lr5, 64)),
        "ret20_z": np.nan_to_num(rolling_zscore(lr20, 96)),
        "ou_z": np.nan_to_num(ou_z),
        "ou_theta": np.nan_to_num(ou_th),
        "ou_hl": np.nan_to_num(ou_hl, nan=999.0),
        "jump_ratio": np.nan_to_num(comp["jump_ratio"]),
        "skew": np.nan_to_num(skew),
        "kurt": np.nan_to_num(kurt),
        "ecdf": np.nan_to_num(ecdf, nan=0.5),
        "fft_low": np.nan_to_num(fft_low, nan=0.5),
        "fft_dom": np.nan_to_num(fft_dom),
        "wav_tr": np.nan_to_num(wav_tr),
        "hurst": np.nan_to_num(hurst, nan=0.5),
        "hfd": np.nan_to_num(hfd, nan=1.5),
        "er": np.nan_to_num(er),
        "perm_ent": np.nan_to_num(perm_ent, nan=1.0),
        "mi": np.nan_to_num(mi),
        "te_dxy": np.nan_to_num(te_dxy),
        "kalman_vel_z": np.nan_to_num(rolling_zscore(kal_vel, 64)),
        "kalman_iz": np.nan_to_num(kal_iz),
        "bocpd_cp": np.nan_to_num(bocpd_cp),
        "fpt_up_c": (np.nan_to_num(fpt_up, nan=0.5) - 0.5) * 4.0,
        "curv": np.nan_to_num(curv),
        "levy_area": np.nan_to_num(levy_area),
        "rqa_rr": np.nan_to_num(rqa_rr),
        "lyap": np.nan_to_num(lyap),
        "wasserstein": np.nan_to_num(wass),
        "ols_dfii10_z": np.nan_to_num(ols_dfii_z),
        "ols_dxy_z": np.nan_to_num(ols_dxy_z),
        "gk_vol_z": np.nan_to_num(rolling_zscore(ms["garman_klass_vol"], 96)),
        "cs_spread_z": np.nan_to_num(rolling_zscore(ms["corwin_schultz_spread"], 96)),
        "clv": np.nan_to_num(ms["clv"]),
        "wick_asym": np.nan_to_num(ms["wick_asym"]),
        "rsi_c": (np.nan_to_num(rsi14, nan=50.0) - 50.0) / 25.0,
        "macd_h_z": np.nan_to_num(rolling_zscore(macd_h, 64)),
        "adx_c": (np.nan_to_num(adx14, nan=20.0) - 20.0) / 15.0,
        "stoch_c": (np.nan_to_num(stoch_k, nan=50.0) - 50.0) / 25.0,
        "bb_pctb_c": (np.nan_to_num(bb_pctb, nan=0.5) - 0.5) * 2.0,
        "vol_z": np.nan_to_num(vol_z),
        "htf_trend_z": np.nan_to_num(default_htf_trend),
        "dxy_chg": np.nan_to_num(np.r_[0.0, np.diff(np.nan_to_num(dxy, nan=100.0))]),
    }

    pb = compute_participant_behavior_features(bars)
    for pb_k, pb_v in pb.items():
        feats[pb_k] = np.nan_to_num(pb_v, nan=0.0, posinf=0.0, neginf=0.0)
    garch_out = causal_garch11_filter(lr1, train_end_idx=hmm_train_end_idx)
    feats["garch_vol_z"] = np.nan_to_num(garch_out["vol_of_vol_z"], nan=0.0, posinf=0.0, neginf=0.0)

    raw: dict[str, np.ndarray] = {
        "ema8": ema8, "ema12": ema12, "ema20": ema20, "ema50": ema50, "ema100": ema100, "ema200": ema200,
        "sma20": sma20, "sma50": sma50, "hma20": hma20,
        "rsi14": rsi14, "rsi_div": rsi_div, "macd_l": macd_l, "macd_s": macd_s, "macd_h": macd_h,
        "adx14": adx14, "pdi14": pdi14, "ndi14": ndi14,
        "stoch_k": stoch_k, "stoch_d": stoch_d,
        "bb_pctb": bb_pctb, "bb_w": bb_w,
        "tenkan": tenkan, "kijun": kijun, "span_a": span_a, "span_b": span_b,
        "psar_val": psar_val, "psar_dir": psar_dir,
        "hh20": hh20, "ll20": ll20, "hh40": hh40, "ll40": ll40,
        "eng": eng, "pp": pp, "r1": r1, "s1": s1, "vwap": vwap,
        "kal_lvl": kal_lvl, "kal_vel": kal_vel, "kal_iz": kal_iz,
        "fpt_up": fpt_up, "dxy": dxy, "dfii10": dfii10, "dgs10": dgs10, "vix": vix,
        "hmm_p0": hmm_probs[:, 0], "hmm_p1": hmm_probs[:, 1], "hmm_p2": hmm_probs[:, 2],
        "bocpd_cp": bocpd_cp,
    }

    atr14_causal = np.where(np.isfinite(atr14), atr14, np.maximum(h - l, min_sl_dist))
    return FeatureBank(
        tf=bars.timeframe,
        bars=bars,
        atr14=atr14_causal,
        atr_cache=atr_cache,
        sessions=sessions,
        regime_id=regime_id,
        hmm_state=hmm_state,
        bocpd_state=bocpd_state,
        feats=feats,
        raw=raw,
        sl_cache={},
        htf_trend_by_tf=htf_trend_by_tf,
        htf_regime_by_tf=htf_regime_by_tf,
        min_sl_dist=float(min_sl_dist),
    )


def _crossover(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = np.zeros(len(a), dtype=bool)
    dn = np.zeros(len(a), dtype=bool)
    up[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    dn[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return up, dn


def compute_entry_signal(
    bank: FeatureBank,
    family: str,
    threshold: float = 1.2,
    expr_dict: dict[str, Any] | None = None,
    lookback: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (sig_dir int8, exit_long int8, exit_short int8) for any entry family."""
    n = len(bank.bars)
    c = bank.bars.close
    f = bank.feats
    r = bank.raw
    sig = np.zeros(n, dtype=np.int8)
    ex_l = np.zeros(n, dtype=np.int8)
    ex_s = np.zeros(n, dtype=np.int8)

    if family == "ou_reversion":
        oz = f["ou_z"]
        th = max(0.5, threshold)
        sig = np.where((oz < -th) & (f["ou_hl"] < 120.0), 1, np.where((oz > th) & (f["ou_hl"] < 120.0), -1, 0)).astype(np.int8)
        ex_l = (oz > 0.0).astype(np.int8); ex_s = (oz < 0.0).astype(np.int8)
    elif family == "kalman_trend":
        kv = f["kalman_vel_z"]
        th = max(0.3, threshold * 0.6)
        up = (kv > th) & (np.roll(kv, 1) <= th); dn = (kv < -th) & (np.roll(kv, 1) >= -th)
        up[0] = False; dn[0] = False
        sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
        ex_l = (kv < 0.0).astype(np.int8); ex_s = (kv > 0.0).astype(np.int8)
    elif family == "kalman_innov_rev":
        iz = f["kalman_iz"]
        th = max(1.0, threshold)
        sig = np.where(iz < -th, 1, np.where(iz > th, -1, 0)).astype(np.int8)
        ex_l = (iz > 0.0).astype(np.int8); ex_s = (iz < 0.0).astype(np.int8)
    elif family == "wavelet_momentum":
        wt = f["wav_tr"]; mv = f["ret5_z"]
        th = max(0.2, threshold * 0.5)
        sig = np.where((wt > 0.25) & (mv > th) & (f["hurst"] > 0.50), 1,
                       np.where((wt > 0.25) & (mv < -th) & (f["hurst"] > 0.50), -1, 0)).astype(np.int8)
        ex_l = (mv < 0.0).astype(np.int8); ex_s = (mv > 0.0).astype(np.int8)
    elif family == "fft_cycle":
        fl = f["fft_low"]; mv = f["ret1_z"]; k = f["curv"]
        th = max(0.3, threshold * 0.5)
        sig = np.where((fl > 0.35) & (k > th) & (mv > 0.0), 1,
                       np.where((fl > 0.35) & (k < -th) & (mv < 0.0), -1, 0)).astype(np.int8)
        ex_l = (k < -th * 0.5).astype(np.int8); ex_s = (k > th * 0.5).astype(np.int8)
    elif family == "hurst_breakout":
        hu = f["hurst"]; hh = r["hh20"]; ll = r["ll20"]
        sig = np.where((hu > 0.52) & (c > hh), 1, np.where((hu > 0.52) & (c < ll), -1, 0)).astype(np.int8)
        ex_l = (c < r["ema20"]).astype(np.int8); ex_s = (c > r["ema20"]).astype(np.int8)
    elif family == "fpt_drift":
        pu = r["fpt_up"]
        band = min(0.28, max(0.08, threshold * 0.12))
        sig = np.where(pu > 0.5 + band, 1, np.where(pu < 0.5 - band, -1, 0)).astype(np.int8)
        ex_l, ex_s = build_probability_exit_signals(c, w=40, exit_thresh=0.35)
    elif family == "entropy_breakout":
        pe = f["perm_ent"]; hh = r["hh20"]; ll = r["ll20"]
        pe_max = min(0.99, max(0.75, 1.0 - threshold * 0.08))
        sig = np.where((pe < pe_max) & (c > hh), 1, np.where((pe < pe_max) & (c < ll), -1, 0)).astype(np.int8)
        ex_l = (pe > 0.96).astype(np.int8); ex_s = ex_l
    elif family == "wasserstein_shift":
        ws = f["wasserstein"]; mv = f["ret5_z"]
        th = max(0.4, threshold * 0.7)
        sig = np.where((ws > th) & (mv > 0.5), 1, np.where((ws > th) & (mv < -0.5), -1, 0)).astype(np.int8)
        ex_l = (mv < -0.3).astype(np.int8); ex_s = (mv > 0.3).astype(np.int8)
    elif family == "path_sig_momentum":
        la = f["levy_area"]
        th = max(0.2, threshold * 0.4)
        up = (la > th) & (np.roll(la, 1) <= th); dn = (la < -th) & (np.roll(la, 1) >= -th)
        up[0] = False; dn[0] = False
        sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
        ex_l = (la < 0.0).astype(np.int8); ex_s = (la > 0.0).astype(np.int8)
    elif family == "stat_arb_real_yield":
        z = f["ols_dfii10_z"]
        th = max(0.8, threshold)
        sig = np.where(z < -th, 1, np.where(z > th, -1, 0)).astype(np.int8)
        ex_l = (z > 0.0).astype(np.int8); ex_s = (z < 0.0).astype(np.int8)
    elif family == "stat_arb_dxy":
        z = f["ols_dxy_z"]
        th = max(0.8, threshold)
        sig = np.where(z < -th, 1, np.where(z > th, -1, 0)).astype(np.int8)
        ex_l = (z > 0.0).astype(np.int8); ex_s = (z < 0.0).astype(np.int8)
    elif family == "micro_clv_rev":
        clv = f["clv"]; wa = f["wick_asym"]; iz = f["kalman_iz"]
        th = max(0.6, threshold * 0.8)
        sig = np.where((iz < -th) & (wa > 0.08) & (clv > 0.1), 1,
                       np.where((iz > th) & (wa < -0.08) & (clv < -0.1), -1, 0)).astype(np.int8)
        ex_l = (clv < -0.6).astype(np.int8); ex_s = (clv > 0.6).astype(np.int8)
    elif family == "ema_cross":
        if lookback is not None:
            lb_e = max(6, int(lookback))
            fast = max(5, lb_e // 3)
            ef = ema(c, fast)
            es = ema(c, lb_e)
            up, dn = _crossover(ef, es)
            sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
            ex_l = (ef < es).astype(np.int8); ex_s = (ef > es).astype(np.int8)
            sig[:min(n, lb_e + 5)] = 0
        else:
            up, dn = _crossover(r["ema12"], r["ema50"])
            sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
            ex_l = (r["ema12"] < r["ema50"]).astype(np.int8); ex_s = (r["ema12"] > r["ema50"]).astype(np.int8)
    elif family == "macd_mom":
        up, dn = _crossover(r["macd_l"], r["macd_s"])
        sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
        ex_l = (r["macd_h"] < 0.0).astype(np.int8); ex_s = (r["macd_h"] > 0.0).astype(np.int8)
    elif family == "rsi_reversion":
        rs = r["rsi14"]
        ob = min(82.0, 62.0 + threshold * 6.0)
        os_ = max(18.0, 38.0 - threshold * 6.0)
        sig = np.where(rs < os_, 1, np.where(rs > ob, -1, 0)).astype(np.int8)
        ex_l = (rs > 55.0).astype(np.int8); ex_s = (rs < 45.0).astype(np.int8)
    elif family == "donchian_breakout":
        if lookback is not None:
            lb_d = max(2, int(lookback))
            hh, ll = donchian(bank.bars.high, bank.bars.low, lb_d)
            mid_ma = sma(c, lb_d)
            sig = np.where(c > hh, 1, np.where(c < ll, -1, 0)).astype(np.int8)
            ex_l = (c < mid_ma).astype(np.int8); ex_s = (c > mid_ma).astype(np.int8)
            sig[:min(n, lb_d + 5)] = 0
        else:
            hh = r["hh20"]; ll = r["ll20"]
            sig = np.where(c > hh, 1, np.where(c < ll, -1, 0)).astype(np.int8)
            ex_l = (c < r["sma20"]).astype(np.int8); ex_s = (c > r["sma20"]).astype(np.int8)
    elif family == "donchian_40":
        hh = r["hh40"]; ll = r["ll40"]
        sig = np.where(c > hh, 1, np.where(c < ll, -1, 0)).astype(np.int8)
        ex_l = (c < r["ema20"]).astype(np.int8); ex_s = (c > r["ema20"]).astype(np.int8)
    elif family == "zscore_mr":
        lb_z = max(2, int(lookback) if lookback is not None else 20)
        s_c = pd.Series(c)
        mu = s_c.rolling(lb_z).mean().to_numpy(np.float64)
        sd = s_c.rolling(lb_z).std(ddof=0).to_numpy(np.float64)
        sd_ok = np.isfinite(sd) & (sd > 1e-12)
        z = np.where(sd_ok, (c - np.nan_to_num(mu, nan=0.0)) / np.where(sd_ok, sd, 1.0), 0.0)
        z_th = float(threshold if threshold is not None else 2.0)
        sig = np.where(z < -z_th, 1, np.where(z > z_th, -1, 0)).astype(np.int8)
        ex_l = (z >= 0.0).astype(np.int8); ex_s = (z <= 0.0).astype(np.int8)
        sig[:min(n, lb_z + 5)] = 0
    elif family == "bb_reversion":
        pb = r["bb_pctb"]
        pad = max(0.0, (threshold - 1.0) * 0.08)
        sig = np.where(pb < -pad, 1, np.where(pb > 1.0 + pad, -1, 0)).astype(np.int8)
        ex_l = (pb > 0.5).astype(np.int8); ex_s = (pb < 0.5).astype(np.int8)
    elif family == "ichimoku_trend":
        cloud_top = np.maximum(r["span_a"], r["span_b"])
        cloud_bot = np.minimum(r["span_a"], r["span_b"])
        up, dn = _crossover(r["tenkan"], r["kijun"])
        sig = np.where(up & (c > cloud_top), 1, np.where(dn & (c < cloud_bot), -1, 0)).astype(np.int8)
        ex_l = (r["tenkan"] < r["kijun"]).astype(np.int8); ex_s = (r["tenkan"] > r["kijun"]).astype(np.int8)
    elif family == "psar_trend":
        pd_ = r["psar_dir"]
        up = (pd_ == 1) & (np.roll(pd_, 1) == -1); dn = (pd_ == -1) & (np.roll(pd_, 1) == 1)
        up[0] = False; dn[0] = False
        sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
        ex_l = (pd_ == -1).astype(np.int8); ex_s = (pd_ == 1).astype(np.int8)
    elif family == "stoch_rev":
        sk = r["stoch_k"]; sd = r["stoch_d"]
        up, dn = _crossover(sk, sd)
        sig = np.where(up & (sk < 30.0), 1, np.where(dn & (sk > 70.0), -1, 0)).astype(np.int8)
        ex_l = (sk > 75.0).astype(np.int8); ex_s = (sk < 25.0).astype(np.int8)
    elif family == "pivot_bounce":
        s1 = r["s1"]; r1 = r["r1"]; vw = r["vwap"]
        sig = np.where((bank.bars.low <= s1) & (c > s1), 1,
                       np.where((bank.bars.high >= r1) & (c < r1), -1, 0)).astype(np.int8)
        ex_l = (c > vw).astype(np.int8); ex_s = (c < vw).astype(np.int8)
    elif family == "engulfing_confirm":
        en = r["eng"]; d = r["rsi_div"]
        sig = np.where((en == 1) & ((c < r["sma20"]) | (d == 1)), 1,
                       np.where((en == -1) & ((c > r["sma20"]) | (d == -1)), -1, 0)).astype(np.int8)
        ex_l = (en == -1).astype(np.int8); ex_s = (en == 1).astype(np.int8)
    elif family == "rsi_divergence":
        sig = r["rsi_div"].astype(np.int8)
        ex_l = (r["rsi14"] > 60.0).astype(np.int8); ex_s = (r["rsi14"] < 40.0).astype(np.int8)
    elif family in PHASE3_ALPHA_REGISTRY:
        sig_a, ex_lb, ex_sb = compute_phase3_alpha(bank.bars, family, threshold=threshold)
        sig = sig_a
        ex_l = ex_lb.astype(np.int8)
        ex_s = ex_sb.astype(np.int8)
    elif family in PHASE5_ALPHA_REGISTRY:
        sig_a, ex_lb, ex_sb = compute_phase5_alpha(
            bank.bars, family, threshold=threshold,
            dxy=r.get("dxy"), dfii10=r.get("dfii10"), dgs10=r.get("dgs10"), vix=r.get("vix"),
        )
        sig = sig_a
        ex_l = ex_lb.astype(np.int8)
        ex_s = ex_sb.astype(np.int8)
    elif family in PHASE11_ALPHA_REGISTRY:
        sig_a, ex_lb, ex_sb = compute_phase11_alpha(bank.bars, family, threshold=threshold)
        sig = sig_a
        ex_l = ex_lb.astype(np.int8)
        ex_s = ex_sb.astype(np.int8)
    elif family == "symbolic_gp" and expr_dict is not None:
        node = ExprNode.from_dict(expr_dict)
        val = eval_expr(node, f, n)
        th = max(0.1, threshold)
        # Edge-trigger crossings prevent spamming every bar inside a flat zone
        up = (val > th) & (np.roll(val, 1) <= th)
        dn = (val < -th) & (np.roll(val, 1) >= -th)
        up[0] = False; dn[0] = False
        sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
        ex_l = (val < 0.0).astype(np.int8); ex_s = (val > 0.0).astype(np.int8)

    # Zero out initial warmup region safely (first 120 bars)
    warm = min(120, n // 4)
    sig[:warm] = 0
    return (
        np.ascontiguousarray(sig, dtype=np.int8),
        np.ascontiguousarray(ex_l, dtype=np.int8),
        np.ascontiguousarray(ex_s, dtype=np.int8),
    )


def get_cached_sl(bank: FeatureBank, model_name: str, param: float, lookback: int = 20) -> np.ndarray:
    key = (model_name, round(float(param), 4), int(lookback))
    if key not in bank.sl_cache:
        bank.sl_cache[key] = compute_sl_distance(
            bank.bars, model_name, float(param), atr_cache=bank.atr_cache,
            regime_id=bank.regime_id, lookback=lookback, min_sl=bank.min_sl_dist,
        )
    return bank.sl_cache[key]


def compile_genome(
    genome: StrategyGenome,
    bank: FeatureBank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, SimParams]:
    """Compile a StrategyGenome into contiguous simulator arrays + SimParams."""
    n = len(bank.bars)
    em = genome.entry_model
    family = str(em.get("family", "ema_cross"))
    default_th = 2.0 if family == "zscore_mr" else 1.2
    raw_th = em.get("threshold", em.get("z_thresh", default_th) if family == "zscore_mr" else default_th)
    thresh = float(raw_th if raw_th is not None else default_th)
    expr_dict = em.get("expr")
    lb_raw = em.get("lookback")
    lb = int(lb_raw) if lb_raw is not None else None
    sig, ex_l, ex_s = compute_entry_signal(bank, family, thresh, expr_dict, lookback=lb)

    # Session filter
    sess_name = str(genome.session_filter.get("session", "ALL_NON_ROLLOVER"))
    mask = bank.sessions.get(sess_name, np.ones(n, dtype=bool)).copy()

    # Market regime gate
    mr = genome.market_regime
    regime_tf = str(genome.timeframe.get("regime_tf", bank.tf))
    reg_arr = bank.htf_regime_by_tf.get(regime_tf, bank.regime_id)
    if mr.get("enabled", False):
        allowed = str(mr.get("allowed", "TREND"))
        if allowed == "NON_SHOCK":
            mask &= (reg_arr != 5) & (reg_arr != 7)
        elif allowed in REGIME_NAME_TO_ID:
            rid = REGIME_NAME_TO_ID[allowed]
            mask &= (reg_arr == rid)

    # Confirmation filters
    f = bank.feats
    r = bank.raw
    allow_l = bool(genome.long_conditions.get("enabled", True))
    allow_s = bool(genome.short_conditions.get("enabled", True))
    dir_long_mask = mask.copy()
    dir_short_mask = mask.copy()

    for cf in genome.confirmation_filters:
        if not cf.get("enabled", True):
            continue
        kind = cf.get("kind", "")
        if kind == "adx_min":
            ok = np.nan_to_num(r["adx14"], nan=0.0) >= float(cf.get("val", 20.0))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "entropy_max":
            ok = f["perm_ent"] <= float(cf.get("val", 0.90))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "hurst_gt":
            ok = f["hurst"] >= float(cf.get("val", 0.52))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "hurst_lt":
            ok = f["hurst"] <= float(cf.get("val", 0.48))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "bocpd_stable":
            ok = f["bocpd_cp"] < float(cf.get("val", 0.30))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "htf_trend_align":
            htf_n = str(cf.get("tf", "4H"))
            ht = bank.htf_trend_by_tf.get(htf_n, f["htf_trend_z"])
            dir_long_mask &= (ht > 0.0)
            dir_short_mask &= (ht < 0.0)
        elif kind == "macro_dxy_align":
            # Gold inversely correlated with strong USD surges
            dc = f["dxy_chg"]
            dir_long_mask &= (dc <= 0.25)
            dir_short_mask &= (dc >= -0.25)
        elif kind == "low_jump":
            ok = f["jump_ratio"] < float(cf.get("val", 0.40))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "low_algo_crowding":
            ok = np.abs(f["algo_crowding_sync"]) <= float(cf.get("val", 0.70))
            dir_long_mask &= ok; dir_short_mask &= ok
        elif kind == "high_flow_toxicity":
            ok = f["vpin_toxicity_z"] >= float(cf.get("val", 0.50))
            dir_long_mask &= ok; dir_short_mask &= ok

    if not allow_l:
        dir_long_mask[:] = False
    if not allow_s:
        dir_short_mask[:] = False

    sig_out = np.where((sig == 1) & dir_long_mask, 1, np.where((sig == -1) & dir_short_mask, -1, 0)).astype(np.int8)

    # Stop loss
    sl_m = genome.stop_loss_model
    sl_dist = get_cached_sl(
        bank,
        str(sl_m.get("model", "atr")),
        float(sl_m.get("param", 1.5)),
        int(sl_m.get("lookback", 14)),
    )

    # Exit / Take profit / Position / Risk params
    tpm = genome.take_profit_model
    exm = genome.exit_model
    pm = genome.position_management
    rm = genome.risk_management
    tp_r = float(tpm.get("tp_r", 2.0)) if tpm.get("enabled", True) else 0.0

    params = SimParams(
        initial_capital=float(rm.get("initial_capital", 100_000.0)),
        risk_pct=float(rm.get("risk_pct", 0.01)),
        leverage=float(rm.get("leverage", 30.0)),
        order_type=int(pm.get("order_type", 0)),
        order_offset_atr=float(pm.get("order_offset_atr", 0.0)),
        tp_r=tp_r,
        partial_tp_r=float(exm.get("partial_tp_r", 0.0)) if exm.get("partial_enabled", False) else 0.0,
        partial_tp_frac=float(exm.get("partial_tp_frac", 0.0)) if exm.get("partial_enabled", False) else 0.0,
        be_trigger_r=float(exm.get("be_trigger_r", 0.0)) if exm.get("be_enabled", False) else 0.0,
        be_offset_r=float(exm.get("be_offset_r", 0.05)) if exm.get("be_enabled", False) else 0.0,
        be_on_partial=1 if exm.get("be_on_partial", False) else 0,
        trail_mult=float(exm.get("trail_mult", 0.0)) if exm.get("trail_enabled", False) else 0.0,
        trail_start_r=float(exm.get("trail_start_r", 0.0)) if exm.get("trail_enabled", False) else 0.0,
        max_hold_bars=int(exm.get("max_hold_bars", 0)) if exm.get("time_enabled", False) else 0,
        use_signal_exit=1 if exm.get("use_signal_exit", False) else 0,
        use_regime_exit=1 if exm.get("use_regime_exit", False) else 0,
        cooldown_bars=int(pm.get("cooldown_bars", 0)),
        allow_long=1 if allow_l else 0,
        allow_short=1 if allow_s else 0,
        min_sl_dist=float(rm.get("min_sl_dist", bank.min_sl_dist)),
    )
    return sig_out, sl_dist, ex_l, ex_s, reg_arr, params
