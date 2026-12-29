"""Google Colab v6 — Self-Bootstrapping 37-Family Multi-Asset FP32 GPU Strategy Factory (1B-100B Scale).

Major v6 upgrades (100% backwards-compatible with v4/v5 signatures & SQLite cache):
  - Asset-class-aware Discovery min Sharpe (`default_min_sharpe_for_symbol`):
    FX_Major/FX_Carry/Metals=0.45, US_Index/Energy=0.60, Crypto=0.85 (fallback=0.55).
  - Class-balanced Round 2+ refinement target selection so Crypto never crowds out FX,
    Metals, Energy, or US Indices.
  - Native 3-round autonomous self-training loop (`rounds=3`): Round 1 broad 37-family
    sweep, Round 2 dense lookback/threshold/SL/TP refinement, Round 3 `0.05`-step ATR/pct
    SL micro-refinement with denser TP/BE/Trail exits around top class-balanced winners.
  - Lightweight `colab_live_summary.json` written after EVERY completed chunk in Rounds 1-3
    for instant 1-second live progress monitoring without downloading `.sqlite`.
  - Optional Phase 6 `simulate_causal_self_healing_meta_brain` audit hook in Cell 4.

Core FP32 engine features (v3-v5):
  - FP32 fused CUDA kernel (`xau_fp32_prop_sweep_kernel`): up to ~32x faster than FP64
    on Colab T4 / L4 GPUs (~2x on A100), evaluating (n_sig x n_sl x n_exit) in one launch.
  - Exact jump-table-invariant Welford daily-realized Sharpe inside CUDA (O(1) zero-day
    update across skipped quiet days and early tail exits, future-proof 32-year accumulator).
  - Full 11-asset coverage (`XAUUSD` + 10 multi-asset instruments across Metals, FX Carry,
    FX Majors, US Indices, Energy, Crypto) with `cost_in_bps=0` or `cost_in_bps=1` matching
    `xau_factory/data/asset_registry.py`.
  - All 25 timeframes: micro-scalp `1m..12m` + intraday/swing `15m..1D`.
  - Vectorized 2D `(3x3 SL x Exit)` neighborhood plateau anti-overfitting filter rejecting
    isolated needle spikes and checkpointing top plateaus to Google Drive SQLite.
  - Seamless Drive-cached auto-downloader (`ensure_colab_datasets`) for BOTH `XAUUSD`
    (`build_sealed_dataset.py` or HistData-only fast fallback) AND all 10 multi-asset
    datasets (`crypto`, `fx_carry`, `fx_major`, `indices_oil`) with Binance Vision fallback.
  - Built-in CPU Exact Decimal parity verifier + Discovery-only causal regime & EXP3
    adaptive summary (`verify_plateau_hits_exact_decimal_and_causal_exp3`) and CPU FP32
    reference mirror (`run_cpu_fp32_reference_single`) + `--self-test` suite.

IMPORTANT:
  FP32 GPU runs are ultra-fast *Discovery-only* (`<= 2021-12-31 UTC`) sweeps. Always verify
  finalists against Exact Decimal + CPCV/PBO + DSR(true cumulative N_trials) + untouched
  OOS/Holdout & PAPER_ONLY forward audit before risking challenge fees or real capital.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

GITHUB_REPO_URL = "https://github.com/omerasik/project-xau-autonomous-factory.git"
DEFAULT_DISCOVERY_END_UTC = "2021-12-31 23:59:59"

ALL_25_TIMEFRAMES: dict[str, int] = {
    "1m": 1, "2m": 2, "3m": 3, "4m": 4, "5m": 5, "6m": 6, "7m": 7, "8m": 8,
    "9m": 9, "10m": 10, "11m": 11, "12m": 12, "15m": 15,
    "20m": 20, "25m": 25, "30m": 30, "45m": 45,
    "1H": 60, "2H": 120, "3H": 180, "4H": 240, "6H": 360, "8H": 480, "12H": 720, "1D": 1440,
}
ALL_19_TIMEFRAMES = ALL_25_TIMEFRAMES

SCALP_TIMEFRAMES: tuple[str, ...] = (
    "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "10m", "11m", "12m",
)
SWING_TIMEFRAMES: tuple[str, ...] = (
    "30m", "45m", "1H", "2H", "3H", "4H", "6H", "8H", "12H", "1D",
)

MULTI_ASSET_GROUPS: dict[str, tuple[str, ...]] = {
    "crypto": ("BTCUSDT", "ETHUSDT"),
    "fx_carry": ("USDJPY", "GBPJPY", "AUDJPY"),
    "fx_major": ("EURUSD", "USDCAD"),
    "indices_oil": ("SPXUSD", "NSXUSD", "BCOUSD"),
}

ASSET_BASE_TF_MIN: dict[str, int] = {
    "XAUUSD": 1,
    "USDJPY": 1,
    "GBPJPY": 1,
    "AUDJPY": 1,
    "EURUSD": 1,
    "USDCAD": 1,
    "SPXUSD": 1,
    "NSXUSD": 1,
    "BCOUSD": 1,
    "BTCUSDT": 15,
    "ETHUSDT": 15,
}

# Realistic conservative multi-asset cost presets matching xau_factory/data/asset_registry.py
GPU_ASSET_COSTS: dict[str, dict[str, float | int]] = {
    "XAUUSD":  {"base_sp": 0.30,    "roll_sp": 0.75,    "slip": 0.15,    "comm": 0.07,    "swap_l": -0.055, "swap_s": 0.0,    "lev": 30.0, "min_sl": 0.10,   "in_bps": 0},
    "USDJPY":  {"base_sp": 0.007,   "roll_sp": 0.035,   "slip": 0.004,   "comm": 0.010,   "swap_l": 0.0,    "swap_s": -0.045, "lev": 30.0, "min_sl": 0.05,   "in_bps": 0},
    "GBPJPY":  {"base_sp": 0.015,   "roll_sp": 0.060,   "slip": 0.008,   "comm": 0.010,   "swap_l": 0.0,    "swap_s": -0.045, "lev": 30.0, "min_sl": 0.08,   "in_bps": 0},
    "AUDJPY":  {"base_sp": 0.011,   "roll_sp": 0.045,   "slip": 0.006,   "comm": 0.010,   "swap_l": 0.0,    "swap_s": -0.040, "lev": 30.0, "min_sl": 0.05,   "in_bps": 0},
    "EURUSD":  {"base_sp": 0.00005, "roll_sp": 0.00025, "slip": 0.00003, "comm": 0.00007, "swap_l": -0.025, "swap_s": 0.0,    "lev": 30.0, "min_sl": 0.0005, "in_bps": 0},
    "USDCAD":  {"base_sp": 0.00010, "roll_sp": 0.00035, "slip": 0.00004, "comm": 0.00009, "swap_l": -0.010, "swap_s": -0.020, "lev": 30.0, "min_sl": 0.0005, "in_bps": 0},
    "SPXUSD":  {"base_sp": 1.5,     "roll_sp": 4.0,     "slip": 1.0,     "comm": 0.5,     "swap_l": -0.055, "swap_s": 0.0,    "lev": 20.0, "min_sl": 1.0,    "in_bps": 1},
    "NSXUSD":  {"base_sp": 2.0,     "roll_sp": 5.0,     "slip": 1.5,     "comm": 0.5,     "swap_l": -0.055, "swap_s": 0.0,    "lev": 20.0, "min_sl": 2.0,    "in_bps": 1},
    "BCOUSD":  {"base_sp": 4.0,     "roll_sp": 10.0,    "slip": 2.5,     "comm": 1.0,     "swap_l": -0.040, "swap_s": -0.020, "lev": 20.0, "min_sl": 0.10,   "in_bps": 1},
    "BTCUSDT": {"base_sp": 3.0,     "roll_sp": 3.0,     "slip": 3.0,     "comm": 8.0,     "swap_l": -0.10,  "swap_s": 0.0,    "lev": 5.0,  "min_sl": 5.0,    "in_bps": 1},
    "ETHUSDT": {"base_sp": 3.5,     "roll_sp": 3.5,     "slip": 3.0,     "comm": 8.0,     "swap_l": -0.10,  "swap_s": 0.0,    "lev": 5.0,  "min_sl": 0.50,   "in_bps": 1},
}

SYMBOL_ASSET_CLASS: dict[str, str] = {
    "XAUUSD": "Metals",
    "USDJPY": "FX_Carry",
    "GBPJPY": "FX_Carry",
    "AUDJPY": "FX_Carry",
    "EURUSD": "FX_Major",
    "USDCAD": "FX_Major",
    "SPXUSD": "US_Index",
    "NSXUSD": "US_Index",
    "BCOUSD": "Energy",
    "BTCUSDT": "Crypto",
    "ETHUSDT": "Crypto",
}

ASSET_CLASS_MIN_SHARPE: dict[str, float] = {
    "FX_Major": 0.45,
    "FX_Carry": 0.45,
    "Metals": 0.45,
    "US_Index": 0.60,
    "Energy": 0.60,
    "Crypto": 0.85,
}


def default_min_sharpe_for_symbol(symbol: str) -> float:
    """Return asset-class-aware Discovery min Sharpe threshold (Colab v6).

    Balances 18y FX/Metals Discovery windows against shorter 5y Crypto windows
    whose Bailey-Lopez de Prado null lucky-max Sharpe is substantially higher.
    """
    cls = SYMBOL_ASSET_CLASS.get(str(symbol).upper())
    if cls is not None and cls in ASSET_CLASS_MIN_SHARPE:
        return ASSET_CLASS_MIN_SHARPE[cls]
    return 0.55

# Ultra-fast FP32 CUDA RawKernel (32x faster FP32 vs FP64 on Colab T4/L4!)
# `day_a` must be a contiguous 0..D-1 trading-day index so jump-skipped zero days
# are accounted for exactly in O(1) inside Welford daily Sharpe.
CUDA_FP32_PROP_KERNEL_SRC = r"""
extern "C" __global__
void xau_fp32_prop_sweep_kernel(
    const float*  __restrict__ open_a,
    const float*  __restrict__ high_a,
    const float*  __restrict__ low_a,
    const float*  __restrict__ close_a,
    const short*  __restrict__ year_a,
    const signed char* __restrict__ hour_a,
    const signed char* __restrict__ dow_a,
    const int*    __restrict__ day_a,
    const float*  __restrict__ atr_a,
    const signed char* __restrict__ sig_mat,   /* n_sig * n_bars */
    const int*    __restrict__ next_sig_mat,   /* n_sig * n_bars */
    const float*  __restrict__ sl_mat,         /* n_sl * n_bars */
    const float*  __restrict__ tp_arr,
    const float*  __restrict__ be_arr,
    const float*  __restrict__ ptp_arr,
    const float*  __restrict__ ptp_frac_arr,
    const float*  __restrict__ trail_arr,
    const int*    __restrict__ hold_arr,
    const signed char* __restrict__ adir_arr,  /* 0=both, 1=long only, -1=short only */
    const signed char* __restrict__ cd_arr,
    const int n_bars,
    const int n_sig,
    const int n_sl,
    const int n_exit,
    const int min_year,
    const int n_years,
    const float base_sp,
    const float roll_sp,
    const float slip,
    const float comm_rt,
    const float swap_l_daily,
    const float swap_s_daily,
    const float risk_pct,
    const float leverage,
    const float init_cap,
    const float min_sl_dist,
    const int   cost_in_bps,
    float* __restrict__ out_net_r,
    float* __restrict__ out_mdd_r,
    float* __restrict__ out_worst_day_r,
    float* __restrict__ out_sharpe,
    int*   __restrict__ out_trades,
    int*   __restrict__ out_yrs25,
    int*   __restrict__ out_yrs_pos
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long per_sig = (long long)n_sl * (long long)n_exit;
    long long total = (long long)n_sig * per_sig;
    if (idx >= total) return;

    int gi = (int)(idx / per_sig);
    long long rem = idx - (long long)gi * per_sig;
    int si = (int)(rem / n_exit);
    int ei = (int)(rem - (long long)si * n_exit);

    const signed char* sig_dir = sig_mat + (long long)gi * n_bars;
    const int* next_sig = next_sig_mat + (long long)gi * n_bars;
    const float* sl_arr = sl_mat + (long long)si * n_bars;

    const float tp_r = tp_arr[ei];
    const float be_tr = be_arr[ei];
    const float ptp_r = ptp_arr[ei];
    const float ptp_frac = ptp_frac_arr[ei];
    const float tr_m = trail_arr[ei];
    const int max_h = hold_arr[ei];
    const int adir = (int)adir_arr[ei];
    const int cd = (int)cd_arr[ei];
    const int has_tp = (tp_r > 0.0f);
    const int has_be = (be_tr > 0.0f);
    const int has_ptp = (ptp_r > 0.0f && ptp_frac > 0.0f && ptp_frac < 1.0f);
    const int has_tr = (tr_m > 0.0f);

    const float hcomm = 0.5f * comm_rt;
    const float base_hs = 0.5f * base_sp;
    const float roll_hs = 0.5f * roll_sp;
    const float bps = 1e-4f;

    float eq_r = 0.0f, peak_r = 0.0f, mdd_r = 0.0f;
    float worst_day_r = 0.0f, cur_day_r = 0.0f;
    int n_tr = 0;

    /* Online Welford daily realized-R Sharpe (exact under jump-table zero-day skips) */
    int d_n = 0;
    float d_mean = 0.0f, d_m2 = 0.0f;

    int in_pos = 0, pos_dir = 0, entry_bar = 0, partial_taken = 0, cd_until = 0;
    float entry_px = 0.0f, cur_sl = 0.0f, sl_dist = 0.0f, tp_px = 0.0f, ptp_px = 0.0f;
    float units_f = 0.0f, rem_frac = 1.0f, init_risk_f = 0.0f, rpnl = 0.0f, swap = 0.0f, best_fav = 0.0f;
    int last_day = -1;
    float last_close = 0.0f;

    float yr_acc[32];
    for (int y = 0; y < 32; ++y) yr_acc[y] = 0.0f;

    int b = 0;
    while (b < n_bars) {
        if (!in_pos && b >= cd_until) {
            int q = (b == 0) ? 0 : (b - 1);
            if (b == 0 || sig_dir[q] == 0) {
                int tgt = next_sig[q];
                if (tgt < 0) break;
                int jmp = tgt + 1;
                if (jmp >= n_bars) break;
                if (jmp > b) {
                    int nd = day_a[jmp - 1];
                    if (last_day == -1) {
                        if (nd > 0) d_n += nd;
                    } else if (nd != last_day) {
                        if (cur_day_r < worst_day_r) worst_day_r = cur_day_r;
                        d_n++;
                        float delta = cur_day_r - d_mean;
                        d_mean += delta / (float)d_n;
                        d_m2 += delta * (cur_day_r - d_mean);
                        cur_day_r = 0.0f;
                        int skip_z = nd - last_day - 1;
                        if (skip_z > 0) {
                            float n_old = (float)d_n;
                            int n_new = d_n + skip_z;
                            float fn_new = (float)n_new;
                            d_m2 += (d_mean * d_mean) * (n_old * (float)skip_z / fn_new);
                            d_mean *= (n_old / fn_new);
                            d_n = n_new;
                        }
                    }
                    last_day = nd;
                    last_close = close_a[jmp - 1];
                    b = jmp;
                }
            }
        }
        const float o = open_a[b], h = high_a[b], l = low_a[b], c = close_a[b];
        const int hr = (int)hour_a[b];
        const int did = day_a[b];
        const float hs_raw = (hr == 21 || hr == 22) ? roll_hs : base_hs;

        if (last_day != -1 && did != last_day) {
            if (cur_day_r < worst_day_r) worst_day_r = cur_day_r;
            d_n++;
            float delta = cur_day_r - d_mean;
            d_mean += delta / (float)d_n;
            d_m2 += delta * (cur_day_r - d_mean);
            cur_day_r = 0.0f;
            int skip_z = did - last_day - 1;
            if (skip_z > 0) {
                float n_old = (float)d_n;
                int n_new = d_n + skip_z;
                float fn_new = (float)n_new;
                d_m2 += (d_mean * d_mean) * (n_old * (float)skip_z / fn_new);
                d_mean *= (n_old / fn_new);
                d_n = n_new;
            }

            if (in_pos && b > entry_bar) {
                float mult = (dow_a[b - 1] == 2) ? 3.0f : 1.0f;
                swap += (units_f * rem_frac) * last_close * ((pos_dir > 0) ? swap_l_daily : swap_s_daily) * mult;
            }
        }

        if (!in_pos && b > 0 && b >= cd_until) {
            int ds = (int)sig_dir[b - 1];
            if (ds != 0 && (adir == 0 || adir == ds)) {
                float sd = sl_arr[b - 1];
                if (sd > 0.0f && isfinite(sd)) {
                    pos_dir = ds;
                    sl_dist = (sd < min_sl_dist) ? min_sl_dist : sd;
                    entry_bar = b;
                    entry_px = o;
                    cur_sl = entry_px - pos_dir * sl_dist;
                    tp_px = entry_px + pos_dir * tp_r * sl_dist;
                    ptp_px = entry_px + pos_dir * ptp_r * sl_dist;
                    float sc = cost_in_bps ? (entry_px * bps) : 1.0f;
                    float ec = (hs_raw + hcomm + slip) * sc;
                    float est_x = (base_hs + hcomm + slip) * sc;
                    float risk_oz = sl_dist + ec + est_x;
                    float u = (init_cap * risk_pct) / risk_oz;
                    float umax = (init_cap * leverage) / entry_px;
                    units_f = (u < umax) ? u : umax;
                    init_risk_f = units_f * risk_oz;
                    rem_frac = 1.0f;
                    rpnl = -ec * units_f;
                    swap = 0.0f;
                    best_fav = entry_px;
                    partial_taken = 0;
                    in_pos = 1;
                }
            }
        }

        if (in_pos) {
            int closed = 0, is_sl_like = 1;
            float ex_px = 0.0f;
            int ex_hr = hr, ex_b = b;
            if (b > entry_bar) {
                if (pos_dir > 0) {
                    if (o <= cur_sl) { ex_px = o; closed = 1; }
                    else if (has_tp && o >= tp_px) { ex_px = o; is_sl_like = 0; closed = 1; }
                } else {
                    if (o >= cur_sl) { ex_px = o; closed = 1; }
                    else if (has_tp && o <= tp_px) { ex_px = o; is_sl_like = 0; closed = 1; }
                }
            }
            if (!closed) {
                int sh = (pos_dir > 0) ? (l <= cur_sl) : (h >= cur_sl);
                int th = has_tp && ((pos_dir > 0) ? (h >= tp_px) : (l <= tp_px));
                int ph = has_ptp && (!partial_taken) && ((pos_dir > 0) ? (h >= ptp_px) : (l <= ptp_px));
                /* Conservative rule: SL first on same-bar ambiguity */
                if (sh) { ex_px = cur_sl; closed = 1; }
                else {
                    if (ph) {
                        float sc_p = cost_in_bps ? (ptp_px * bps) : 1.0f;
                        float coz_p = (hs_raw + hcomm) * sc_p;
                        float qp = units_f * ptp_frac;
                        rpnl += (ptp_px - entry_px) * (float)pos_dir * qp - coz_p * qp;
                        rem_frac -= ptp_frac;
                        partial_taken = 1;
                        float bl = entry_px + (float)pos_dir * 0.05f * sl_dist;
                        if ((pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl)) cur_sl = bl;
                    }
                    if (th) { ex_px = tp_px; is_sl_like = 0; closed = 1; }
                }
            }
            if (!closed) {
                if (b == n_bars - 1) { ex_px = c; closed = 1; }
                else if (max_h > 0 && (b - entry_bar + 1) >= max_h) {
                    ex_px = open_a[b + 1]; ex_hr = (int)hour_a[b + 1]; ex_b = b + 1; closed = 1;
                }
            }
            if (closed) {
                float ehs = (ex_hr == 21 || ex_hr == 22) ? roll_hs : base_hs;
                float sc_x = cost_in_bps ? (ex_px * bps) : 1.0f;
                float coz = (ehs + hcomm + (is_sl_like ? slip : 0.0f)) * sc_x;
                float qr = units_f * rem_frac;
                rpnl += (ex_px - entry_px) * (float)pos_dir * qr - coz * qr;
                float rv = (init_risk_f > 0.0f) ? ((rpnl + swap) / init_risk_f) : 0.0f;
                eq_r += rv;
                cur_day_r += rv;
                if (eq_r > peak_r) peak_r = eq_r;
                if (peak_r - eq_r > mdd_r) mdd_r = peak_r - eq_r;
                int yi = (int)year_a[ex_b] - min_year;
                if (yi >= 0 && yi < 32 && yi < n_years) yr_acc[yi] += rv;
                n_tr++;
                in_pos = 0;
                cd_until = ex_b + 1 + cd;
            } else {
                float av = atr_a[b];
                if (pos_dir > 0) {
                    if (h > best_fav) best_fav = h;
                    float fr = (best_fav - entry_px) / sl_dist;
                    if (has_be && fr >= be_tr) {
                        float bl = entry_px + 0.05f * sl_dist;
                        if (bl > cur_sl) cur_sl = bl;
                    }
                    if (has_tr && av > 0.0f) {
                        float tl = best_fav - tr_m * av;
                        if (tl > cur_sl) cur_sl = tl;
                    }
                } else {
                    if (l < best_fav) best_fav = l;
                    float fr = (entry_px - best_fav) / sl_dist;
                    if (has_be && fr >= be_tr) {
                        float bl = entry_px - 0.05f * sl_dist;
                        if (bl < cur_sl) cur_sl = bl;
                    }
                    if (has_tr && av > 0.0f) {
                        float tl = best_fav + tr_m * av;
                        if (tl < cur_sl) cur_sl = tl;
                    }
                }
            }
        }
        last_day = did;
        last_close = c;
        b++;
    }
    if (cur_day_r < worst_day_r) worst_day_r = cur_day_r;
    if (last_day != -1) {
        d_n++;
        float delta = cur_day_r - d_mean;
        d_mean += delta / (float)d_n;
        d_m2 += delta * (cur_day_r - d_mean);
        int end_day = (n_bars > 0) ? day_a[n_bars - 1] : last_day;
        int rem_z = end_day - last_day;
        if (rem_z > 0) {
            float n_old = (float)d_n;
            int n_new = d_n + rem_z;
            float fn_new = (float)n_new;
            d_m2 += (d_mean * d_mean) * (n_old * (float)rem_z / fn_new);
            d_mean *= (n_old / fn_new);
            d_n = n_new;
        }
    }
    float sh_ann = 0.0f;
    if (d_n > 20 && d_m2 > 1e-12f) {
        float sd = sqrtf(d_m2 / (float)(d_n - 1));
        if (sd > 1e-7f) sh_ann = (d_mean / sd) * 15.8745078f; /* sqrt(252) */
    }
    int y25 = 0, ypos = 0;
    for (int y = 0; y < n_years && y < 32; ++y) {
        if (yr_acc[y] >= 25.0f) y25++;
        if (yr_acc[y] > 0.0f) ypos++;
    }
    out_net_r[idx] = eq_r;
    out_mdd_r[idx] = mdd_r;
    out_worst_day_r[idx] = worst_day_r;
    out_sharpe[idx] = sh_ann;
    out_trades[idx] = n_tr;
    out_yrs25[idx] = y25;
    out_yrs_pos[idx] = ypos;
}
"""


def _to_contiguous_trading_day_idx(day_id: np.ndarray) -> np.ndarray:
    """Convert raw UTC epoch day_id array into contiguous 0..D-1 trading-day indices."""
    arr = np.asarray(day_id, dtype=np.int64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.int32)
    chg = np.empty(len(arr), dtype=np.int32)
    chg[0] = 0
    chg[1:] = (arr[1:] != arr[:-1]).astype(np.int32)
    return np.cumsum(chg, dtype=np.int32)


def build_gpu_massive_exit_grid(
    n_tp: int = 32,
    include_partial_tp: bool = False,
) -> dict[str, np.ndarray]:
    """Generate 8,192 (or 16,384+ with partial TP) diverse FP32 ORDER_MARKET exit configs."""
    tp_l, be_l, ptp_l, pf_l, tr_l, hd_l, ad_l, cd_l = [], [], [], [], [], [], [], []
    tps = np.linspace(0.5, 8.0, n_tp)
    ptp_opts = ((0.0, 0.0), (1.0, 0.5)) if include_partial_tp else ((0.0, 0.0),)
    for tp in tps:
        for ptp, pf in ptp_opts:
            for be in (0.0, 1.0, 1.5, 2.0):
                for tr in (0.0, 1.75, 2.5, 3.5):
                    for hd in (0, 24, 48, 96):
                        for ad in (0, 1, -1):
                            for cd in (0, 2):
                                if ad != 0 and cd != 0:
                                    continue
                                tp_l.append(float(tp))
                                be_l.append(float(be))
                                ptp_l.append(float(ptp))
                                pf_l.append(float(pf))
                                tr_l.append(float(tr))
                                hd_l.append(int(hd))
                                ad_l.append(int(ad))
                                cd_l.append(int(cd))
    return {
        "tp_r": np.array(tp_l, dtype=np.float32),
        "be_tr": np.array(be_l, dtype=np.float32),
        "ptp_r": np.array(ptp_l, dtype=np.float32),
        "ptp_frac": np.array(pf_l, dtype=np.float32),
        "trail": np.array(tr_l, dtype=np.float32),
        "hold": np.array(hd_l, dtype=np.int32),
        "allow_dir": np.array(ad_l, dtype=np.int8),
        "cooldown": np.array(cd_l, dtype=np.int8),
    }


def extract_exit_params(exits: dict[str, np.ndarray], ei: int) -> dict[str, float | int]:
    """Extract JSON-serializable exit parameters at exit index `ei`."""
    return {
        "tp_r": round(float(exits["tp_r"][ei]), 6),
        "be_tr": round(float(exits["be_tr"][ei]), 6),
        "ptp_r": round(float(exits["ptp_r"][ei]), 6),
        "ptp_frac": round(float(exits["ptp_frac"][ei]), 6),
        "trail": round(float(exits["trail"][ei]), 6),
        "hold": int(exits["hold"][ei]),
        "allow_dir": int(exits["allow_dir"][ei]),
        "cooldown": int(exits["cooldown"][ei]),
    }


def _build_next_sig_matrix(sig_mat: np.ndarray) -> np.ndarray:
    n_sig, n_bars = sig_mat.shape
    ns = np.full((n_sig, n_bars), -1, dtype=np.int32)
    for gi in range(n_sig):
        row = sig_mat[gi]
        out = ns[gi]
        last = -1
        for i in range(n_bars - 1, -1, -1):
            if row[i] != 0:
                last = i
            out[i] = last
    return ns


def compute_causal_atr14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Strictly causal 14-bar simple ATR with zero wrap-around lookahead."""
    h64 = np.asarray(h, dtype=np.float64)
    l64 = np.asarray(l, dtype=np.float64)
    c64 = np.asarray(c, dtype=np.float64)
    if len(c64) == 0:
        return np.empty(0, dtype=np.float32)
    c_prev = np.empty_like(c64)
    c_prev[0] = c64[0]
    c_prev[1:] = c64[:-1]
    tr = np.maximum(h64 - l64, np.maximum(np.abs(h64 - c_prev), np.abs(l64 - c_prev)))
    tr[0] = h64[0] - l64[0]
    return pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy(np.float32)


def _compute_single_signal(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    sig_spec: dict[str, Any],
) -> np.ndarray:
    """Compute one strictly causal int8 signal array from a declarative `sig_spec`."""
    fam = str(sig_spec["family"])
    lb = int(sig_spec["lookback"])
    n = len(c)
    s_h = pd.Series(np.asarray(h, dtype=np.float64))
    s_l = pd.Series(np.asarray(l, dtype=np.float64))
    s_c = pd.Series(np.asarray(c, dtype=np.float64))
    c64 = s_c.to_numpy(np.float64)

    if fam == "donchian_breakout":
        hh = s_h.shift(1).rolling(lb).max().to_numpy(np.float64)
        ll = s_l.shift(1).rolling(lb).min().to_numpy(np.float64)
        sig = np.where(c64 > hh, 1, np.where(c64 < ll, -1, 0)).astype(np.int8)
    elif fam == "ema_cross":
        fast = int(sig_spec.get("fast", max(5, lb // 3)))
        ef = s_c.ewm(span=fast, adjust=False).mean().to_numpy(np.float64)
        es = s_c.ewm(span=lb, adjust=False).mean().to_numpy(np.float64)
        ef_prev = np.empty_like(ef)
        es_prev = np.empty_like(es)
        ef_prev[0] = np.nan
        es_prev[0] = np.nan
        ef_prev[1:] = ef[:-1]
        es_prev[1:] = es[:-1]
        sig = np.where(
            (ef > es) & (ef_prev <= es_prev),
            1,
            np.where((ef < es) & (ef_prev >= es_prev), -1, 0),
        ).astype(np.int8)
    elif fam == "zscore_mr":
        z_thresh = float(sig_spec.get("z_thresh", 2.0))
        mu = s_c.rolling(lb).mean().to_numpy(np.float64)
        sd = s_c.rolling(lb).std(ddof=0).to_numpy(np.float64)
        z = np.where(sd > 1e-12, (c64 - mu) / np.maximum(sd, 1e-12), 0.0)
        sig = np.where(z < -z_thresh, 1, np.where(z > z_thresh, -1, 0)).astype(np.int8)
    else:
        raise ValueError(f"Unknown Colab signal family: {fam}")

    warmup = min(n, lb + 5)
    sig[:warmup] = 0
    return sig


def build_colab_signal_bank(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    lookbacks: Sequence[int] = (10, 14, 20, 28, 40, 55, 80, 120, 160),
    include_zscore_mr: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build strictly causal multi-family int8 signal matrix + metadata specs."""
    rows: list[np.ndarray] = []
    specs: list[dict[str, Any]] = []
    for lb in lookbacks:
        lb_i = int(lb)
        spec_d = {"family": "donchian_breakout", "lookback": lb_i}
        rows.append(_compute_single_signal(h, l, c, spec_d))
        specs.append(spec_d)

        spec_e = {"family": "ema_cross", "lookback": lb_i, "fast": max(5, lb_i // 3)}
        rows.append(_compute_single_signal(h, l, c, spec_e))
        specs.append(spec_e)

        if include_zscore_mr:
            spec_z = {"family": "zscore_mr", "lookback": lb_i, "z_thresh": 2.0}
            rows.append(_compute_single_signal(h, l, c, spec_z))
            specs.append(spec_z)

    return np.ascontiguousarray(np.vstack(rows), dtype=np.int8), specs


def build_colab_sl_matrix(
    c: np.ndarray,
    atr: np.ndarray,
    min_sl: float,
    n_atr: int = 24,
    n_pct: int = 8,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build FP32 stop-loss distance matrix (ATR multiples + % close) + specs."""
    atr32 = np.asarray(atr, dtype=np.float32)
    c32 = np.asarray(c, dtype=np.float32)
    min_sl32 = np.float32(min_sl)
    rows: list[np.ndarray] = []
    specs: list[dict[str, Any]] = []
    for m in np.linspace(0.6, 5.0, n_atr):
        mf = round(float(m), 6)
        rows.append(np.maximum(atr32 * np.float32(mf), min_sl32))
        specs.append({"type": "atr_mult", "value": mf})
    for p in np.linspace(0.4, 3.0, n_pct):
        pf = round(float(p), 6)
        rows.append(np.maximum(c32 * np.float32(pf / 100.0), min_sl32))
        specs.append({"type": "pct_close", "value": pf})
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32), specs


def reconstruct_signal_and_sl(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
    sig_spec: dict[str, Any],
    sl_spec: dict[str, Any],
    min_sl: float,
    bars_data: Any = None,
    repo_dir: str | Path | None = None,
    feature_bank: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reconstruct `(sig_dir, sl_dist)` for exact CPU verification (supports all 31 families)."""
    src = str(sig_spec.get("source", "native"))
    if src in ("phase3_alpha", "phase5_alpha", "vol_intelligence", "phase11_alpha", "xau_factory"):
        if repo_dir is not None and str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        if bars_data is None:
            raise ValueError(f"bars_data required to reconstruct source={src!r} signal {sig_spec}")
        fam = str(sig_spec["family"])
        th = float(sig_spec.get("threshold", 1.0))
        if src == "phase3_alpha":
            from xau_factory.features.phase3_alphas import compute_phase3_alpha
            sig_dir, _, _ = compute_phase3_alpha(bars_data, fam, threshold=th)
        elif src == "phase5_alpha":
            from xau_factory.features.phase5_alphas import compute_phase5_alpha
            sig_dir, _, _ = compute_phase5_alpha(bars_data, fam, threshold=th)
        elif src == "vol_intelligence":
            from xau_factory.features.volatility_intelligence import compute_vol_intelligence_alpha
            sig_dir, _, _ = compute_vol_intelligence_alpha(bars_data, fam, threshold=th)
        elif src == "phase11_alpha":
            from xau_factory.features.phase11_participant_alphas import compute_phase11_alpha
            sig_dir, _, _ = compute_phase11_alpha(bars_data, fam, threshold=th)
        else:
            from xau_factory.genome.compiler import build_feature_bank, compute_entry_signal
            fb = feature_bank
            if fb is None:
                fb = build_feature_bank(
                    bars_data, fred_df=None,
                    hmm_train_end_idx=max(150, len(bars_data) // 3),
                    htf_bars_map={"4H": bars_data, "1D": bars_data},
                    min_sl_dist=float(min_sl),
                )
            sig_dir, _, _ = compute_entry_signal(fb, fam, th)
        sig_dir = np.ascontiguousarray(sig_dir, dtype=np.int8)
    else:
        sig_dir = _compute_single_signal(h, l, c, sig_spec)

    sl_type = str(sl_spec["type"])
    val = float(sl_spec["value"])
    if sl_type == "atr_mult":
        sl_dist = np.maximum(np.asarray(atr, dtype=np.float32) * np.float32(val), np.float32(min_sl)).astype(np.float64)
    elif sl_type == "pct_close":
        sl_dist = np.maximum(np.asarray(c, dtype=np.float32) * np.float32(val / 100.0), np.float32(min_sl)).astype(np.float64)
    else:
        raise ValueError(f"Unknown sl_spec type: {sl_type}")
    return sig_dir, sl_dist


def resolve_asset_parquet_path(repo_dir: str | Path, symbol: str) -> Path:
    """Return canonical sealed Parquet path for any of the 11 Project XAU assets."""
    root = Path(repo_dir)
    sym = symbol.upper()
    if sym == "XAUUSD":
        return root / "data" / "sealed" / "xauusd_m1_utc.parquet"
    base_min = ASSET_BASE_TF_MIN.get(sym, 1)
    suffix = "15m_utc.parquet" if base_min == 15 else "m1_utc.parquet"
    return root / "data" / "sealed" / "multi_asset" / f"{sym}_{suffix}"


def build_sweep_targets(
    repo_dir: str | Path,
    profile: str = "quick_demo",
    symbols: Sequence[str] | None = None,
    timeframes: Sequence[str] | None = None,
) -> list[tuple[str, str, Path]]:
    """Build valid `(symbol, timeframe, parquet_path)` sweep targets respecting base TF."""
    root = Path(repo_dir)
    all_11 = ("XAUUSD", "BTCUSDT", "ETHUSDT", "USDJPY", "GBPJPY", "AUDJPY", "EURUSD", "USDCAD", "SPXUSD", "NSXUSD", "BCOUSD")
    m1_9 = tuple(s for s in all_11 if ASSET_BASE_TF_MIN[s] == 1)

    if symbols is not None and timeframes is not None:
        raw_pairs = [(s.upper(), tf) for s in symbols for tf in timeframes]
    elif profile == "quick_demo":
        raw_pairs = [
            ("XAUUSD", "4H"),
            ("XAUUSD", "1H"),
            ("BTCUSDT", "4H"),
            ("BTCUSDT", "8H"),
            ("ETHUSDT", "4H"),
        ]
    elif profile == "scalp_2m_12m":
        sel_syms = tuple(s.upper() for s in symbols) if symbols is not None else m1_9
        raw_pairs = [(s, tf) for s in sel_syms for tf in SCALP_TIMEFRAMES]
    elif profile == "swing_30m_1d":
        sel_syms = tuple(s.upper() for s in symbols) if symbols is not None else all_11
        raw_pairs = [(s, tf) for s in sel_syms for tf in SWING_TIMEFRAMES]
    elif profile == "all_11_25tf_1b_100b":
        sel_syms = tuple(s.upper() for s in symbols) if symbols is not None else all_11
        raw_pairs = [(s, tf) for s in sel_syms for tf in ALL_25_TIMEFRAMES.keys()]
    else:
        raise ValueError(f"Unknown sweep profile: {profile}")

    targets: list[tuple[str, str, Path]] = []
    for sym, tf in raw_pairs:
        if sym not in GPU_ASSET_COSTS or tf not in ALL_25_TIMEFRAMES:
            continue
        if ALL_25_TIMEFRAMES[tf] < ASSET_BASE_TF_MIN[sym]:
            continue
        targets.append((sym, tf, resolve_asset_parquet_path(root, sym)))
    return targets


def resample_parquet_discovery(
    pq_path: str | Path,
    tf: str,
    disc_end_utc: str = DEFAULT_DISCOVERY_END_UTC,
) -> tuple[dict[str, np.ndarray], Any]:
    """Load sealed Parquet strictly inside Discovery (`<= disc_end_utc`) and resample to `tf`.

    Returns `(bars_dict_fp32, bar_data)` where `bar_data` is `xau_factory.data.timeframes.BarData`
    if `xau_factory` is importable (else `None`).
    """
    tf_min = ALL_25_TIMEFRAMES[tf]
    disc_cut = int(pd.Timestamp(disc_end_utc, tz="UTC").value)
    df = pd.read_parquet(pq_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
    df = df.loc[df["ts_ns"] <= disc_cut].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No Discovery bars <= {disc_end_utc} in {pq_path}")

    ts_m1 = df["ts_ns"].to_numpy(np.int64)
    o_m1 = df["open"].to_numpy(np.float64)
    h_m1 = df["high"].to_numpy(np.float64)
    l_m1 = df["low"].to_numpy(np.float64)
    c_m1 = df["close"].to_numpy(np.float64)
    v_m1 = df["volume"].to_numpy(np.float64)

    bar_data = None
    try:
        from xau_factory.data.timeframes import resample_from_m1
        bar_data = resample_from_m1(ts_m1, o_m1, h_m1, l_m1, c_m1, v_m1, tf)
        o, h, l, c = bar_data.open, bar_data.high, bar_data.low, bar_data.close
        year = bar_data.year.astype(np.int16)
        hour_utc = bar_data.hour_utc.astype(np.int8)
        dow = bar_data.dow.astype(np.int8)
        day_id = bar_data.day_id.astype(np.int32)
    except ImportError:
        bucket_ns = np.int64(tf_min) * 60 * 1_000_000_000
        b_id = ts_m1 // bucket_ns
        chg = np.empty(len(b_id), dtype=bool)
        chg[0] = True
        chg[1:] = b_id[1:] != b_id[:-1]
        st = np.flatnonzero(chg)
        en = np.empty_like(st)
        en[:-1] = st[1:]
        en[-1] = len(b_id)
        o = o_m1[st]
        c = c_m1[en - 1]
        h = np.maximum.reduceat(h_m1, st)
        l = np.minimum.reduceat(l_m1, st)
        ts = b_id[st] * bucket_ns
        dt = pd.to_datetime(ts, unit="ns", utc=True)
        year = dt.year.to_numpy(np.int16)
        hour_utc = dt.hour.to_numpy(np.int8)
        dow = dt.day_of_week.to_numpy(np.int8)
        day_id = (ts // 86_400_000_000_000).astype(np.int32)

    atr = compute_causal_atr14(h, l, c)
    bars_dict = {
        "open": o.astype(np.float32),
        "high": h.astype(np.float32),
        "low": l.astype(np.float32),
        "close": c.astype(np.float32),
        "atr": atr,
        "year": year,
        "hour_utc": hour_utc,
        "dow": dow,
        "day_id": day_id,
    }
    return bars_dict, bar_data


def build_xauusd_histdata_fast(repo_dir: str | Path) -> dict[str, Any]:
    """Build sealed XAUUSD M1 UTC (2009-2026) via HistData only (faster than full HF+HistData)."""
    root = Path(repo_dir)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from xau_factory.data.ingest_histdata import fetch_and_build_histdata_parquet
    from xau_factory.data.timezone_audit import build_sealed_xau_dataset

    raw_hd = root / "data" / "raw" / "histdata"
    sealed_dir = root / "data" / "sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    hd_parquet = raw_hd / "histdata_xauusd_m1_utc.parquet"
    if not hd_parquet.exists():
        fetch_and_build_histdata_parquet(raw_hd, hd_parquet, years=range(2009, 2026), include_2026_months=True)
    return build_sealed_xau_dataset(
        hd_parquet=hd_parquet,
        hf_parquet=None,
        sealed_out=sealed_dir / "xauusd_m1_utc.parquet",
        audit_out=sealed_dir / "data_audit.json",
        manifest_out=sealed_dir / "manifest.json",
    )


def _download_binance_vision_15m(repo_dir: str | Path, symbol: str) -> dict[str, Any]:
    """Resilient Binance public data fallback (`data-api.binance.vision`) for US Colab IPs."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import requests

    root = Path(repo_dir)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from xau_factory.data.asset_registry import ASSET_SPECS, MULTI_SEALED_DIR
    from xau_factory.data.ingest_multi_asset import _clean_ohlcv
    from xau_factory.data.timezone_audit import sha256_file

    spec = ASSET_SPECS[symbol.upper()]
    url = "https://data-api.binance.vision/api/v3/klines"
    start_ms = int(pd.Timestamp(f"{spec.start_year}-08-17 00:00:00", tz="UTC").value // 1_000_000)
    end_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    sess = requests.Session()
    rows: list[tuple[int, float, float, float, float, float]] = []
    cur = start_ms
    step_ms = 15 * 60 * 1000
    t0 = time.perf_counter()
    reqs = 0
    while cur < end_ms:
        batch = None
        for attempt in range(4):
            try:
                r = sess.get(
                    url,
                    params={"symbol": spec.symbol, "interval": "15m", "startTime": cur, "limit": 1000},
                    timeout=20,
                )
                r.raise_for_status()
                batch = r.json()
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Binance Vision {spec.symbol} failed at {cur}: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))
        if not batch:
            break
        for k in batch:
            rows.append((int(k[0]) * 1_000_000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])))
        nxt = int(batch[-1][0]) + step_ms
        if nxt <= cur:
            break
        cur = nxt
        reqs += 1
        if len(batch) < 1000:
            break
        if reqs % 50 == 0:
            time.sleep(0.1)

    df = pd.DataFrame(rows, columns=["ts_ns", "open", "high", "low", "close", "volume"])
    if len(df) > 1:
        df = df.iloc[:-1].copy()
    df = _clean_ohlcv(df)

    out_path = resolve_asset_parquet_path(root, spec.symbol)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_path, compression="zstd", compression_level=3)
    ts_arr = df["ts_ns"].to_numpy(np.int64)
    yrs = pd.to_datetime(ts_arr, unit="ns", utc=True).year
    audit = {
        "symbol": spec.symbol,
        "asset_class": spec.asset_class,
        "source": "binance_vision_15m",
        "base_tf_minutes": spec.base_tf_minutes,
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "total_bars": int(len(df)),
        "min_utc": str(pd.Timestamp(int(ts_arr[0]), unit="ns", tz="UTC")),
        "max_utc": str(pd.Timestamp(int(ts_arr[-1]), unit="ns", tz="UTC")),
        "calendar_years_count": int(yrs.nunique()),
        "price_min": float(df["low"].min()),
        "price_max": float(df["high"].max()),
        "strictly_increasing_utc": bool(np.all(np.diff(ts_arr) > 0)),
        "tz_rule_chosen": "NATIVE_UTC_BINANCE_VISION",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (MULTI_SEALED_DIR / f"{spec.symbol}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[SEALED:{spec.symbol}] (Binance Vision fallback) {audit['total_bars']:,} 15m bars in {audit['elapsed_sec']}s")
    return audit


def ensure_colab_datasets(
    repo_dir: str | Path,
    drive_cache: str | Path,
    download_xauusd: bool = True,
    xauusd_mode: str = "full",
    groups: Sequence[str] = ("crypto", "fx_carry", "fx_major", "indices_oil"),
) -> dict[str, Any]:
    """Seamlessly restore/download BOTH XAUUSD + all 10 multi-asset Parquets into Drive cache.

    Zero manual upload required:
      1. Restores any previously cached `xauusd_m1_utc.parquet` and `multi_asset/*.parquet`
         (plus `*_audit.json`) from Google Drive into the cloned repo.
      2. Downloads `XAUUSD` via `scripts/build_sealed_dataset.py` (mode='full') or
         `build_xauusd_histdata_fast` (mode='histdata_fast', also used as automatic fallback).
      3. Downloads all requested multi-asset groups (`crypto`, `fx_carry`, `fx_major`,
         `indices_oil`) via `scripts/build_multi_asset_datasets.py --group <grp>`, with
         automatic `data-api.binance.vision` fallback if `api.binance.com` is geo-blocked.
      4. Syncs newly downloaded sealed Parquets + audit manifests back to Google Drive.
    """
    root = Path(repo_dir)
    cache = Path(drive_cache)
    cache_multi = cache / "multi_asset"
    sealed_dir = root / "data" / "sealed"
    sealed_multi = sealed_dir / "multi_asset"
    cache.mkdir(parents=True, exist_ok=True)
    cache_multi.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)
    sealed_multi.mkdir(parents=True, exist_ok=True)

    # 1. Restore XAUUSD + multi-asset files from Drive cache (supports both nested & legacy flat layout)
    xau_dst = sealed_dir / "xauusd_m1_utc.parquet"
    for fname in ("xauusd_m1_utc.parquet", "data_audit.json", "manifest.json"):
        src = cache / fname
        dst = sealed_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[Drive -> Repo] Restored {fname}")

    for src_dir in (cache_multi, cache):
        for pat in ("*.parquet", "*_audit.json"):
            for fp in sorted(src_dir.glob(pat)):
                if fp.name == "xauusd_m1_utc.parquet":
                    continue
                dst = sealed_multi / fp.name
                if not dst.exists():
                    shutil.copy2(fp, dst)
                    print(f"[Drive -> Repo] Restored multi_asset/{fp.name}")

    # 2. Auto-download XAUUSD if requested & missing
    if download_xauusd and not xau_dst.exists():
        print(f"=== Auto-downloading XAUUSD (mode={xauusd_mode}) ===")
        if xauusd_mode == "full":
            proc = subprocess.run(
                [sys.executable, "-u", str(root / "scripts" / "build_sealed_dataset.py")],
                cwd=str(root),
                check=False,
            )
            if proc.returncode != 0 or not xau_dst.exists():
                print("[XAUUSD] Full build failed or incomplete; falling back to HistData-only fast builder...")
                build_xauusd_histdata_fast(root)
        elif xauusd_mode == "histdata_fast":
            build_xauusd_histdata_fast(root)
        else:
            raise ValueError(f"Unsupported xauusd_mode={xauusd_mode!r}; use 'full' or 'histdata_fast'")
    elif xau_dst.exists():
        print(f"[SKIP cached] XAUUSD -> {xau_dst} ({xau_dst.stat().st_size / 1e6:.1f} MB)")

    # 3. Auto-download all requested multi-asset groups
    for grp in groups:
        if grp not in MULTI_ASSET_GROUPS:
            raise ValueError(f"Unknown dataset group: {grp!r}. Valid: {list(MULTI_ASSET_GROUPS.keys())}")
        syms = MULTI_ASSET_GROUPS[grp]
        missing = [s for s in syms if not resolve_asset_parquet_path(root, s).exists()]
        if not missing:
            print(f"[SKIP cached] group={grp} ({', '.join(syms)})")
            continue
        print(f"=== Auto-downloading multi-asset group '{grp}' ({', '.join(missing)}) ===")
        proc = subprocess.run(
            [sys.executable, "-u", str(root / "scripts" / "build_multi_asset_datasets.py"), "--group", grp],
            cwd=str(root),
            check=False,
        )
        if grp == "crypto":
            for sym in syms:
                if not resolve_asset_parquet_path(root, sym).exists():
                    print(f"[Crypto] api.binance.com unavailable (e.g., US IP 451); fetching {sym} via data-api.binance.vision...")
                    _download_binance_vision_15m(root, sym)
        elif proc.returncode != 0:
            print(f"[WARN] group={grp} exited with code {proc.returncode}; continuing with available datasets.")

    # 4. Sync sealed Parquets + audits back to Drive cache
    for fname in ("xauusd_m1_utc.parquet", "data_audit.json", "manifest.json"):
        src = sealed_dir / fname
        dst = cache / fname
        if src.exists() and (not dst.exists() or src.stat().st_size != dst.stat().st_size):
            shutil.copy2(src, dst)
            print(f"[Repo -> Drive] Cached {fname}")

    for pat in ("*.parquet", "*_audit.json"):
        for fp in sorted(sealed_multi.glob(pat)):
            dst = cache_multi / fp.name
            if not dst.exists() or fp.stat().st_size != dst.stat().st_size:
                shutil.copy2(fp, dst)
                print(f"[Repo -> Drive] Cached multi_asset/{fp.name}")

    # 5. Build crisp status summary for all 11 instruments
    status: dict[str, dict[str, Any]] = {}
    ready_count = 0
    print("\n=== Sealed Dataset Readiness (11 Assets) ===")
    for sym in GPU_ASSET_COSTS.keys():
        p = resolve_asset_parquet_path(root, sym)
        ok = p.exists() and p.stat().st_size > 10_000
        mb = round(p.stat().st_size / 1e6, 2) if p.exists() else 0.0
        if ok:
            ready_count += 1
        status[sym] = {"ready": ok, "size_mb": mb, "path": str(p)}
        print(f"  {sym:<8s} | {'READY' if ok else 'MISSING':<7s} | {mb:6.2f} MB | {p.name}")
    print(f"Total ready: {ready_count}/11 assets (cached under {cache})")
    return {"ready_count": ready_count, "assets": status, "drive_cache": str(cache)}


def run_cupy_fp32_multi_asset_sweep(
    symbol: str,
    bars_dict: dict[str, np.ndarray],
    sig_mat: np.ndarray,
    sl_mat: np.ndarray,
    exits: dict[str, np.ndarray],
    chunk_configs: int = 4_000_000,
    min_trades: int = 40,
    min_sharpe: float = 0.75,
    checkpoint_db: Path | None = None,
    chunk_tag: str = "gpu_batch",
    timeframe: str | None = None,
    sig_specs: Sequence[dict[str, Any]] | None = None,
    sl_specs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Launch fused FP32 prop-firm CUDA sweep across (n_sig x n_sl x n_exit)."""
    import cupy as cp

    cost = GPU_ASSET_COSTS[symbol.upper()]
    kernel = cp.RawKernel(CUDA_FP32_PROP_KERNEL_SRC, "xau_fp32_prop_sweep_kernel")
    sig_mat = np.ascontiguousarray(sig_mat, dtype=np.int8)
    sl_mat = np.ascontiguousarray(sl_mat, dtype=np.float32)
    if sig_mat.ndim == 1:
        sig_mat = sig_mat[None, :]
    n_sig, n_bars = sig_mat.shape
    n_sl = int(sl_mat.shape[0])
    n_exit = int(len(exits["tp_r"]))
    total = int(n_sig) * int(n_sl) * int(n_exit)

    if checkpoint_db is not None:
        checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(checkpoint_db)) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS done_tags (tag TEXT PRIMARY KEY, evals INTEGER, ts REAL, top_json TEXT)")
            row = conn.execute("SELECT evals, top_json FROM done_tags WHERE tag = ?", (chunk_tag,)).fetchone()
            if row is not None:
                return {
                    "skipped_cached": True,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "total_evals": int(row[0]),
                    "elapsed_sec": 0.0,
                    "evals_per_sec": 0.0,
                    "eta_1b_hours": 0.0,
                    "eta_10b_hours": 0.0,
                    "eta_100b_hours": 0.0,
                    "top50": json.loads(row[1]),
                }

    ns_mat = _build_next_sig_matrix(sig_mat)
    day_contiguous = _to_contiguous_trading_day_idx(bars_dict["day_id"])
    d_open = cp.asarray(bars_dict["open"], dtype=cp.float32)
    d_high = cp.asarray(bars_dict["high"], dtype=cp.float32)
    d_low = cp.asarray(bars_dict["low"], dtype=cp.float32)
    d_close = cp.asarray(bars_dict["close"], dtype=cp.float32)
    d_year = cp.asarray(bars_dict["year"], dtype=cp.int16)
    d_hour = cp.asarray(bars_dict["hour_utc"], dtype=cp.int8)
    d_dow = cp.asarray(bars_dict["dow"], dtype=cp.int8)
    d_day = cp.asarray(day_contiguous, dtype=cp.int32)
    d_atr = cp.asarray(bars_dict["atr"], dtype=cp.float32)
    d_tp = cp.asarray(exits["tp_r"], dtype=cp.float32)
    d_be = cp.asarray(exits["be_tr"], dtype=cp.float32)
    d_ptp = cp.asarray(exits["ptp_r"], dtype=cp.float32)
    d_pf = cp.asarray(exits["ptp_frac"], dtype=cp.float32)
    d_tr = cp.asarray(exits["trail"], dtype=cp.float32)
    d_hd = cp.asarray(exits["hold"], dtype=cp.int32)
    d_ad = cp.asarray(exits["allow_dir"], dtype=cp.int8)
    d_cd = cp.asarray(exits["cooldown"], dtype=cp.int8)

    min_yr = int(bars_dict["year"][0])
    n_yrs = int(bars_dict["year"][-1] - min_yr + 1)
    per_sig = n_sl * n_exit
    sigs_per_chunk = max(1, chunk_configs // max(per_sig, 1))

    top_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    done_evals = 0
    for g0 in range(0, n_sig, sigs_per_chunk):
        g1 = min(n_sig, g0 + sigs_per_chunk)
        cur_sig = g1 - g0
        sub_tot = cur_sig * per_sig
        d_sig = cp.asarray(sig_mat[g0:g1], dtype=cp.int8)
        d_ns = cp.asarray(ns_mat[g0:g1], dtype=cp.int32)
        d_sl = cp.asarray(sl_mat, dtype=cp.float32)

        out_r = cp.empty(sub_tot, dtype=cp.float32)
        out_dd = cp.empty(sub_tot, dtype=cp.float32)
        out_wd = cp.empty(sub_tot, dtype=cp.float32)
        out_sh = cp.empty(sub_tot, dtype=cp.float32)
        out_nt = cp.empty(sub_tot, dtype=cp.int32)
        out_y25 = cp.empty(sub_tot, dtype=cp.int32)
        out_yp = cp.empty(sub_tot, dtype=cp.int32)

        block = 256
        grid = (sub_tot + block - 1) // block
        kernel(
            (grid,), (block,),
            (
                d_open, d_high, d_low, d_close, d_year, d_hour, d_dow, d_day, d_atr,
                d_sig, d_ns, d_sl, d_tp, d_be, d_ptp, d_pf, d_tr, d_hd, d_ad, d_cd,
                np.int32(n_bars), np.int32(cur_sig), np.int32(n_sl), np.int32(n_exit),
                np.int32(min_yr), np.int32(n_yrs),
                np.float32(cost["base_sp"]), np.float32(cost["roll_sp"]),
                np.float32(cost["slip"]), np.float32(cost["comm"]),
                np.float32(float(cost["swap_l"]) / 365.0), np.float32(float(cost["swap_s"]) / 365.0),
                np.float32(0.01), np.float32(cost["lev"]), np.float32(100_000.0),
                np.float32(cost["min_sl"]), np.int32(cost["in_bps"]),
                out_r, out_dd, out_wd, out_sh, out_nt, out_y25, out_yp,
            ),
        )
        cp.cuda.Stream.null.synchronize()
        hr = cp.asnumpy(out_r)
        hdd = cp.asnumpy(out_dd)
        hwd = cp.asnumpy(out_wd)
        hsh = cp.asnumpy(out_sh)
        hnt = cp.asnumpy(out_nt)
        hy25 = cp.asnumpy(out_y25)
        hyp = cp.asnumpy(out_yp)
        plat_sc, plat_frac = compute_gpu_plateau_scores(
            hr, hdd, hsh, hwd, hnt, cur_sig, n_sl, n_exit, n_yrs, min_trades, min_sharpe
        )
        valid = np.flatnonzero(plat_sc > 0.0)
        if len(valid) > 0:
            best_v = valid[np.argsort(plat_sc[valid])[-50:][::-1]]
            for li in best_v:
                li_i = int(li)
                gi_loc = g0 + (li_i // per_sig)
                rem = li_i % per_sig
                si_loc = int(rem // n_exit)
                ei_loc = int(rem % n_exit)
                rec: dict[str, Any] = {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "gi": int(gi_loc),
                    "si": si_loc,
                    "ei": ei_loc,
                    "net_r": round(float(hr[li_i]), 4),
                    "mean_r_yr": round(float(hr[li_i] / max(n_yrs, 1)), 3),
                    "max_dd_r": round(float(hdd[li_i]), 4),
                    "worst_day_r": round(float(hwd[li_i]), 4),
                    "sharpe_est": round(float(hsh[li_i]), 4),
                    "n_trades": int(hnt[li_i]),
                    "years_ge_25r": int(hy25[li_i]),
                    "years_positive": int(hyp[li_i]),
                    "plateau_pos_frac": round(float(plat_frac[li_i]), 3),
                    "plateau_score": round(float(plat_sc[li_i]), 4),
                    "exit_params": extract_exit_params(exits, ei_loc),
                }
                if sig_specs is not None and 0 <= gi_loc < len(sig_specs):
                    rec["sig_spec"] = dict(sig_specs[gi_loc])
                if sl_specs is not None and 0 <= si_loc < len(sl_specs):
                    rec["sl_spec"] = dict(sl_specs[si_loc])
                top_records.append(rec)
        done_evals += sub_tot
        dt = time.perf_counter() - t0
        rate = done_evals / max(dt, 1e-9)
        print(f"  [{symbol} {timeframe or ''}] {done_evals:,}/{total:,} ({100*done_evals/total:.1f}%) | {rate:,.0f} bt/s | plateaus={len(top_records)}")

    elapsed = time.perf_counter() - t0
    top_records.sort(key=lambda r: r.get("plateau_score", 0.0), reverse=True)
    top50 = top_records[:50]
    if checkpoint_db is not None:
        with sqlite3.connect(str(checkpoint_db)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO done_tags(tag, evals, ts, top_json) VALUES (?, ?, ?, ?)",
                (chunk_tag, total, time.time(), json.dumps(top50)),
            )

    return {
        "skipped_cached": False,
        "symbol": symbol,
        "timeframe": timeframe,
        "total_evals": total,
        "elapsed_sec": round(elapsed, 4),
        "evals_per_sec": round(total / max(elapsed, 1e-9), 0),
        "eta_1b_hours": round(1e9 / max(total / max(elapsed, 1e-9), 1.0) / 3600.0, 2),
        "eta_10b_hours": round(1e10 / max(total / max(elapsed, 1e-9), 1.0) / 3600.0, 2),
        "eta_100b_hours": round(1e11 / max(total / max(elapsed, 1e-9), 1.0) / 3600.0, 2),
        "top50": top50,
    }


def run_cpu_fp32_reference_single(
    symbol: str,
    bars_dict: dict[str, np.ndarray],
    sig_dir: np.ndarray,
    sl_arr: np.ndarray,
    exit_params: dict[str, float | int],
    use_jump_table: bool = True,
) -> dict[str, float | int]:
    """Exact CPU reference mirror of `xau_fp32_prop_sweep_kernel` for unit testing & parity checks."""
    cost = GPU_ASSET_COSTS[symbol.upper()]
    open_a = np.asarray(bars_dict["open"], dtype=np.float32)
    high_a = np.asarray(bars_dict["high"], dtype=np.float32)
    low_a = np.asarray(bars_dict["low"], dtype=np.float32)
    close_a = np.asarray(bars_dict["close"], dtype=np.float32)
    year_a = np.asarray(bars_dict["year"], dtype=np.int16)
    hour_a = np.asarray(bars_dict["hour_utc"], dtype=np.int8)
    dow_a = np.asarray(bars_dict["dow"], dtype=np.int8)
    day_a = _to_contiguous_trading_day_idx(bars_dict["day_id"])
    atr_a = np.asarray(bars_dict["atr"], dtype=np.float32)
    sig_a = np.asarray(sig_dir, dtype=np.int8)
    sl_a = np.asarray(sl_arr, dtype=np.float32)
    ns_a = _build_next_sig_matrix(sig_a[None, :])[0]

    n_bars = len(open_a)
    min_year = int(year_a[0]) if n_bars > 0 else 0
    n_years = int(year_a[-1] - min_year + 1) if n_bars > 0 else 0

    f32 = np.float32
    tp_r = f32(exit_params.get("tp_r", 0.0))
    be_tr = f32(exit_params.get("be_tr", 0.0))
    ptp_r = f32(exit_params.get("ptp_r", 0.0))
    ptp_frac = f32(exit_params.get("ptp_frac", 0.0))
    tr_m = f32(exit_params.get("trail", 0.0))
    max_h = int(exit_params.get("hold", 0))
    adir = int(exit_params.get("allow_dir", 0))
    cd = int(exit_params.get("cooldown", 0))

    has_tp = tp_r > f32(0.0)
    has_be = be_tr > f32(0.0)
    has_ptp = ptp_r > f32(0.0) and ptp_frac > f32(0.0) and ptp_frac < f32(1.0)
    has_tr = tr_m > f32(0.0)

    hcomm = f32(0.5) * f32(cost["comm"])
    base_hs = f32(0.5) * f32(cost["base_sp"])
    roll_hs = f32(0.5) * f32(cost["roll_sp"])
    slip = f32(cost["slip"])
    swap_l_daily = f32(float(cost["swap_l"]) / 365.0)
    swap_s_daily = f32(float(cost["swap_s"]) / 365.0)
    risk_pct = f32(0.01)
    leverage = f32(cost["lev"])
    init_cap = f32(100_000.0)
    min_sl_dist = f32(cost["min_sl"])
    cost_in_bps = int(cost["in_bps"])
    bps = f32(1e-4)

    eq_r = f32(0.0)
    peak_r = f32(0.0)
    mdd_r = f32(0.0)
    worst_day_r = f32(0.0)
    cur_day_r = f32(0.0)
    n_tr = 0
    d_n = 0
    d_mean = f32(0.0)
    d_m2 = f32(0.0)

    in_pos = False
    pos_dir = 0
    entry_bar = 0
    partial_taken = False
    cd_until = 0
    entry_px = f32(0.0)
    cur_sl = f32(0.0)
    sl_dist = f32(0.0)
    tp_px = f32(0.0)
    ptp_px = f32(0.0)
    units_f = f32(0.0)
    rem_frac = f32(1.0)
    init_risk_f = f32(0.0)
    rpnl = f32(0.0)
    swap = f32(0.0)
    best_fav = f32(0.0)
    last_day = -1
    last_close = f32(0.0)
    yr_acc = np.zeros(32, dtype=np.float32)

    b = 0
    while b < n_bars:
        if use_jump_table and (not in_pos) and b >= cd_until:
            q = 0 if b == 0 else (b - 1)
            if b == 0 or int(sig_a[q]) == 0:
                tgt = int(ns_a[q])
                if tgt < 0:
                    break
                jmp = tgt + 1
                if jmp >= n_bars:
                    break
                if jmp > b:
                    nd = int(day_a[jmp - 1])
                    if last_day == -1:
                        if nd > 0:
                            d_n += nd
                    elif nd != last_day:
                        if cur_day_r < worst_day_r:
                            worst_day_r = cur_day_r
                        d_n += 1
                        delta = cur_day_r - d_mean
                        d_mean = f32(d_mean + delta / f32(d_n))
                        d_m2 = f32(d_m2 + delta * (cur_day_r - d_mean))
                        cur_day_r = f32(0.0)
                        skip_z = nd - last_day - 1
                        if skip_z > 0:
                            n_old = f32(d_n)
                            n_new = d_n + skip_z
                            fn_new = f32(n_new)
                            d_m2 = f32(d_m2 + (d_mean * d_mean) * (n_old * f32(skip_z) / fn_new))
                            d_mean = f32(d_mean * (n_old / fn_new))
                            d_n = n_new
                    last_day = nd
                    last_close = close_a[jmp - 1]
                    b = jmp

        o, h, l, c = open_a[b], high_a[b], low_a[b], close_a[b]
        hr = int(hour_a[b])
        did = int(day_a[b])
        hs_raw = roll_hs if (hr == 21 or hr == 22) else base_hs

        if last_day != -1 and did != last_day:
            if cur_day_r < worst_day_r:
                worst_day_r = cur_day_r
            d_n += 1
            delta = cur_day_r - d_mean
            d_mean = f32(d_mean + delta / f32(d_n))
            d_m2 = f32(d_m2 + delta * (cur_day_r - d_mean))
            cur_day_r = f32(0.0)
            skip_z = did - last_day - 1
            if skip_z > 0:
                n_old = f32(d_n)
                n_new = d_n + skip_z
                fn_new = f32(n_new)
                d_m2 = f32(d_m2 + (d_mean * d_mean) * (n_old * f32(skip_z) / fn_new))
                d_mean = f32(d_mean * (n_old / fn_new))
                d_n = n_new

            if in_pos and b > entry_bar:
                mult = f32(3.0) if int(dow_a[b - 1]) == 2 else f32(1.0)
                sr = swap_l_daily if pos_dir > 0 else swap_s_daily
                swap = f32(swap + (units_f * rem_frac) * last_close * sr * mult)

        if (not in_pos) and b > 0 and b >= cd_until:
            ds = int(sig_a[b - 1])
            if ds != 0 and (adir == 0 or adir == ds):
                sd = sl_a[b - 1]
                if sd > f32(0.0) and np.isfinite(sd):
                    pos_dir = ds
                    sl_dist = min_sl_dist if sd < min_sl_dist else sd
                    entry_bar = b
                    entry_px = o
                    cur_sl = f32(entry_px - f32(pos_dir) * sl_dist)
                    tp_px = f32(entry_px + f32(pos_dir) * tp_r * sl_dist)
                    ptp_px = f32(entry_px + f32(pos_dir) * ptp_r * sl_dist)
                    sc = f32(entry_px * bps) if cost_in_bps else f32(1.0)
                    ec = f32((hs_raw + hcomm + slip) * sc)
                    est_x = f32((base_hs + hcomm + slip) * sc)
                    risk_oz = f32(sl_dist + ec + est_x)
                    u = f32((init_cap * risk_pct) / risk_oz)
                    umax = f32((init_cap * leverage) / entry_px)
                    units_f = u if u < umax else umax
                    init_risk_f = f32(units_f * risk_oz)
                    rem_frac = f32(1.0)
                    rpnl = f32(-ec * units_f)
                    swap = f32(0.0)
                    best_fav = entry_px
                    partial_taken = False
                    in_pos = True

        if in_pos:
            closed = False
            is_sl_like = True
            ex_px = f32(0.0)
            ex_hr = hr
            ex_b = b
            if b > entry_bar:
                if pos_dir > 0:
                    if o <= cur_sl:
                        ex_px = o
                        closed = True
                    elif has_tp and o >= tp_px:
                        ex_px = o
                        is_sl_like = False
                        closed = True
                else:
                    if o >= cur_sl:
                        ex_px = o
                        closed = True
                    elif has_tp and o <= tp_px:
                        ex_px = o
                        is_sl_like = False
                        closed = True
            if not closed:
                sh = (l <= cur_sl) if pos_dir > 0 else (h >= cur_sl)
                th = has_tp and ((h >= tp_px) if pos_dir > 0 else (l <= tp_px))
                ph = has_ptp and (not partial_taken) and ((h >= ptp_px) if pos_dir > 0 else (l <= ptp_px))
                if sh:
                    ex_px = cur_sl
                    closed = True
                else:
                    if ph:
                        sc_p = f32(ptp_px * bps) if cost_in_bps else f32(1.0)
                        coz_p = f32((hs_raw + hcomm) * sc_p)
                        qp = f32(units_f * ptp_frac)
                        rpnl = f32(rpnl + (ptp_px - entry_px) * f32(pos_dir) * qp - coz_p * qp)
                        rem_frac = f32(rem_frac - ptp_frac)
                        partial_taken = True
                        bl = f32(entry_px + f32(pos_dir) * f32(0.05) * sl_dist)
                        if (pos_dir > 0 and bl > cur_sl) or (pos_dir < 0 and bl < cur_sl):
                            cur_sl = bl
                    if th:
                        ex_px = tp_px
                        is_sl_like = False
                        closed = True
            if not closed:
                if b == n_bars - 1:
                    ex_px = c
                    closed = True
                elif max_h > 0 and (b - entry_bar + 1) >= max_h:
                    ex_px = open_a[b + 1]
                    ex_hr = int(hour_a[b + 1])
                    ex_b = b + 1
                    closed = True
            if closed:
                ehs = roll_hs if (ex_hr == 21 or ex_hr == 22) else base_hs
                sc_x = f32(ex_px * bps) if cost_in_bps else f32(1.0)
                coz = f32((ehs + hcomm + (slip if is_sl_like else f32(0.0))) * sc_x)
                qr = f32(units_f * rem_frac)
                rpnl = f32(rpnl + (ex_px - entry_px) * f32(pos_dir) * qr - coz * qr)
                rv = f32((rpnl + swap) / init_risk_f) if init_risk_f > f32(0.0) else f32(0.0)
                eq_r = f32(eq_r + rv)
                cur_day_r = f32(cur_day_r + rv)
                if eq_r > peak_r:
                    peak_r = eq_r
                if f32(peak_r - eq_r) > mdd_r:
                    mdd_r = f32(peak_r - eq_r)
                yi = int(year_a[ex_b]) - min_year
                if 0 <= yi < 32 and yi < n_years:
                    yr_acc[yi] = f32(yr_acc[yi] + rv)
                n_tr += 1
                in_pos = False
                cd_until = ex_b + 1 + cd
            else:
                av = atr_a[b]
                if pos_dir > 0:
                    if h > best_fav:
                        best_fav = h
                    fr = f32((best_fav - entry_px) / sl_dist)
                    if has_be and fr >= be_tr:
                        bl = f32(entry_px + f32(0.05) * sl_dist)
                        if bl > cur_sl:
                            cur_sl = bl
                    if has_tr and av > f32(0.0):
                        tl = f32(best_fav - tr_m * av)
                        if tl > cur_sl:
                            cur_sl = tl
                else:
                    if l < best_fav:
                        best_fav = l
                    fr = f32((entry_px - best_fav) / sl_dist)
                    if has_be and fr >= be_tr:
                        bl = f32(entry_px - f32(0.05) * sl_dist)
                        if bl < cur_sl:
                            cur_sl = bl
                    if has_tr and av > f32(0.0):
                        tl = f32(best_fav + tr_m * av)
                        if tl < cur_sl:
                            cur_sl = tl
        last_day = did
        last_close = c
        b += 1

    if cur_day_r < worst_day_r:
        worst_day_r = cur_day_r
    if last_day != -1:
        d_n += 1
        delta = cur_day_r - d_mean
        d_mean = f32(d_mean + delta / f32(d_n))
        d_m2 = f32(d_m2 + delta * (cur_day_r - d_mean))
        end_day = int(day_a[n_bars - 1]) if n_bars > 0 else last_day
        rem_z = end_day - last_day
        if rem_z > 0:
            n_old = f32(d_n)
            n_new = d_n + rem_z
            fn_new = f32(n_new)
            d_m2 = f32(d_m2 + (d_mean * d_mean) * (n_old * f32(rem_z) / fn_new))
            d_mean = f32(d_mean * (n_old / fn_new))
            d_n = n_new

    sh_ann = 0.0
    if d_n > 20 and float(d_m2) > 1e-12:
        sd = math.sqrt(float(d_m2) / float(d_n - 1))
        if sd > 1e-7:
            sh_ann = (float(d_mean) / sd) * 15.8745078
    y25 = int(np.sum(yr_acc[: min(n_years, 32)] >= 25.0))
    ypos = int(np.sum(yr_acc[: min(n_years, 32)] > 0.0))
    return {
        "net_r": float(eq_r),
        "max_dd_r": float(mdd_r),
        "worst_day_r": float(worst_day_r),
        "sharpe_est": float(sh_ann),
        "n_trades": int(n_tr),
        "years_ge_25r": y25,
        "years_positive": ypos,
        "n_days": int(d_n),
    }


def compute_gpu_plateau_scores(
    net_r: np.ndarray,
    mdd_r: np.ndarray,
    sharpe: np.ndarray,
    worst_day_r: np.ndarray,
    n_trades: np.ndarray,
    n_sig: int,
    n_sl: int,
    n_exit: int,
    n_yrs: int,
    min_trades: int = 40,
    min_sharpe: float = 0.75,
    min_pos_frac: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D (3x3 SL x Exit) neighborhood plateau filter for FP32 GPU sweeps.

    Rejects isolated needle spikes: requires >= `min_pos_frac` of 3x3 neighbors positive
    and scores by neighbor-average annual R * pos_frac * Sharpe / (1 + DD/12).
    """
    tot = n_sig * n_sl * n_exit
    r3 = np.asarray(net_r, dtype=np.float32).reshape(n_sig, n_sl, n_exit)
    valid_nb = np.asarray(n_trades, dtype=np.int32).reshape(n_sig, n_sl, n_exit) >= max(5, min_trades // 2)
    pos_nb = (r3 > 0.0) & valid_nb
    cnt_nb = np.zeros_like(r3, dtype=np.float32)
    pos_cnt = np.zeros_like(r3, dtype=np.float32)
    sum_r = np.zeros_like(r3, dtype=np.float32)
    for ds in (-1, 0, 1):
        s_src = slice(max(0, ds), n_sl + min(0, ds))
        s_dst = slice(max(0, -ds), n_sl - max(0, ds))
        for de in (-1, 0, 1):
            e_src = slice(max(0, de), n_exit + min(0, de))
            e_dst = slice(max(0, -de), n_exit - max(0, de))
            v_slice = valid_nb[:, s_src, e_src]
            cnt_nb[:, s_dst, e_dst] += v_slice.astype(np.float32)
            pos_cnt[:, s_dst, e_dst] += pos_nb[:, s_src, e_src].astype(np.float32)
            sum_r[:, s_dst, e_dst] += np.where(v_slice, r3[:, s_src, e_src], 0.0)

    pos_frac = np.where(cnt_nb >= 3.0, pos_cnt / np.maximum(cnt_nb, 1.0), 0.0)
    mean_nb_ann_r = np.where(cnt_nb >= 3.0, (sum_r / np.maximum(cnt_nb, 1.0)) / max(float(n_yrs), 1.0), -1.0)
    pf_flat = pos_frac.reshape(tot)
    mn_flat = mean_nb_ann_r.reshape(tot)
    ok = (
        (n_trades >= min_trades)
        & (net_r > 0.0)
        & (sharpe >= min_sharpe)
        & (worst_day_r > -5.0)
        & (pf_flat >= min_pos_frac)
        & (mn_flat > 0.0)
    )
    sc = np.where(ok, sharpe * mn_flat * pf_flat / (1.0 + mdd_r / 12.0), 0.0).astype(np.float32)
    return sc, pf_flat.astype(np.float32)


def expected_lucky_max_sharpe(n_trials: float, n_years: float = 18.0) -> float:
    """Bailey-Lopez de Prado warning: expected max null Sharpe purely by chance after N trials."""
    if n_trials < 2:
        return 0.0
    ln_n = math.log(n_trials)
    z_max = math.sqrt(2.0 * ln_n) - (math.log(max(ln_n, 1.0)) + math.log(4.0 * math.pi)) / (2.0 * math.sqrt(2.0 * ln_n))
    return round(z_max / math.sqrt(n_years), 3)


def verify_plateau_hits_exact_decimal_and_causal_exp3(
    hits_path: str | Path,
    repo_dir: str | Path,
    checkpoint_db: str | Path | None = None,
    max_hits: int = 12,
    disc_end_utc: str = DEFAULT_DISCOVERY_END_UTC,
    out_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load saved Drive plateau hits and run CPU Exact Decimal parity + Discovery causal EXP3/regime summary.

    STRICT PROTOCOL:
      - Uses ONLY Discovery bars (`<= 2021-12-31 UTC`). NEVER touches 2022-2026 OOS/Holdout.
      - Runs 50-digit `run_exact_decimal_backtest` on every hit to audit FP32 GPU parity.
      - Runs causal 8-regime diagnostics (`diagnose_regime_and_transitions_discovery`),
        causal regime bleed masking + online shadow expectancy gating, and day-by-day
        strictly causal EXP3 multiplicative weight + vol-targeting meta-router.
    """
    root = Path(repo_dir)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from xau_factory.adaptive.phase3_router import (
        causal_online_expectancy_gate,
        diagnose_regime_and_transitions_discovery,
        filter_trades_by_causal_regime_mask,
        simulate_causal_exp3_adaptive_portfolio,
    )
    from xau_factory.adaptive.regimes import REGIME_NAMES, compute_composite_regimes
    from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
    from xau_factory.backtest.models import ORDER_MARKET, SimParams
    from xau_factory.data.asset_registry import ASSET_SPECS

    hp = Path(hits_path)
    if not hp.exists():
        raise FileNotFoundError(f"Saved plateau hits file not found: {hp}")
    raw_hits: list[dict[str, Any]] = json.loads(hp.read_text(encoding="utf-8"))

    # Deduplicate and keep highest plateau_score hits
    seen_keys: set[str] = set()
    selected: list[dict[str, Any]] = []
    for h in sorted(raw_hits, key=lambda x: float(x.get("plateau_score", 0.0)), reverse=True):
        if "sig_spec" not in h or "sl_spec" not in h or "exit_params" not in h or not h.get("timeframe"):
            continue
        key = json.dumps(
            [h["symbol"], h["timeframe"], h["sig_spec"], h["sl_spec"], h["exit_params"]],
            sort_keys=True,
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(h)
        if len(selected) >= max_hits:
            break

    cum_trials = 0
    if checkpoint_db is not None and Path(checkpoint_db).exists():
        with sqlite3.connect(str(checkpoint_db)) as conn:
            row = conn.execute("SELECT COALESCE(SUM(evals), 0) FROM done_tags").fetchone()
            cum_trials = int(row[0] or 0)

    bars_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], Any, np.ndarray, Any]] = {}
    verified_rows: list[dict[str, Any]] = []
    sleeve_daily_map: dict[str, pd.Series] = {}
    sleeve_classes: dict[str, str] = {}
    active_starts: dict[str, int] = {}

    for idx, hit in enumerate(selected):
        sym = str(hit["symbol"]).upper()
        tf = str(hit["timeframe"])
        pq_path = resolve_asset_parquet_path(root, sym)
        if not pq_path.exists():
            print(f"[SKIP] Missing parquet for {sym}: {pq_path}")
            continue

        spec = ASSET_SPECS[sym]
        if (sym, tf) not in bars_cache:
            bdict, bdata = resample_parquet_discovery(pq_path, tf, disc_end_utc=disc_end_utc)
            reg_id = compute_composite_regimes(bdata)["regime_id"]
            bars_cache[(sym, tf)] = (bdict, bdata, reg_id, None)
        bdict, bdata, reg_id, fb_cached = bars_cache[(sym, tf)]

        if str(hit["sig_spec"].get("source", "native")) == "xau_factory" and fb_cached is None:
            from xau_factory.genome.compiler import build_feature_bank
            fb_cached = build_feature_bank(
                bdata, fred_df=None,
                hmm_train_end_idx=max(150, len(bdata) // 3),
                htf_bars_map={"4H": bdata, "1D": bdata},
                min_sl_dist=spec.min_sl_dist,
            )
            bars_cache[(sym, tf)] = (bdict, bdata, reg_id, fb_cached)

        sig_dir, sl_dist = reconstruct_signal_and_sl(
            bdata.high, bdata.low, bdata.close, bdict["atr"], hit["sig_spec"], hit["sl_spec"], spec.min_sl_dist,
            bars_data=bdata, repo_dir=root, feature_bank=fb_cached,
        )
        ep = hit["exit_params"]
        adir = int(ep.get("allow_dir", 0))
        params = SimParams(
            initial_capital=100_000.0,
            risk_pct=0.01,
            leverage=spec.leverage,
            order_type=ORDER_MARKET,
            tp_r=float(ep.get("tp_r", 0.0)),
            partial_tp_r=float(ep.get("ptp_r", 0.0)),
            partial_tp_frac=float(ep.get("ptp_frac", 0.0)),
            be_trigger_r=float(ep.get("be_tr", 0.0)),
            be_offset_r=0.05,
            be_on_partial=1,
            trail_mult=float(ep.get("trail", 0.0)),
            trail_start_r=0.0,
            max_hold_bars=int(ep.get("hold", 0)),
            use_signal_exit=0,
            use_regime_exit=0,
            cooldown_bars=int(ep.get("cooldown", 0)),
            allow_long=0 if adir == -1 else 1,
            allow_short=0 if adir == 1 else 1,
            latency_bars=0,
            min_sl_dist=spec.min_sl_dist,
        )

        # Exact Decimal oracle (bar-level SL-first to match FP32 GPU kernel directly)
        res_dec = run_exact_decimal_backtest(
            bars=bdata,
            sig_dir=sig_dir,
            sig_sl_dist=sl_dist,
            atr=bdict["atr"].astype(np.float64),
            regime_id=reg_id,
            cost_model=spec.cost_model,
            params=params,
            m1_high=None,
            m1_low=None,
            record_trades=True,
        )
        # Also cross-check CPU FP32 mirror on same inputs
        res_fp32_cpu = run_cpu_fp32_reference_single(sym, bdict, sig_dir, sl_dist, ep, use_jump_table=True)

        gpu_net_r = float(hit.get("net_r", res_fp32_cpu["net_r"]))
        gpu_trades = int(hit.get("n_trades", res_fp32_cpu["n_trades"]))
        abs_diff_gpu_vs_dec = abs(gpu_net_r - res_dec.total_net_r)
        abs_diff_cpu_fp32_vs_dec = abs(float(res_fp32_cpu["net_r"]) - res_dec.total_net_r)

        # Discovery-only causal regime diagnostics & online shadow expectancy gate
        reg_diag = diagnose_regime_and_transitions_discovery(res_dec.trades, disc_end_year=2021)
        disabled = reg_diag["disabled_regimes"]
        masked_trades = filter_trades_by_causal_regime_mask(res_dec.trades, disabled)
        gated_trades, gate_stats = causal_online_expectancy_gate(masked_trades)

        # Build Discovery daily realized-R series (1% risk per trade) for causal EXP3 router
        tag_num = hit["sig_spec"].get("lookback", f"t{int(round(float(hit['sig_spec'].get('threshold', 1.0)) * 100))}")
        sleeve_name = f"{idx+1:02d}_{sym}_{tf}_{str(hit['sig_spec']['family'])[:8]}{tag_num}"
        sleeve_classes[sleeve_name] = spec.asset_class
        d_map: dict[int, float] = {}
        for tr in gated_trades:
            ex_day = int(tr.exit_ts_ns // 86_400_000_000_000)
            d_map[ex_day] = d_map.get(ex_day, 0.0) + float(tr.realized_r) * 0.01
        if d_map:
            s_daily = pd.Series(d_map, dtype=np.float64).sort_index()
            sleeve_daily_map[sleeve_name] = s_daily
            active_starts[sleeve_name] = int(bdata.day_id[0])

        row_info = {
            "sleeve": sleeve_name,
            "symbol": sym,
            "timeframe": tf,
            "sig_spec": hit["sig_spec"],
            "sl_spec": hit["sl_spec"],
            "exit_params": ep,
            "gpu_fp32_net_r": round(gpu_net_r, 4),
            "cpu_fp32_net_r": round(float(res_fp32_cpu["net_r"]), 4),
            "exact_dec_net_r": round(float(res_dec.total_net_r), 4),
            "abs_diff_gpu_vs_dec_r": round(abs_diff_gpu_vs_dec, 6),
            "abs_diff_cpu_fp32_vs_dec_r": round(abs_diff_cpu_fp32_vs_dec, 6),
            "gpu_trades": gpu_trades,
            "exact_dec_trades": int(res_dec.n_trades),
            "exact_dec_max_dd_r": round(float(res_dec.max_dd_r), 4),
            "exact_dec_pf": round(float(res_dec.profit_factor), 3),
            "plateau_pos_frac": float(hit.get("plateau_pos_frac", 0.0)),
            "disabled_regimes": [REGIME_NAMES.get(r, str(r)) for r in disabled],
            "post_shock_mean_r": reg_diag["post_event"]["after_liquidity_shock"]["mean_r"],
            "post_2loss_mean_r": reg_diag["post_event"]["after_2plus_losses"]["mean_r"],
            "shadow_gate": gate_stats,
            "gated_disc_net_r": round(float(sum(t.realized_r for t in gated_trades)), 3),
        }
        verified_rows.append(row_info)

    # Discovery-only Causal EXP3 Multiplicative-Weight + Realized-Vol Meta-Router
    exp3_summary: dict[str, Any] = {}
    exp3_final_weights: dict[str, float] = {}
    if sleeve_daily_map:
        all_days = sorted({int(d) for s in sleeve_daily_map.values() for d in s.index})
        day_index = pd.Index(all_days, dtype=np.int64)
        daily_df = pd.DataFrame({k: s.reindex(day_index, fill_value=0.0) for k, s in sleeve_daily_map.items()}, index=day_index)
        cols = list(daily_df.columns)
        init_w = {c: 1.0 / len(cols) for c in cols}
        exp3_res = simulate_causal_exp3_adaptive_portfolio(
            daily_df=daily_df,
            cols=cols,
            active_start_days=active_starts,
            init_weights=init_w,
            eta=4.0,
            vol_window=60,
            target_ann_vol=0.14,
            min_w_floor=min(0.02, 1.0 / max(len(cols) * 2, 1)),
            max_w_cap=max(0.35, 1.0 / max(len(cols), 1)),
            pause_next_day_thresh=-0.03,
        )
        exp3_summary = exp3_res["summary"]
        wh = exp3_res["weight_history"]
        if not wh.empty:
            exp3_final_weights = {c: round(float(wh[c].iloc[-1]), 4) for c in cols}

    # Phase 4/5 Discovery-only causal 30R DD-throttled EXP3 + Macro-Regime Ensemble checks
    p4_exp3_summary: dict[str, Any] = {}
    p4_macro_summary: dict[str, Any] = {}
    p5_macro_crisis_summary: dict[str, Any] = {}
    p6_meta_brain_summary: dict[str, Any] = {}
    fred_df: pd.DataFrame | None = None
    if sleeve_daily_map:
        fred_p = root / "data" / "sealed" / "fred_macro_causal.parquet"
        try:
            fred_df = pd.read_parquet(fred_p) if fred_p.exists() else None
        except Exception as exc:
            print(f"[WARN] Could not load FRED macro parquet ({exc}); proceeding without macro tilts.")
            fred_df = None
        try:
            from xau_factory.adaptive.phase4_engine import (
                simulate_causal_exp3_30r_throttle,
                simulate_causal_macro_regime_ensemble,
            )
            from xau_factory.adaptive.phase5_engine import simulate_causal_macro_crisis_exp3
            p4_exp3_res = simulate_causal_exp3_30r_throttle(
                daily_df=daily_df, cols=cols, active_start_days=active_starts, init_weights=init_w,
                eta=4.5, vol_window=60, target_ann_vol=0.20, max_scale=3.2,
                dd_tier1=0.035, dd_tier2=0.065, pause_next_day_thresh=-0.03,
            )
            p4_exp3_summary = p4_exp3_res["summary"]
            p4_macro_res = simulate_causal_macro_regime_ensemble(
                daily_df=daily_df, cols=cols, active_start_days=active_starts, init_weights=init_w,
                macro_df_causal=fred_df, sleeve_classes=sleeve_classes,
                eta=4.5, vol_window=60, target_ann_vol=0.20, max_scale=3.2,
                dd_tier1=0.035, dd_tier2=0.065, pause_next_day_thresh=-0.03,
            )
            p4_macro_summary = p4_macro_res["summary"]
            p5_mc_res = simulate_causal_macro_crisis_exp3(
                daily_df=daily_df, cols=cols, active_start_days=active_starts, init_weights=init_w,
                macro_df_causal=fred_df, sleeve_classes=sleeve_classes,
                eta=4.5, target_ann_vol=0.22, max_scale=7.5, pause_next_day_thresh=-0.03,
            )
            p5_macro_crisis_summary = p5_mc_res["summary"]
        except Exception as exc:
            print(f"[WARN] Phase 4/5 macro-EXP3 audit skipped: {exc}")

        # Phase 6 (optional): Discovery-only Self-Healing Meta-Brain summary
        try:
            from xau_factory.adaptive.phase6_meta_brain import (
                simulate_causal_self_healing_meta_brain,
            )
            p6_res = simulate_causal_self_healing_meta_brain(
                daily_df=daily_df,
                cols=cols,
                active_start_days=active_starts,
                init_weights=init_w,
                macro_df_causal=fred_df,
                sleeve_classes=sleeve_classes,
            )
            p6_meta_brain_summary = p6_res.get("summary", {}) if isinstance(p6_res, dict) else {}
        except Exception as exc:
            print(f"[WARN] Phase 6 Self-Healing Meta-Brain audit skipped: {exc}")

    dsr_warnings = {
        "cumulative_logged_trials": cum_trials,
        "lucky_max_sharpe_logged_18y": expected_lucky_max_sharpe(max(cum_trials, 2), 18.0) if cum_trials >= 2 else 0.0,
        "lucky_max_sharpe_1m_18y": expected_lucky_max_sharpe(1_000_000, 18.0),
        "lucky_max_sharpe_1b_18y": expected_lucky_max_sharpe(1_000_000_000, 18.0),
        "lucky_max_sharpe_10b_18y": expected_lucky_max_sharpe(10_000_000_000, 18.0),
        "lucky_max_sharpe_100b_18y": expected_lucky_max_sharpe(100_000_000_000, 18.0),
    }

    report = {
        "scope": f"DISCOVERY_ONLY <= {disc_end_utc} UTC (2022-2026 OOS/Holdout UNTOUCHED)",
        "version": "v6",
        "n_hits_loaded": len(raw_hits),
        "n_hits_verified": len(verified_rows),
        "exact_decimal_parity": verified_rows,
        "causal_exp3_discovery_summary": exp3_summary,
        "causal_exp3_30r_discovery_summary": p4_exp3_summary,
        "causal_macro_ensemble_discovery_summary": p4_macro_summary,
        "causal_macro_crisis_exp3_discovery_summary": p5_macro_crisis_summary,
        "causal_self_healing_meta_brain_discovery_summary": p6_meta_brain_summary,
        "causal_exp3_final_weights": exp3_final_weights,
        "dsr_warnings": dsr_warnings,
    }
    if out_report_path is not None:
        op = Path(out_report_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== CPU Exact Decimal Parity & Discovery Causal EXP3/Macro/Meta-Brain Audit ({len(verified_rows)} sleeves) ===")
    for r in verified_rows:
        print(
            f"  {r['sleeve']:<26s} | GPU={r['gpu_fp32_net_r']:+7.2f}R | Dec={r['exact_dec_net_r']:+7.2f}R "
            f"| |diff|={r['abs_diff_gpu_vs_dec_r']:.5f}R | tr={r['exact_dec_trades']:3d} "
            f"| DD={r['exact_dec_max_dd_r']:.2f}R | bled={r['disabled_regimes']}"
        )
    if exp3_summary:
        print(
            f"\n[Discovery Causal EXP3 v3] AnnRet={exp3_summary.get('mean_annual_return_fixed_pct')}%/yr | "
            f"Sharpe={exp3_summary.get('sharpe_ddof1')} | MaxDD={exp3_summary.get('max_dd_pct_peak_to_trough')}% | "
            f"WorstDay={exp3_summary.get('worst_day_pct')}%"
        )
    if p4_macro_summary:
        print(
            f"[Discovery Phase 4 Macro-EXP3 30R] AnnRet={p4_macro_summary.get('mean_annual_return_fixed_pct')}R/yr | "
            f"Sharpe={p4_macro_summary.get('sharpe_ddof1')} | MaxDD={p4_macro_summary.get('max_dd_pct_peak_to_trough')}% | "
            f"WorstDay={p4_macro_summary.get('worst_day_pct')}%"
        )
    if p5_macro_crisis_summary:
        print(
            f"[Discovery Phase 5 Macro-Crisis EXP3] AnnRet={p5_macro_crisis_summary.get('mean_annual_return_fixed_pct')}R/yr | "
            f"Sharpe={p5_macro_crisis_summary.get('sharpe_ddof1')} | MaxDD={p5_macro_crisis_summary.get('max_dd_pct_peak_to_trough')}% | "
            f"WorstDay={p5_macro_crisis_summary.get('worst_day_pct')}%"
        )
    if p6_meta_brain_summary:
        print(
            f"[Discovery Phase 6 Self-Healing Meta-Brain] AnnRet={p6_meta_brain_summary.get('mean_annual_return_fixed_pct')}R/yr | "
            f"Sharpe={p6_meta_brain_summary.get('sharpe_ddof1')} | MaxDD={p6_meta_brain_summary.get('max_dd_pct_peak_to_trough')}% | "
            f"WorstDay={p6_meta_brain_summary.get('worst_day_pct')}%"
        )
    print(
        f"[DSR Warning] Cumulative trials={cum_trials:,} -> Null lucky max Sharpe (18y)={dsr_warnings['lucky_max_sharpe_logged_18y']:.3f} "
        f"(1B={dsr_warnings['lucky_max_sharpe_1b_18y']:.3f}, 100B={dsr_warnings['lucky_max_sharpe_100b_18y']:.3f})"
    )
    return report


# ---------------------------------------------------------------------------
# Phase 4/5 v4/v5 Helpers: Auto GPU Tuning, 37-Family Bank & Autonomous Self-Training
# ---------------------------------------------------------------------------

COLAB_31_BASE25_FAMILIES: tuple[str, ...] = (
    "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
    "fft_cycle", "hurst_breakout", "fpt_drift", "entropy_breakout",
    "wasserstein_shift", "path_sig_momentum", "stat_arb_real_yield",
    "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
    "donchian_breakout", "donchian_40", "bb_reversion", "ichimoku_trend",
    "psar_trend", "stoch_rev", "pivot_bounce", "engulfing_confirm", "rsi_divergence",
)

COLAB_PHASE3_ALPHA6_FAMILIES: tuple[str, ...] = (
    "volatility_squeeze_breakout",
    "post_shock_fade",
    "multi_horizon_hurst_switch",
    "liquidity_sweep_reversal",
    "asymmetric_skew_trend",
    "vol_adjusted_carry_momentum",
)

COLAB_PHASE5_ALPHA6_FAMILIES: tuple[str, ...] = (
    "macro_rate_trend_breakout",
    "vix_expansion_crisis_trend",
    "short_bias_breakdown_momentum",
    "dual_timeframe_macro_pullback",
    "volatility_regime_mean_reversion",
    "cross_horizon_tsmom_volscale",
)

COLAB_VOL_INTEL_ALPHA4_FAMILIES: tuple[str, ...] = (
    "vi_vol_squeeze_breakout",
    "vi_iv_spike_fade",
    "vi_vrp_trend_filter",
    "vi_adaptive_vol_hybrid",
)

COLAB_PHASE11_PARTICIPANT6_FAMILIES: tuple[str, ...] = (
    "forced_liquidation_cascade_reversal",
    "dealer_gamma_pin_exhaustion",
    "crowded_algo_herding_contrarian",
    "flow_toxicity_vpin_absorption",
    "session_fix_rebalance_flow",
    "funding_carry_squeeze_asymmetry",
)


def detect_colab_gpu_profile() -> dict[str, Any]:
    """Auto-detect Colab GPU tier (H100/A100/L4/T4/CPU) and return tuned batch/grid settings."""
    try:
        import cupy as cp
        dev = cp.cuda.Device(0)
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props["name"].decode("utf-8", errors="ignore") if isinstance(props["name"], bytes) else str(props["name"])
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        vram_gb = float(total_b) / (1024.0 ** 3)
        name_u = name.upper()
        if "H100" in name_u or vram_gb >= 70.0:
            tier, chunk, n_sl_a, n_sl_p, n_tp, ptp, est = "H100", 16_000_000, 48, 16, 64, True, 40_000_000
        elif "A100" in name_u or vram_gb >= 35.0:
            tier, chunk, n_sl_a, n_sl_p, n_tp, ptp, est = "A100", 12_000_000, 40, 12, 48, True, 20_000_000
        elif "L4" in name_u or vram_gb >= 20.0:
            tier, chunk, n_sl_a, n_sl_p, n_tp, ptp, est = "L4", 6_000_000, 32, 8, 32, False, 8_000_000
        else:
            tier, chunk, n_sl_a, n_sl_p, n_tp, ptp, est = "T4", 4_000_000, 24, 8, 32, False, 2_500_000
        return {
            "backend": "cupy_fp32",
            "tier": tier,
            "gpu_name": name,
            "vram_gb": round(vram_gb, 2),
            "free_vram_gb": round(float(free_b) / (1024.0 ** 3), 2),
            "chunk_configs": chunk,
            "n_sl_atr": n_sl_a,
            "n_sl_pct": n_sl_p,
            "n_tp": n_tp,
            "include_ptp": ptp,
            "max_hits_verify": 16,
            "est_bt_per_sec": est,
        }
    except Exception:
        return {
            "backend": "cpu_fallback",
            "tier": "CPU",
            "gpu_name": "No CUDA GPU detected",
            "vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "chunk_configs": 250_000,
            "n_sl_atr": 12,
            "n_sl_pct": 4,
            "n_tp": 16,
            "include_ptp": False,
            "max_hits_verify": 8,
            "est_bt_per_sec": 25_000,
        }


def build_colab_31_family_signals(
    bars_data: Any,
    lookbacks: Sequence[int] = (10, 14, 20, 28, 40, 55, 80, 120, 160),
    thresholds: Sequence[float] = (0.85, 1.0, 1.25),
    include_zscore_mr: bool = True,
    repo_dir: str | Path | None = None,
    min_sl_dist: float = 0.01,
    only_families: Sequence[str] | None = None,
    include_phase5_alphas: bool = True,
    include_vol_intelligence: bool = True,
    include_phase11_alphas: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build strictly causal int8 signal matrix across ALL 37/41/43/47 strategy families + native bank.

    100% backwards-compatible with Colab v4/v5/v6 callers. Automatically supports:
      - Phase 5 macro-crisis & short-balanced alphas (`include_phase5_alphas=True`, +6)
      - Adaptive Volatility Intelligence GVZ/VRP alphas (`include_vol_intelligence=True`, +4)
      - Phase 11 participant-behavior alphas (`include_phase11_alphas=False`, +6)
    """
    if repo_dir is not None and str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    allow = set(only_families) if only_families else None
    rows: list[np.ndarray] = []
    specs: list[dict[str, Any]] = []

    # 1. Native parameterized Donchian/EMA/Z-score lookback bank (dense GPU scaling)
    for lb in lookbacks:
        lb_i = int(lb)
        for fam in (("donchian_breakout", "ema_cross", "zscore_mr") if include_zscore_mr else ("donchian_breakout", "ema_cross")):
            if allow is not None and fam not in allow:
                continue
            sp: dict[str, Any] = {"family": fam, "lookback": lb_i, "source": "native"}
            if fam == "ema_cross":
                sp["fast"] = max(5, lb_i // 3)
            elif fam == "zscore_mr":
                sp["z_thresh"] = 2.0
            rows.append(_compute_single_signal(bars_data.high, bars_data.low, bars_data.close, sp))
            specs.append(sp)

    # 2. All 6 Phase 3/4 causal alphas (strictly prefix-invariant)
    try:
        from xau_factory.features.phase3_alphas import compute_phase3_alpha
        for fam in COLAB_PHASE3_ALPHA6_FAMILIES:
            if allow is not None and fam not in allow:
                continue
            for th in thresholds:
                th_f = round(float(th), 4)
                sig_a, _, _ = compute_phase3_alpha(bars_data, fam, threshold=th_f)
                rows.append(np.ascontiguousarray(sig_a, dtype=np.int8))
                specs.append({"family": fam, "threshold": th_f, "source": "phase3_alpha"})
    except Exception as exc:
        print(f"[WARN] Could not import phase3_alphas ({exc}); continuing with remaining families.")

    # 3. All 6 Phase 5 macro-crisis & short-balanced causal alphas
    if include_phase5_alphas:
        try:
            from xau_factory.features.phase5_alphas import compute_phase5_alpha
            for fam in COLAB_PHASE5_ALPHA6_FAMILIES:
                if allow is not None and fam not in allow:
                    continue
                for th in thresholds:
                    th_f = round(float(th), 4)
                    sig_p5, _, _ = compute_phase5_alpha(bars_data, fam, threshold=th_f)
                    rows.append(np.ascontiguousarray(sig_p5, dtype=np.int8))
                    specs.append({"family": fam, "threshold": th_f, "source": "phase5_alpha"})
        except Exception as exc:
            print(f"[WARN] Could not import phase5_alphas ({exc}); continuing with 31 families.")

    # 3b. All 4 Adaptive Volatility Intelligence causal alphas (GVZ/VRP module)
    if include_vol_intelligence:
        try:
            from xau_factory.features.volatility_intelligence import compute_vol_intelligence_alpha
            for fam in COLAB_VOL_INTEL_ALPHA4_FAMILIES:
                if allow is not None and fam not in allow:
                    continue
                for th in thresholds:
                    th_f = round(float(th), 4)
                    sig_vi, _, _ = compute_vol_intelligence_alpha(bars_data, fam, threshold=th_f)
                    rows.append(np.ascontiguousarray(sig_vi, dtype=np.int8))
                    specs.append({"family": fam, "threshold": th_f, "source": "vol_intelligence"})
        except Exception as exc:
            print(f"[WARN] Could not import volatility_intelligence ({exc}); continuing without vol_intelligence.")

    # 3c. All 6 Phase 11 participant-behavior & microstructure causal alphas
    if include_phase11_alphas:
        try:
            from xau_factory.features.phase11_participant_alphas import compute_phase11_alpha
            for fam in COLAB_PHASE11_PARTICIPANT6_FAMILIES:
                if allow is not None and fam not in allow:
                    continue
                for th in thresholds:
                    th_f = round(float(th), 4)
                    sig_p11, _, _ = compute_phase11_alpha(bars_data, fam, threshold=th_f)
                    rows.append(np.ascontiguousarray(sig_p11, dtype=np.int8))
                    specs.append({"family": fam, "threshold": th_f, "source": "phase11_alpha"})
        except Exception as exc:
            print(f"[WARN] Could not import phase11_participant_alphas ({exc}); continuing without phase11_alpha.")

    # 4. Remaining 25 full xau_factory families (strictly causal FeatureBank)
    try:
        from xau_factory.genome.compiler import build_feature_bank, compute_entry_signal
        need_base = [f for f in COLAB_31_BASE25_FAMILIES if allow is None or f in allow]
        if need_base:
            fb = build_feature_bank(
                bars_data, fred_df=None,
                hmm_train_end_idx=max(150, len(bars_data) // 3),
                htf_bars_map={"4H": bars_data, "1D": bars_data},
                min_sl_dist=float(min_sl_dist),
            )
            for fam in need_base:
                for th in thresholds:
                    th_f = round(float(th), 4)
                    sig_f, _, _ = compute_entry_signal(fb, fam, th_f)
                    rows.append(np.ascontiguousarray(sig_f, dtype=np.int8))
                    specs.append({"family": fam, "threshold": th_f, "source": "xau_factory"})
    except Exception as exc:
        print(f"[WARN] Could not build xau_factory 25-family bank ({exc}); keeping native + phase3/5/11/vi alphas.")

    if not rows:
        raise ValueError(f"build_colab_31_family_signals produced 0 rows (only_families={only_families})")
    return np.ascontiguousarray(np.vstack(rows), dtype=np.int8), specs


def build_colab_37_family_signals(
    bars_data: Any,
    lookbacks: Sequence[int] = (10, 14, 20, 28, 40, 55, 80, 120, 160),
    thresholds: Sequence[float] = (0.85, 1.0, 1.25),
    include_zscore_mr: bool = True,
    repo_dir: str | Path | None = None,
    min_sl_dist: float = 0.01,
    only_families: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Explicit Colab v5/v6 helper returning all 37 strategy families + native lookback bank."""
    return build_colab_31_family_signals(
        bars_data=bars_data,
        lookbacks=lookbacks,
        thresholds=thresholds,
        include_zscore_mr=include_zscore_mr,
        repo_dir=repo_dir,
        min_sl_dist=min_sl_dist,
        only_families=only_families,
        include_phase5_alphas=True,
        include_vol_intelligence=False,
        include_phase11_alphas=False,
    )


def build_colab_41_family_signals(
    bars_data: Any,
    lookbacks: Sequence[int] = (10, 14, 20, 28, 40, 55, 80, 120, 160),
    thresholds: Sequence[float] = (0.85, 1.0, 1.25),
    include_zscore_mr: bool = True,
    repo_dir: str | Path | None = None,
    min_sl_dist: float = 0.01,
    only_families: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Colab helper returning 41 strategy families (37 + 4 Volatility Intelligence) + native bank."""
    return build_colab_31_family_signals(
        bars_data=bars_data,
        lookbacks=lookbacks,
        thresholds=thresholds,
        include_zscore_mr=include_zscore_mr,
        repo_dir=repo_dir,
        min_sl_dist=min_sl_dist,
        only_families=only_families,
        include_phase5_alphas=True,
        include_vol_intelligence=True,
        include_phase11_alphas=False,
    )


def build_colab_43_family_signals(
    bars_data: Any,
    lookbacks: Sequence[int] = (10, 14, 20, 28, 40, 55, 80, 120, 160),
    thresholds: Sequence[float] = (0.85, 1.0, 1.25),
    include_zscore_mr: bool = True,
    repo_dir: str | Path | None = None,
    min_sl_dist: float = 0.01,
    only_families: Sequence[str] | None = None,
    include_vol_intelligence: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Phase 11/12 Colab helper returning 43 families (or 47 with `include_vol_intelligence=True`)."""
    return build_colab_31_family_signals(
        bars_data=bars_data,
        lookbacks=lookbacks,
        thresholds=thresholds,
        include_zscore_mr=include_zscore_mr,
        repo_dir=repo_dir,
        min_sl_dist=min_sl_dist,
        only_families=only_families,
        include_phase5_alphas=True,
        include_vol_intelligence=include_vol_intelligence,
        include_phase11_alphas=True,
    )


def _select_class_balanced_targets(
    prev_hits: Sequence[dict[str, Any]],
    top_refine_targets: int = 12,
    max_fams_per_stf: int = 4,
    min_per_class: int = 2,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], list[str]]]:
    """Select top winning `(symbol, tf)` targets balanced across ALL asset classes with plateaus.

    Guarantees up to `min_per_class` winners per active asset class (round-robin ordered by each
    class's best plateau score) before filling any remaining quota globally, preventing high-variance
    Crypto hits from crowding out FX, Metals, Energy, or US Indices.
    """
    sorted_hits = sorted(prev_hits, key=lambda x: float(x.get("plateau_score", 0.0)), reverse=True)
    fam_by_stf: dict[tuple[str, str], list[str]] = {}
    best_score_by_stf: dict[tuple[str, str], float] = {}
    for h in sorted_hits:
        sym = str(h.get("symbol", "")).upper()
        tf = str(h.get("timeframe", ""))
        sig_spec = h.get("sig_spec")
        if not sym or not tf or not isinstance(sig_spec, dict) or "family" not in sig_spec:
            continue
        stf = (sym, tf)
        fm = str(sig_spec["family"])
        sc = float(h.get("plateau_score", 0.0))
        if stf not in best_score_by_stf or sc > best_score_by_stf[stf]:
            best_score_by_stf[stf] = sc
        lst = fam_by_stf.setdefault(stf, [])
        if fm not in lst and len(lst) < max_fams_per_stf:
            lst.append(fm)

    if top_refine_targets <= 0 or not fam_by_stf:
        return [], fam_by_stf

    stfs_by_class: dict[str, list[tuple[str, str]]] = {}
    for stf in sorted(best_score_by_stf.keys(), key=lambda k: best_score_by_stf[k], reverse=True):
        cls = SYMBOL_ASSET_CLASS.get(stf[0], "Other")
        stfs_by_class.setdefault(cls, []).append(stf)

    ordered_classes = sorted(
        stfs_by_class.keys(),
        key=lambda c: best_score_by_stf[stfs_by_class[c][0]],
        reverse=True,
    )

    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    # Pass 1: guaranteed per-class representation (round-robin up to min_per_class)
    for slot in range(max(1, min_per_class)):
        for cls in ordered_classes:
            cls_list = stfs_by_class[cls]
            if slot < len(cls_list):
                cand = cls_list[slot]
                if cand not in seen:
                    selected.append(cand)
                    seen.add(cand)
                    if len(selected) >= top_refine_targets:
                        return selected, fam_by_stf

    # Pass 2: fill any remaining quota globally by best plateau_score
    for stf in sorted(best_score_by_stf.keys(), key=lambda k: best_score_by_stf[k], reverse=True):
        if stf not in seen:
            selected.append(stf)
            seen.add(stf)
            if len(selected) >= top_refine_targets:
                break

    return selected, fam_by_stf


def _build_micro_refinement_sl_matrix(
    c: np.ndarray,
    atr: np.ndarray,
    min_sl: float,
    anchor_hits: Sequence[dict[str, Any]],
    step: float = 0.05,
    primary_radius: int = 6,
    secondary_radius: int = 4,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build monotonic `0.05`-step ATR/pct SL neighborhood matrix around winning Round 2 anchors."""
    atr32 = np.asarray(atr, dtype=np.float32)
    c32 = np.asarray(c, dtype=np.float32)
    min_sl32 = np.float32(min_sl)

    atr_anchors: list[float] = []
    pct_anchors: list[float] = []
    for h in sorted(anchor_hits, key=lambda x: float(x.get("plateau_score", 0.0)), reverse=True):
        sp = h.get("sl_spec")
        if not isinstance(sp, dict):
            continue
        t = str(sp.get("type", ""))
        v = float(sp.get("value", 0.0))
        if v <= 0.0:
            continue
        if t == "atr_mult" and all(abs(v - a) > 1e-6 for a in atr_anchors):
            atr_anchors.append(v)
        elif t == "pct_close" and all(abs(v - p) > 1e-6 for p in pct_anchors):
            pct_anchors.append(v)

    def _expand_vals(anchors: list[float], floor: float, max_anchors: int = 3) -> list[float]:
        chosen: set[float] = set()
        for idx, anchor in enumerate(anchors[:max_anchors]):
            rad = primary_radius if idx == 0 else secondary_radius
            if idx > 0 and any(abs(anchor - x) <= step * 3.0 for x in chosen):
                continue
            start = max(floor, round(anchor - rad * step, 4))
            for k in range(2 * rad + 1):
                chosen.add(round(start + k * step, 4))
        return sorted(chosen)

    atr_vals = _expand_vals(atr_anchors, floor=0.25) if atr_anchors else []
    pct_vals = _expand_vals(pct_anchors, floor=0.10) if pct_anchors else []
    if not atr_vals and not pct_vals:
        atr_vals = _expand_vals([1.50], floor=0.25)
        pct_vals = _expand_vals([1.00], floor=0.10)

    rows: list[np.ndarray] = []
    specs: list[dict[str, Any]] = []
    for mf in atr_vals:
        rows.append(np.maximum(atr32 * np.float32(mf), min_sl32))
        specs.append({"type": "atr_mult", "value": float(round(mf, 6))})
    for pf in pct_vals:
        rows.append(np.maximum(c32 * np.float32(pf / 100.0), min_sl32))
        specs.append({"type": "pct_close", "value": float(round(pf, 6))})
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32), specs


def build_gpu_micro_exit_grid(
    anchor_tp_min: float | None = None,
    anchor_tp_max: float | None = None,
    n_tp: int = 16,
    be_opts: Sequence[float] = (0.0, 0.75, 1.0, 1.25, 1.5, 2.0),
    tr_opts: Sequence[float] = (0.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.5),
    include_partial_tp: bool = False,
) -> dict[str, np.ndarray]:
    """Generate denser Round 3 TP/BE/Trail micro-refinement exit grid around winning anchors."""
    if anchor_tp_min is not None and anchor_tp_max is not None and anchor_tp_max > 0.0:
        lo = max(0.4, float(anchor_tp_min) - 0.75)
        hi = min(10.0, max(lo + 0.5, float(anchor_tp_max) + 0.75))
        tps = np.linspace(lo, hi, n_tp)
    else:
        tps = np.linspace(0.5, 8.0, n_tp)

    ptp_opts = ((0.0, 0.0), (1.0, 0.5)) if include_partial_tp else ((0.0, 0.0),)
    tp_l, be_l, ptp_l, pf_l, tr_l, hd_l, ad_l, cd_l = [], [], [], [], [], [], [], []
    for tp in tps:
        for ptp, pf in ptp_opts:
            for be in be_opts:
                for tr in tr_opts:
                    for hd in (0, 24, 48, 96):
                        for ad in (0, 1, -1):
                            for cd in (0, 2):
                                if ad != 0 and cd != 0:
                                    continue
                                tp_l.append(float(tp))
                                be_l.append(float(be))
                                ptp_l.append(float(ptp))
                                pf_l.append(float(pf))
                                tr_l.append(float(tr))
                                hd_l.append(int(hd))
                                ad_l.append(int(ad))
                                cd_l.append(int(cd))
    return {
        "tp_r": np.array(tp_l, dtype=np.float32),
        "be_tr": np.array(be_l, dtype=np.float32),
        "ptp_r": np.array(ptp_l, dtype=np.float32),
        "ptp_frac": np.array(pf_l, dtype=np.float32),
        "trail": np.array(tr_l, dtype=np.float32),
        "hold": np.array(hd_l, dtype=np.int32),
        "allow_dir": np.array(ad_l, dtype=np.int8),
        "cooldown": np.array(cd_l, dtype=np.int8),
    }


def _compact_hit_record(hit: dict[str, Any]) -> dict[str, Any]:
    sym = str(hit.get("symbol", "")).upper()
    sig_spec = hit.get("sig_spec") if isinstance(hit.get("sig_spec"), dict) else {}
    sl_spec = hit.get("sl_spec") if isinstance(hit.get("sl_spec"), dict) else {}
    return {
        "symbol": sym,
        "asset_class": SYMBOL_ASSET_CLASS.get(sym, "Other"),
        "timeframe": hit.get("timeframe"),
        "family": sig_spec.get("family"),
        "lookback": sig_spec.get("lookback"),
        "threshold": sig_spec.get("threshold"),
        "sl_spec": sl_spec,
        "net_r": round(float(hit.get("net_r", 0.0)), 4),
        "mean_r_yr": round(float(hit.get("mean_r_yr", 0.0)), 3),
        "max_dd_r": round(float(hit.get("max_dd_r", 0.0)), 4),
        "sharpe_est": round(float(hit.get("sharpe_est", 0.0)), 4),
        "n_trades": int(hit.get("n_trades", 0)),
        "plateau_pos_frac": round(float(hit.get("plateau_pos_frac", 0.0)), 3),
        "plateau_score": round(float(hit.get("plateau_score", 0.0)), 4),
    }


def _write_colab_live_summary(
    drive_cache: Path,
    gpu_tier: str,
    current_round: int,
    rounds_total: int,
    completed_chunks: int,
    total_evals: int,
    all_hits: Sequence[dict[str, Any]],
    sweep_profile: str,
    min_sharpe_arg: float | None,
    elapsed_sec: float,
    version: str = "v6",
    n_signal_families: int = 37,
) -> Path:
    """Write lightweight `colab_live_summary.json` after every chunk for instant Drive monitoring."""
    sorted_hits = sorted(all_hits, key=lambda r: float(r.get("plateau_score", 0.0)), reverse=True)
    class_counts: dict[str, int] = {}
    top_by_class: dict[str, list[dict[str, Any]]] = {}
    top_by_symbol: dict[str, dict[str, Any]] = {}
    for h in sorted_hits:
        sym = str(h.get("symbol", "")).upper()
        cls = SYMBOL_ASSET_CLASS.get(sym, "Other")
        class_counts[cls] = class_counts.get(cls, 0) + 1
        rec = _compact_hit_record(h)
        cls_lst = top_by_class.setdefault(cls, [])
        if len(cls_lst) < 2:
            cls_lst.append(rec)
        if sym and sym not in top_by_symbol:
            top_by_symbol[sym] = rec

    # Class-balanced top 10 summary (1 best per class first, then fill globally to 10)
    top10_summary: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, Any, Any, float]] = set()
    for cls in sorted(top_by_class.keys(), key=lambda c: top_by_class[c][0]["plateau_score"], reverse=True):
        rec = top_by_class[cls][0]
        k = (rec["symbol"], rec["timeframe"], rec["family"], rec["plateau_score"])
        if k not in seen_keys:
            top10_summary.append(rec)
            seen_keys.add(k)
            if len(top10_summary) >= 10:
                break
    if len(top10_summary) < 10:
        for h in sorted_hits:
            rec = _compact_hit_record(h)
            k = (rec["symbol"], rec["timeframe"], rec["family"], rec["plateau_score"])
            if k not in seen_keys:
                top10_summary.append(rec)
                seen_keys.add(k)
                if len(top10_summary) >= 10:
                    break

    n_trials_safe = max(int(total_evals), 2)
    payload = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": str(version),
        "n_signal_families": int(n_signal_families),
        "gpu_tier": str(gpu_tier),
        "sweep_profile": sweep_profile,
        "round": int(current_round),
        "rounds_total": int(rounds_total),
        "completed_chunks": int(completed_chunks),
        "total_evals": int(total_evals),
        "elapsed_sec": round(float(elapsed_sec), 2),
        "min_sharpe_mode": "asset_class_aware_v6" if min_sharpe_arg is None else float(min_sharpe_arg),
        "dsr_lucky_max_sharpe_18y": round(float(expected_lucky_max_sharpe(n_trials_safe, 18.0)), 4),
        "dsr_lucky_max_sharpe_5y": round(float(expected_lucky_max_sharpe(n_trials_safe, 5.0)), 4),
        "class_counts": class_counts,
        "top10_summary": top10_summary,
        "top_by_class": top_by_class,
        "top_by_symbol": top_by_symbol,
    }
    out_path = drive_cache / "colab_live_summary.json"
    text = json.dumps(payload, indent=2)
    tmp_path = drive_cache / "colab_live_summary.json.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(out_path)
    except OSError:
        out_path.write_text(text, encoding="utf-8")
    return out_path


def run_autonomous_self_training_gpu_loop(
    repo_dir: str | Path,
    drive_cache: str | Path,
    sweep_profile: str = "swing_30m_1d",
    rounds: int = 3,
    lookbacks: Sequence[int] = (10, 14, 20, 28, 40, 55, 80, 120, 160),
    min_trades: int = 35,
    min_sharpe: float | None = None,
    disc_end_utc: str = DEFAULT_DISCOVERY_END_UTC,
    top_refine_targets: int = 12,
    gpu_profile: dict[str, Any] | None = None,
    include_phase11_alphas: bool = False,
) -> dict[str, Any]:
    """Autonomous 3-round Discovery self-training GPU sweep + class-balanced refinement + live monitor.

    Backwards-compatible with Colab v4/v5/v6 callers (`min_sharpe=<float>` honored verbatim;
    `gpu_plateau_checkpoints_v4.sqlite` schema unchanged). When `include_phase11_alphas=True`,
    activates Colab v7 43-family sweeps (adds the 6 Phase 11 participant-behavior alphas).
    When `min_sharpe=None`, applies `default_min_sharpe_for_symbol(sym)` per asset class
    (FX/Metals 0.45, Index/Energy 0.60, Crypto 0.85).

    Round 1: Broad 37/43-family sweep across `targets` using GPU-auto-tuned SL/TP plateau grid.
    Round 2: Class-balanced dense lookback/threshold/SL/TP refinement around Round 1 winners.
    Round 3+: Micro-refinement (`0.05`-step ATR/pct SL neighborhood + denser TP/BE/Trail exits)
              around top class-balanced Round 2 winners (strictly Discovery <= 2021-12-31 UTC).
    Final: Runs CPU 50-digit Exact Decimal + causal EXP3/Macro/optional Phase 6 Meta-Brain audit,
           writes `colab_live_summary.json` after EVERY chunk, `colab_self_learning_journal.md`,
           and `phase4_colab_exact_parity_report.json`.
    """
    t_start = time.perf_counter()
    prof = gpu_profile or detect_colab_gpu_profile()
    root = Path(repo_dir)
    dcache = Path(drive_cache)
    dcache.mkdir(parents=True, exist_ok=True)
    ckpt_db = dcache / "gpu_plateau_checkpoints_v4.sqlite"
    live_summary_path = dcache / "colab_live_summary.json"
    targets = build_sweep_targets(root, profile=sweep_profile)

    sig_builder = build_colab_43_family_signals if include_phase11_alphas else build_colab_37_family_signals
    ver_tag = "v7" if include_phase11_alphas else "v6"
    n_fams_label = 43 if include_phase11_alphas else 37

    n_sl_a = int(prof["n_sl_atr"])
    n_sl_p = int(prof["n_sl_pct"])
    n_tp = int(prof["n_tp"])
    chunk_cfg = int(prof["chunk_configs"])
    inc_ptp = bool(prof["include_ptp"])
    tier = str(prof["tier"])
    ms_desc = "asset-class-aware (FX/Metals=0.45, Idx/Energy=0.60, Crypto=0.85)" if min_sharpe is None else f"{float(min_sharpe):.2f}"

    print(
        f"=== PROJECT XAU {ver_tag} ({n_fams_label} FAMILIES) AUTONOMOUS SELF-TRAINING LOOP | GPU={tier} ({prof['gpu_name']}, "
        f"{prof['vram_gb']}GB) | profile={sweep_profile} | rounds={rounds} | targets={len(targets)} ==="
    )
    print(f"    Batch={chunk_cfg:,} | SL={n_sl_a}+{n_sl_p} | TP={n_tp} (partial={inc_ptp}) | min_sharpe={ms_desc} | Discovery <= {disc_end_utc}")

    round_logs: list[dict[str, Any]] = []
    all_hits: list[dict[str, Any]] = []
    total_evals = 0
    completed_chunks = 0

    def _chunk_tag(rnd: int, sym: str, tf: str, detail: str, eff_ms: float) -> str:
        # Preserve exact v4/v5 tag format when caller passes an explicit float min_sharpe
        if min_sharpe is not None:
            return f"v4r{rnd}_{sym}_{tf}_{detail}"
        prefix = "v7" if include_phase11_alphas else "v6"
        return f"{prefix}r{rnd}_{sym}_{tf}_{detail}_ms{int(round(eff_ms * 100))}"

    # Round 1: Broad 37/43-family sweep
    exits_r1 = build_gpu_massive_exit_grid(n_tp=n_tp, include_partial_tp=inc_ptp)
    r1_evals = 0
    r1_hits: list[dict[str, Any]] = []
    for sym, tf, pq_path in targets:
        if not pq_path.exists():
            continue
        eff_ms = default_min_sharpe_for_symbol(sym) if min_sharpe is None else float(min_sharpe)
        bdict, bdata = resample_parquet_discovery(pq_path, tf, disc_end_utc=disc_end_utc)
        min_sl = float(GPU_ASSET_COSTS[sym]["min_sl"])
        sig_mat, sig_specs = sig_builder(
            bdata, lookbacks=lookbacks, thresholds=(1.0,), include_zscore_mr=True,
            repo_dir=root, min_sl_dist=min_sl,
        )
        sl_mat, sl_specs = build_colab_sl_matrix(bdict["close"], bdict["atr"], min_sl=min_sl, n_atr=n_sl_a, n_pct=n_sl_p)
        tag = _chunk_tag(1, sym, tf, f"{sweep_profile}_s{len(sig_specs)}_sl{len(sl_specs)}_e{len(exits_r1['tp_r'])}", eff_ms)
        res = run_cupy_fp32_multi_asset_sweep(
            symbol=sym, bars_dict=bdict, sig_mat=sig_mat, sl_mat=sl_mat, exits=exits_r1,
            chunk_configs=chunk_cfg, min_trades=min_trades, min_sharpe=eff_ms,
            checkpoint_db=ckpt_db, chunk_tag=tag, timeframe=tf,
            sig_specs=sig_specs, sl_specs=sl_specs,
        )
        ev = int(res["total_evals"])
        r1_evals += ev
        total_evals += ev
        completed_chunks += 1
        top_t = res["top50"][:8]
        r1_hits.extend(top_t)
        all_hits.extend(top_t)
        live_summary_path = _write_colab_live_summary(
            drive_cache=dcache, gpu_tier=tier, current_round=1, rounds_total=rounds,
            completed_chunks=completed_chunks, total_evals=total_evals, all_hits=all_hits,
            sweep_profile=sweep_profile, min_sharpe_arg=min_sharpe,
            elapsed_sec=time.perf_counter() - t_start,
            version=ver_tag, n_signal_families=n_fams_label,
        )
        status_s = "CACHED" if res.get("skipped_cached") else f"{res['evals_per_sec']:,.0f} bt/s"
        print(f"  [R1 {sym:7s} {tf:3s}] ms={eff_ms:.2f} | {ev:,} bt ({status_s}) | plateaus={len(res['top50'])}")

    round_logs.append({"round": 1, "kind": f"broad_{n_fams_label}_family", "evals": r1_evals, "hits_kept": len(r1_hits)})

    # Round 2+: Class-balanced neighborhood refinement (R2) and 0.05-step micro-refinement (R3+)
    prev_hits = sorted(r1_hits, key=lambda x: float(x.get("plateau_score", 0.0)), reverse=True)
    for rnd in range(2, max(1, rounds) + 1):
        is_micro = rnd >= 3
        ranked_stfs, fam_by_stf = _select_class_balanced_targets(
            prev_hits,
            top_refine_targets=top_refine_targets,
            max_fams_per_stf=3 if is_micro else 4,
            min_per_class=2,
        )
        if not ranked_stfs:
            break

        cls_picked: dict[str, int] = {}
        for s_p, _ in ranked_stfs:
            c_p = SYMBOL_ASSET_CLASS.get(s_p, "Other")
            cls_picked[c_p] = cls_picked.get(c_p, 0) + 1
        print(f"  [R{rnd} TARGETS] {len(ranked_stfs)} class-balanced targets: {cls_picked}")

        rnd_evals = 0
        rnd_hits: list[dict[str, Any]] = []
        if not is_micro:
            n_tp_ref = min(64, n_tp + 16)
            exits_ref = build_gpu_massive_exit_grid(n_tp=n_tp_ref, include_partial_tp=inc_ptp)
            dense_lbs = tuple(sorted({max(6, lb + d) for lb in lookbacks[:6] for d in (-4, -2, 0, 2, 4)}))
            dense_ths = (0.75, 0.90, 1.00, 1.15, 1.30, 1.50)
            for sym, tf in ranked_stfs:
                pq_path = resolve_asset_parquet_path(root, sym)
                if not pq_path.exists():
                    continue
                eff_ms = default_min_sharpe_for_symbol(sym) if min_sharpe is None else float(min_sharpe)
                bdict, bdata = resample_parquet_discovery(pq_path, tf, disc_end_utc=disc_end_utc)
                min_sl = float(GPU_ASSET_COSTS[sym]["min_sl"])
                win_fams = fam_by_stf[(sym, tf)]
                sig_mat, sig_specs = sig_builder(
                    bdata, lookbacks=dense_lbs, thresholds=dense_ths, include_zscore_mr=True,
                    repo_dir=root, min_sl_dist=min_sl, only_families=win_fams,
                )
                sl_mat, sl_specs = build_colab_sl_matrix(
                    bdict["close"], bdict["atr"], min_sl=min_sl,
                    n_atr=min(48, n_sl_a + 12), n_pct=min(16, n_sl_p + 4),
                )
                tag = _chunk_tag(rnd, sym, tf, f"f{len(win_fams)}_s{len(sig_specs)}_sl{len(sl_specs)}_e{len(exits_ref['tp_r'])}", eff_ms)
                res = run_cupy_fp32_multi_asset_sweep(
                    symbol=sym, bars_dict=bdict, sig_mat=sig_mat, sl_mat=sl_mat, exits=exits_ref,
                    chunk_configs=chunk_cfg, min_trades=min_trades, min_sharpe=eff_ms,
                    checkpoint_db=ckpt_db, chunk_tag=tag, timeframe=tf,
                    sig_specs=sig_specs, sl_specs=sl_specs,
                )
                ev = int(res["total_evals"])
                rnd_evals += ev
                total_evals += ev
                completed_chunks += 1
                top_t = res["top50"][:8]
                rnd_hits.extend(top_t)
                all_hits.extend(top_t)
                live_summary_path = _write_colab_live_summary(
                    drive_cache=dcache, gpu_tier=tier, current_round=rnd, rounds_total=rounds,
                    completed_chunks=completed_chunks, total_evals=total_evals, all_hits=all_hits,
                    sweep_profile=sweep_profile, min_sharpe_arg=min_sharpe,
                    elapsed_sec=time.perf_counter() - t_start,
                    version=ver_tag, n_signal_families=n_fams_label,
                )
                print(f"  [R{rnd} REFINE {sym:7s} {tf:3s}] ms={eff_ms:.2f} | fams={win_fams} | {ev:,} bt | plateaus={len(res['top50'])}")
            round_logs.append({"round": rnd, "kind": "neighborhood_refine", "evals": rnd_evals, "targets_refined": len(ranked_stfs), "hits_kept": len(rnd_hits)})
        else:
            # Round 3+: 0.05-step ATR/pct SL micro-refinement + denser TP/BE/Trail exits
            n_tp_r3 = 12 if tier == "CPU" else (16 if (tier == "T4" or inc_ptp) else 20)
            be_r3 = (0.0, 0.75, 1.0, 1.25, 1.5, 2.0) if tier in ("CPU", "T4") else (0.0, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
            tr_r3 = (0.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.5) if tier in ("CPU", "T4") else (0.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5)
            for sym, tf in ranked_stfs:
                pq_path = resolve_asset_parquet_path(root, sym)
                if not pq_path.exists():
                    continue
                eff_ms = default_min_sharpe_for_symbol(sym) if min_sharpe is None else float(min_sharpe)
                bdict, bdata = resample_parquet_discovery(pq_path, tf, disc_end_utc=disc_end_utc)
                min_sl = float(GPU_ASSET_COSTS[sym]["min_sl"])
                win_fams = fam_by_stf[(sym, tf)]
                stf_anchors = [
                    h for h in prev_hits
                    if str(h.get("symbol", "")).upper() == sym and str(h.get("timeframe", "")) == tf
                ][:6]

                lb_anchors: list[int] = []
                th_anchors: list[float] = []
                tp_anchors: list[float] = []
                for ah in stf_anchors:
                    sp = ah.get("sig_spec") if isinstance(ah.get("sig_spec"), dict) else {}
                    if "lookback" in sp:
                        lb_i = int(sp["lookback"])
                        if lb_i not in lb_anchors and len(lb_anchors) < 2:
                            lb_anchors.append(lb_i)
                    if "threshold" in sp:
                        th_f = round(float(sp["threshold"]), 4)
                        if all(abs(th_f - x) > 1e-6 for x in th_anchors) and len(th_anchors) < 2:
                            th_anchors.append(th_f)
                    ep_a = ah.get("exit_params") if isinstance(ah.get("exit_params"), dict) else {}
                    tp_v = float(ep_a.get("tp_r", 0.0))
                    if tp_v > 0.0:
                        tp_anchors.append(tp_v)

                if lb_anchors:
                    micro_lbs = tuple(sorted({max(4, lb - 2) + k for lb in lb_anchors for k in range(5)}))
                else:
                    micro_lbs = tuple(lookbacks[:2])
                if th_anchors:
                    micro_ths = tuple(sorted({round(max(0.40, th - 0.10) + 0.05 * k, 4) for th in th_anchors for k in range(5)}))
                else:
                    micro_ths = (0.90, 1.00, 1.10)

                sig_mat, sig_specs = sig_builder(
                    bdata, lookbacks=micro_lbs, thresholds=micro_ths, include_zscore_mr=True,
                    repo_dir=root, min_sl_dist=min_sl, only_families=win_fams,
                )
                sl_mat, sl_specs = _build_micro_refinement_sl_matrix(
                    bdict["close"], bdict["atr"], min_sl=min_sl, anchor_hits=stf_anchors, step=0.05,
                )
                exits_micro = build_gpu_micro_exit_grid(
                    anchor_tp_min=min(tp_anchors) if tp_anchors else None,
                    anchor_tp_max=max(tp_anchors) if tp_anchors else None,
                    n_tp=n_tp_r3,
                    be_opts=be_r3,
                    tr_opts=tr_r3,
                    include_partial_tp=inc_ptp,
                )
                tag = _chunk_tag(rnd, sym, tf, f"f{len(win_fams)}_s{len(sig_specs)}_sl{len(sl_specs)}_e{len(exits_micro['tp_r'])}", eff_ms)
                res = run_cupy_fp32_multi_asset_sweep(
                    symbol=sym, bars_dict=bdict, sig_mat=sig_mat, sl_mat=sl_mat, exits=exits_micro,
                    chunk_configs=chunk_cfg, min_trades=min_trades, min_sharpe=eff_ms,
                    checkpoint_db=ckpt_db, chunk_tag=tag, timeframe=tf,
                    sig_specs=sig_specs, sl_specs=sl_specs,
                )
                ev = int(res["total_evals"])
                rnd_evals += ev
                total_evals += ev
                completed_chunks += 1
                top_t = res["top50"][:8]
                rnd_hits.extend(top_t)
                all_hits.extend(top_t)
                live_summary_path = _write_colab_live_summary(
                    drive_cache=dcache, gpu_tier=tier, current_round=rnd, rounds_total=rounds,
                    completed_chunks=completed_chunks, total_evals=total_evals, all_hits=all_hits,
                    sweep_profile=sweep_profile, min_sharpe_arg=min_sharpe,
                    elapsed_sec=time.perf_counter() - t_start,
                    version=ver_tag, n_signal_families=n_fams_label,
                )
                print(
                    f"  [R{rnd} MICRO-0.05 {sym:7s} {tf:3s}] ms={eff_ms:.2f} | fams={win_fams} | "
                    f"sl={len(sl_specs)} | e={len(exits_micro['tp_r'])} | {ev:,} bt | plateaus={len(res['top50'])}"
                )
            round_logs.append({"round": rnd, "kind": "micro_refine_005", "evals": rnd_evals, "targets_refined": len(ranked_stfs), "hits_kept": len(rnd_hits)})

        if rnd_hits:
            prev_hits = sorted(prev_hits + rnd_hits, key=lambda x: float(x.get("plateau_score", 0.0)), reverse=True)

    all_hits.sort(key=lambda r: float(r.get("plateau_score", 0.0)), reverse=True)
    hits_path = dcache / "phase4_colab_plateau_hits.json"
    hits_path.write_text(json.dumps(all_hits, indent=2), encoding="utf-8")

    # Final: CPU Exact Decimal + Discovery Causal EXP3/Macro/optional Phase 6 Meta-Brain audit
    report_path = dcache / "phase4_colab_exact_parity_report.json"
    parity_report = verify_plateau_hits_exact_decimal_and_causal_exp3(
        hits_path=hits_path,
        repo_dir=root,
        checkpoint_db=ckpt_db if ckpt_db.exists() else None,
        max_hits=int(prof["max_hits_verify"]),
        disc_end_utc=disc_end_utc,
        out_report_path=report_path,
    ) if all_hits else {"status": "NO_PLATEAU_HITS", "n_hits_verified": 0}

    # Emit Self-Learning Journal Markdown to Google Drive
    journal_path = dcache / "colab_self_learning_journal.md"
    j_lines = [
        f"# PROJECT XAU {ver_tag} ({n_fams_label} Families) — Colab Autonomous Self-Training Journal",
        "",
        f"- **GPU Profile**: `{tier}` (`{prof['gpu_name']}`, `{prof['vram_gb']} GB VRAM`)",
        f"- **Profile**: `{sweep_profile}` | **Families**: `{n_fams_label}` | **Min Sharpe Mode**: `{ms_desc}` | **Discovery Cutoff**: `{disc_end_utc} UTC` (2022–2026 UNTOUCHED)",
        f"- **Total GPU Evaluations**: `{total_evals:,}` across `{completed_chunks}` chunks in `{time.perf_counter() - t_start:.1f}s`",
        f"- **Live Summary JSON**: `{live_summary_path.name}`",
        f"- **DSR Lucky-Max Null Sharpe (18y)**: `{expected_lucky_max_sharpe(max(total_evals, 2), 18.0):.3f}`",
        "",
        "## Rounds Summary",
        "",
        "| Round | Type | Backtests | Hits Kept |",
        "| ---: | :--- | ---: | ---: |",
    ]
    for rl in round_logs:
        j_lines.append(f"| {rl['round']} | `{rl['kind']}` | {rl['evals']:,} | {rl['hits_kept']} |")
    j_lines.extend([
        "",
        "## Top Verified Plateau Families (Discovery Only)",
        "",
        f"- Verified sleeves: `{parity_report.get('n_hits_verified', 0)}`",
        f"- Causal Macro-EXP3 v4 Discovery summary: `{json.dumps(parity_report.get('causal_macro_ensemble_discovery_summary', {}))}`",
        f"- Causal Macro-Crisis EXP3 v5 Discovery summary: `{json.dumps(parity_report.get('causal_macro_crisis_exp3_discovery_summary', {}))}`",
        f"- Causal Self-Healing Meta-Brain v6 Discovery summary: `{json.dumps(parity_report.get('causal_self_healing_meta_brain_discovery_summary', {}))}`",
    ])
    journal_path.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

    return {
        "version": "v6",
        "gpu_profile": prof,
        "total_evals": total_evals,
        "completed_chunks": completed_chunks,
        "round_logs": round_logs,
        "hits_path": str(hits_path),
        "live_summary_path": str(live_summary_path),
        "report_path": str(report_path),
        "journal_path": str(journal_path),
        "parity_report": parity_report,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }


def run_cpu_self_test(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Run deterministic CPU unit checks validating TFs, costs, causality, plateaus, and Exact Decimal parity."""
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # 1. Check 25 TFs & 11 assets cost registry parity
    assert len(ALL_25_TIMEFRAMES) == 25, f"Expected 25 TFs, got {len(ALL_25_TIMEFRAMES)}"
    assert set(SCALP_TIMEFRAMES).issubset(ALL_25_TIMEFRAMES.keys())
    assert set(SWING_TIMEFRAMES).issubset(ALL_25_TIMEFRAMES.keys())
    assert len(GPU_ASSET_COSTS) == 11, f"Expected 11 assets, got {len(GPU_ASSET_COSTS)}"

    from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
    from xau_factory.backtest.models import ORDER_MARKET, SimParams
    from xau_factory.data.asset_registry import ASSET_SPECS
    from xau_factory.data.timeframes import ALL_TIMEFRAMES, resample_from_m1

    assert ALL_25_TIMEFRAMES == dict(ALL_TIMEFRAMES), "ALL_25_TIMEFRAMES mismatch vs xau_factory!"
    for sym, spec in ASSET_SPECS.items():
        c = GPU_ASSET_COSTS[sym]
        cm = spec.cost_model
        assert abs(float(c["base_sp"]) - cm.base_spread_usd) < 1e-12
        assert abs(float(c["roll_sp"]) - cm.rollover_spread_usd) < 1e-12
        assert abs(float(c["slip"]) - cm.slippage_per_side_usd) < 1e-12
        assert abs(float(c["comm"]) - cm.commission_rt_usd) < 1e-12
        assert abs(float(c["swap_l"]) - cm.swap_annual_long) < 1e-12
        assert abs(float(c["swap_s"]) - cm.swap_annual_short) < 1e-12
        assert abs(float(c["lev"]) - spec.leverage) < 1e-12
        assert abs(float(c["min_sl"]) - spec.min_sl_dist) < 1e-12
        assert int(c["in_bps"]) == int(cm.cost_in_bps)

    # 2. Check exit grid + DSR helper
    exits = build_gpu_massive_exit_grid(n_tp=32)
    assert len(exits["tp_r"]) == 8192
    assert exits["tp_r"].dtype == np.float32
    s_1m = expected_lucky_max_sharpe(1_000_000, 18.0)
    s_1b = expected_lucky_max_sharpe(1_000_000_000, 18.0)
    s_100b = expected_lucky_max_sharpe(100_000_000_000, 18.0)
    assert 1.0 < s_1m < s_1b < s_100b < 1.8

    # 3. Check 2D plateau filter rejects isolated needle spike and accepts broad 3x3 plateau
    n_sig, n_sl, n_exit = 1, 7, 7
    tot = n_sig * n_sl * n_exit
    r_arr = np.full((n_sig, n_sl, n_exit), -5.0, dtype=np.float32)
    # Isolated needle spike at (1, 1)
    r_arr[0, 1, 1] = 80.0
    # Broad 3x3 plateau centered at (5, 5)
    r_arr[0, 4:7, 4:7] = 45.0
    mdd = np.full(tot, 4.0, dtype=np.float32)
    sh = np.full(tot, 1.5, dtype=np.float32)
    wd = np.full(tot, -2.0, dtype=np.float32)
    ntr = np.full(tot, 100, dtype=np.int32)
    psc, pfr = compute_gpu_plateau_scores(r_arr.ravel(), mdd, sh, wd, ntr, n_sig, n_sl, n_exit, n_yrs=10)
    psc2 = psc.reshape(n_sl, n_exit)
    pfr2 = pfr.reshape(n_sl, n_exit)
    assert float(psc2[1, 1]) == 0.0, f"Isolated needle spike was NOT rejected: {psc2[1, 1]}"
    assert float(pfr2[1, 1]) < 0.2
    assert float(psc2[5, 5]) > 0.0, "Broad 3x3 plateau should pass!"
    assert float(pfr2[5, 5]) == 1.0

    # 4. Check strict prefix-invariance causality of build_colab_signal_bank
    rng = np.random.default_rng(42)
    n_m1 = 15_000
    t0 = int(pd.Timestamp("2020-01-01 00:00:00", tz="UTC").value)
    ts = t0 + np.arange(n_m1, dtype=np.int64) * 60_000_000_000
    px = 1800.0 + np.cumsum(rng.normal(0.0, 0.8, size=n_m1))
    o_m1 = np.r_[1800.0, px[:-1]]
    c_m1 = px
    h_m1 = np.maximum(o_m1, c_m1) + np.abs(rng.normal(0.4, 0.25, size=n_m1))
    l_m1 = np.minimum(o_m1, c_m1) - np.abs(rng.normal(0.4, 0.25, size=n_m1))
    v_m1 = np.ones(n_m1, dtype=np.float64)
    bars = resample_from_m1(ts, o_m1, h_m1, l_m1, c_m1, v_m1, "15m")
    sig_full, specs = build_colab_signal_bank(bars.high, bars.low, bars.close, lookbacks=(10, 20, 40))
    for cut in (120, 350, 700):
        sig_pre, _ = build_colab_signal_bank(bars.high[:cut], bars.low[:cut], bars.close[:cut], lookbacks=(10, 20, 40))
        assert np.array_equal(sig_pre, sig_full[:, :cut]), f"Causality leak at prefix cut={cut}!"

    # 5. Check CPU FP32 jump-table invariance AND parity vs Exact Decimal oracle
    atr32 = compute_causal_atr14(bars.high, bars.low, bars.close)
    bdict = {
        "open": bars.open.astype(np.float32),
        "high": bars.high.astype(np.float32),
        "low": bars.low.astype(np.float32),
        "close": bars.close.astype(np.float32),
        "atr": atr32,
        "year": bars.year.astype(np.int16),
        "hour_utc": bars.hour_utc.astype(np.int8),
        "dow": bars.dow.astype(np.int8),
        "day_id": bars.day_id.astype(np.int32),
    }
    sl_mat, _ = build_colab_sl_matrix(bars.close, atr32, min_sl=0.10, n_atr=4, n_pct=2)
    ep = {"tp_r": 2.5, "be_tr": 1.0, "ptp_r": 0.0, "ptp_frac": 0.0, "trail": 2.0, "hold": 24, "allow_dir": 0, "cooldown": 2}
    r_jump = run_cpu_fp32_reference_single("XAUUSD", bdict, sig_full[0], sl_mat[1], ep, use_jump_table=True)
    r_walk = run_cpu_fp32_reference_single("XAUUSD", bdict, sig_full[0], sl_mat[1], ep, use_jump_table=False)
    assert r_jump["n_trades"] == r_walk["n_trades"]
    assert abs(float(r_jump["net_r"]) - float(r_walk["net_r"])) < 1e-6
    assert abs(float(r_jump["sharpe_est"]) - float(r_walk["sharpe_est"])) < 1e-5
    assert r_jump["n_days"] == r_walk["n_days"]

    # Exact Decimal parity on FP32-quantized bars (isolates algorithmic parity from FP32 rounding)
    bars_fp32_as_f64 = resample_from_m1(ts, o_m1, h_m1, l_m1, c_m1, v_m1, "15m")
    bars_fp32_as_f64.open = bdict["open"].astype(np.float64)
    bars_fp32_as_f64.high = bdict["high"].astype(np.float64)
    bars_fp32_as_f64.low = bdict["low"].astype(np.float64)
    bars_fp32_as_f64.close = bdict["close"].astype(np.float64)
    params = SimParams(
        initial_capital=100_000.0,
        risk_pct=0.01,
        leverage=30.0,
        order_type=ORDER_MARKET,
        tp_r=2.5,
        be_trigger_r=1.0,
        be_offset_r=0.05,
        be_on_partial=1,
        trail_mult=2.0,
        max_hold_bars=24,
        cooldown_bars=2,
        min_sl_dist=0.10,
    )
    res_dec = run_exact_decimal_backtest(
        bars=bars_fp32_as_f64,
        sig_dir=sig_full[0],
        sig_sl_dist=sl_mat[1].astype(np.float64),
        atr=atr32.astype(np.float64),
        cost_model=ASSET_SPECS["XAUUSD"].cost_model,
        params=params,
        m1_high=None,
        m1_low=None,
    )
    assert res_dec.n_trades == r_jump["n_trades"], f"Trade mismatch: {res_dec.n_trades} vs {r_jump['n_trades']}"
    dec_diff = abs(res_dec.total_net_r - float(r_jump["net_r"]))
    assert dec_diff < 1e-3, f"FP32 vs Exact Decimal drift too large: {dec_diff}"

    # 6. Check sweep target generator respects base TF (crypto skipped on <15m scalp)
    scalp_t = build_sweep_targets(root, profile="scalp_2m_12m")
    assert len(scalp_t) == 9 * 11, f"Expected 99 scalp targets (9 M1 assets x 11 TFs), got {len(scalp_t)}"
    assert all(sym not in ("BTCUSDT", "ETHUSDT") for sym, _, _ in scalp_t)
    swing_t = build_sweep_targets(root, profile="swing_30m_1d")
    assert len(swing_t) == 11 * 10, f"Expected 110 swing targets (11 assets x 10 TFs), got {len(swing_t)}"
    full_t = build_sweep_targets(root, profile="all_11_25tf_1b_100b")
    assert len(full_t) == 9 * 25 + 2 * 13, f"Expected 251 full targets, got {len(full_t)}"

    # 7. Check Phase 4/5 v5 GPU profile auto-detection & 37-family causal signal bank + reconstruction
    gpu_prof = detect_colab_gpu_profile()
    assert gpu_prof["tier"] in ("H100", "A100", "L4", "T4", "CPU")
    sig37, specs37 = build_colab_37_family_signals(
        bars, lookbacks=(20,), thresholds=(1.0,), include_zscore_mr=True,
        repo_dir=root, min_sl_dist=0.10,
    )
    fams37 = {sp["family"] for sp in specs37}
    assert len(fams37) >= 37, f"Expected >= 37 distinct families, got {len(fams37)}: {sorted(fams37)}"
    # Verify exact reconstruction parity for both phase3_alpha and phase5_alpha specs
    for src_chk in ("phase3_alpha", "phase5_alpha"):
        p_idx = next(i for i, sp in enumerate(specs37) if sp.get("source") == src_chk)
        rec_sig, _ = reconstruct_signal_and_sl(
            bars.high, bars.low, bars.close, atr32, specs37[p_idx],
            {"type": "atr_mult", "value": 1.5}, min_sl=0.10, bars_data=bars, repo_dir=root,
        )
        assert np.array_equal(rec_sig, sig37[p_idx]), f"{src_chk} reconstruction mismatch!"

    # 8. Check Colab v6 asset-class-aware thresholds, class-balanced target selection,
    #    0.05-step micro SL/exit refinement, and colab_live_summary.json writer
    import tempfile

    for sym, spec in ASSET_SPECS.items():
        assert SYMBOL_ASSET_CLASS[sym] == spec.asset_class, f"Class mismatch for {sym}: {SYMBOL_ASSET_CLASS.get(sym)} vs {spec.asset_class}"
    assert default_min_sharpe_for_symbol("EURUSD") == 0.45
    assert default_min_sharpe_for_symbol("USDJPY") == 0.45
    assert default_min_sharpe_for_symbol("USDCAD") == 0.45
    assert default_min_sharpe_for_symbol("GBPJPY") == 0.45
    assert default_min_sharpe_for_symbol("AUDJPY") == 0.45
    assert default_min_sharpe_for_symbol("XAUUSD") == 0.45
    assert default_min_sharpe_for_symbol("SPXUSD") == 0.60
    assert default_min_sharpe_for_symbol("NSXUSD") == 0.60
    assert default_min_sharpe_for_symbol("BCOUSD") == 0.60
    assert default_min_sharpe_for_symbol("BTCUSDT") == 0.85
    assert default_min_sharpe_for_symbol("ETHUSDT") == 0.85
    assert default_min_sharpe_for_symbol("UNKNOWN_SYM") == 0.55

    synth_hits = [
        {"symbol": "BTCUSDT", "timeframe": tf, "plateau_score": 50.0 - i, "sharpe_est": 2.0, "net_r": 40.0, "mean_r_yr": 8.0, "max_dd_r": 3.0, "n_trades": 60, "plateau_pos_frac": 1.0, "sig_spec": {"family": "donchian_breakout", "lookback": 20}, "sl_spec": {"type": "atr_mult", "value": 1.5}, "exit_params": {"tp_r": 3.0}}
        for i, tf in enumerate(("1H", "2H", "4H", "8H", "12H", "1D"))
    ] + [
        {"symbol": s, "timeframe": "4H", "plateau_score": 5.0 - i * 0.1, "sharpe_est": 0.9, "net_r": 25.0, "mean_r_yr": 2.0, "max_dd_r": 4.0, "n_trades": 80, "plateau_pos_frac": 0.9, "sig_spec": {"family": "ema_cross", "lookback": 40}, "sl_spec": {"type": "atr_mult", "value": 1.8}, "exit_params": {"tp_r": 2.5}}
        for i, s in enumerate(("EURUSD", "USDJPY", "XAUUSD", "SPXUSD", "BCOUSD"))
    ]
    bal_stfs, _ = _select_class_balanced_targets(synth_hits, top_refine_targets=6, min_per_class=1)
    bal_classes = {SYMBOL_ASSET_CLASS[s] for s, _ in bal_stfs}
    assert bal_classes == {"Crypto", "FX_Major", "FX_Carry", "Metals", "US_Index", "Energy"}, f"Imbalanced targets: {bal_stfs}"

    micro_sl, micro_sl_specs = _build_micro_refinement_sl_matrix(
        bars.close, atr32, min_sl=0.10, anchor_hits=[{"plateau_score": 10.0, "sl_spec": {"type": "atr_mult", "value": 1.5}}, {"plateau_score": 8.0, "sl_spec": {"type": "pct_close", "value": 1.0}}], step=0.05,
    )
    atr_step_vals = [sp["value"] for sp in micro_sl_specs if sp["type"] == "atr_mult"]
    assert len(atr_step_vals) >= 11 and all(abs((atr_step_vals[i + 1] - atr_step_vals[i]) - 0.05) < 1e-4 for i in range(len(atr_step_vals) - 1))
    assert micro_sl.dtype == np.float32
    micro_exits = build_gpu_micro_exit_grid(anchor_tp_min=2.0, anchor_tp_max=3.5, n_tp=12)
    assert micro_exits["tp_r"].dtype == np.float32 and len(micro_exits["tp_r"]) == 12 * 6 * 7 * 4 * 4

    with tempfile.TemporaryDirectory() as tmpd:
        ls_path = _write_colab_live_summary(
            drive_cache=Path(tmpd), gpu_tier=gpu_prof["tier"], current_round=1, rounds_total=3,
            completed_chunks=2, total_evals=123_456, all_hits=synth_hits,
            sweep_profile="quick_demo", min_sharpe_arg=None, elapsed_sec=1.25,
        )
        ls_data = json.loads(ls_path.read_text(encoding="utf-8"))
        assert ls_data["version"] == "v6" and ls_data["completed_chunks"] == 2 and ls_data["total_evals"] == 123_456
        assert len(ls_data["top10_summary"]) == 10 and "updated_utc" in ls_data

    # 9. Check Phase 11 43-family signal bank & participant alpha reconstruction parity
    sig43, specs43 = build_colab_43_family_signals(
        bars, lookbacks=(20,), thresholds=(1.0,), include_zscore_mr=True,
        repo_dir=root, min_sl_dist=0.10,
    )
    fams43 = {sp["family"] for sp in specs43}
    assert len(fams43) >= 43, f"Expected >= 43 distinct families, got {len(fams43)}: {sorted(fams43)}"
    p11_idx = next(i for i, sp in enumerate(specs43) if sp.get("source") == "phase11_alpha")
    rec_sig11, _ = reconstruct_signal_and_sl(
        bars.high, bars.low, bars.close, atr32, specs43[p11_idx],
        {"type": "atr_mult", "value": 1.5}, min_sl=0.10, bars_data=bars, repo_dir=root,
    )
    assert np.array_equal(rec_sig11, sig43[p11_idx]), "phase11_alpha reconstruction mismatch!"

    summary = {
        "status": "PASS",
        "version": "v6",
        "gpu_tier_detected": gpu_prof["tier"],
        "n_timeframes": len(ALL_25_TIMEFRAMES),
        "n_assets": len(GPU_ASSET_COSTS),
        "n_signal_families_37": len(fams37),
        "n_signal_families_43": len(fams43),
        "exit_grid_size": len(exits["tp_r"]),
        "micro_exit_grid_size": len(micro_exits["tp_r"]),
        "min_sharpe_defaults": {
            "EURUSD": default_min_sharpe_for_symbol("EURUSD"),
            "SPXUSD": default_min_sharpe_for_symbol("SPXUSD"),
            "BTCUSDT": default_min_sharpe_for_symbol("BTCUSDT"),
            "fallback": default_min_sharpe_for_symbol("UNKNOWN_SYM"),
        },
        "class_balanced_classes_kept": len(bal_classes),
        "plateau_needle_score": float(psc2[1, 1]),
        "plateau_broad_score": round(float(psc2[5, 5]), 4),
        "jump_vs_walk_sharpe_diff": round(abs(float(r_jump["sharpe_est"]) - float(r_walk["sharpe_est"])), 8),
        "fp32_vs_exact_decimal_abs_diff_r": round(dec_diff, 7),
        "parity_trades": int(res_dec.n_trades),
        "scalp_targets": len(scalp_t),
        "swing_targets": len(swing_t),
        "full_targets": len(full_t),
        "dsr_lucky_sharpe_1m_1b_100b": [s_1m, s_1b, s_100b],
    }
    return summary


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        res = run_cpu_self_test()
        print(json.dumps(res, indent=2))
    else:
        print("Usage: python colab/project_xau_gpu_factory.py --self-test")
