"""ctypes bindings for the zero-dependency Rust multi-threaded backtesting engine."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

from xau_factory.backtest.models import CostModel, SimParams
from xau_factory.backtest.native_engine import (
    CCostModel,
    CSimParams,
    SUMMARY_DTYPE,
    to_c_cost,
    to_c_params,
)
from xau_factory.data.timeframes import BarData

ROOT = Path(__file__).resolve().parents[2]
RUST_DIR = ROOT / "native" / "rust_engine"
RUST_LIB = RUST_DIR / "target" / "release" / "libxau_rust.so"

_LIB: ctypes.CDLL | None = None


def compile_rust_engine(force: bool = False) -> Path:
    src = RUST_DIR / "src" / "lib.rs"
    if RUST_LIB.exists() and not force and RUST_LIB.stat().st_mtime >= src.stat().st_mtime:
        return RUST_LIB
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C target-cpu=native"
    res = subprocess.run(
        ["cargo", "build", "--release"],
        cwd=str(RUST_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Rust engine compile failed:\n{res.stderr}")
    return RUST_LIB


def get_rust_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(compile_rust_engine(False)))
        lib.rust_batch_multi_sl_sweep.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(CCostModel),
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        lib.rust_batch_multi_sl_sweep.restype = None
        _LIB = lib
    return _LIB


def run_rust_batch_multi_sl(
    bars: BarData,
    sig_dir: np.ndarray,
    sl_mat: np.ndarray,
    params_list: list[SimParams],
    sig_exit_long: np.ndarray | None = None,
    sig_exit_short: np.ndarray | None = None,
    atr: np.ndarray | None = None,
    regime_id: np.ndarray | None = None,
    next_sig_idx: np.ndarray | None = None,
    cost_model: CostModel = CostModel(),
    m1_high: np.ndarray | None = None,
    m1_low: np.ndarray | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    n_threads: int = 4,
) -> np.ndarray:
    lib = get_rust_lib()
    n = len(bars)
    if end_idx is None or end_idx > n:
        end_idx = n
    sd = np.ascontiguousarray(sig_dir, dtype=np.int8)
    slm = np.ascontiguousarray(sl_mat, dtype=np.float64)
    n_sl = int(slm.shape[0])
    n_exit = len(params_list)
    el = np.ascontiguousarray(sig_exit_long, dtype=np.int8) if sig_exit_long is not None else np.zeros(n, dtype=np.int8)
    es = np.ascontiguousarray(sig_exit_short, dtype=np.int8) if sig_exit_short is not None else np.zeros(n, dtype=np.int8)
    at = np.ascontiguousarray(atr, dtype=np.float64) if atr is not None else np.ascontiguousarray(np.maximum(bars.high - bars.low, 0.1), dtype=np.float64)
    rg = np.ascontiguousarray(regime_id, dtype=np.int8) if regime_id is not None else np.zeros(n, dtype=np.int8)
    ns_ptr = np.ascontiguousarray(next_sig_idx, dtype=np.int32).ctypes.data if next_sig_idx is not None else 0

    use_m1 = int(bars.tf_minutes > 1 and m1_high is not None and m1_low is not None)
    m1_len = int(len(m1_high)) if use_m1 else 0
    mh_ptr = np.ascontiguousarray(m1_high, dtype=np.float64).ctypes.data if use_m1 else 0
    ml_ptr = np.ascontiguousarray(m1_low, dtype=np.float64).ctypes.data if use_m1 else 0

    min_yr = int(bars.year[start_idx]) if end_idx > start_idx else 2004
    max_yr = int(bars.year[end_idx - 1]) if end_idx > start_idx else 2026
    n_yrs = max(1, max_yr - min_yr + 1)

    p_arr = (CSimParams * n_exit)()
    for i, p in enumerate(params_list):
        p_arr[i] = to_c_params(p)
    ccm = to_c_cost(cost_model)
    out_sum = np.empty(n_sl * n_exit, dtype=SUMMARY_DTYPE)

    lib.rust_batch_multi_sl_sweep(
        n,
        bars.open.ctypes.data, bars.high.ctypes.data, bars.low.ctypes.data, bars.close.ctypes.data,
        bars.year.ctypes.data, bars.dow.ctypes.data, bars.hour_utc.ctypes.data, bars.day_id.ctypes.data,
        bars.m1_start_idx.ctypes.data, bars.m1_end_idx.ctypes.data, int(bars.tf_minutes),
        mh_ptr, ml_ptr, m1_len, use_m1,
        sd.ctypes.data,
        slm.ctypes.data, n_sl,
        el.ctypes.data, es.ctypes.data, at.ctypes.data, rg.ctypes.data,
        ns_ptr,
        ctypes.byref(ccm),
        ctypes.byref(p_arr), int(n_exit),
        int(start_idx), int(end_idx), min_yr, n_yrs,
        out_sum.ctypes.data, int(n_threads),
    )
    return out_sum
