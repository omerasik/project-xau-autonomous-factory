"""Head-to-head real hardware benchmark: Pure Python Decimal vs Numba @njit vs C AVX-512+OMP vs Rust."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import CostModel, SimParams
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_params_array,
    run_c_batch_multi_sl,
)
from xau_factory.backtest.numba_engine import run_numba_batch_multi_sl
from xau_factory.backtest.rust_engine import run_rust_batch_multi_sl
from xau_factory.data.timeframes import resample_from_m1


def run_benchmark() -> dict:
    sealed_path = ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet"
    if sealed_path.exists():
        m1 = pd.read_parquet(sealed_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        ts = m1["ts_ns"].to_numpy(np.int64)
        o = m1["open"].to_numpy(np.float64)
        h = m1["high"].to_numpy(np.float64)
        l = m1["low"].to_numpy(np.float64)
        c = m1["close"].to_numpy(np.float64)
        v = m1["volume"].to_numpy(np.float64)
        data_source = "sealed_real_xauusd"
    else:
        n_m1 = 4_000_000
        rng = np.random.default_rng(0)
        ts = 1_230_768_000_000_000_000 + np.arange(n_m1, dtype=np.int64) * 60_000_000_000
        c = 1200.0 + np.cumsum(rng.normal(0.0, 0.25, n_m1))
        o = np.roll(c, 1); o[0] = 1200.0
        h = np.maximum(o, c) + 0.2
        l = np.minimum(o, c) - 0.2
        v = np.ones(n_m1)
        data_source = "synthetic_fallback"

    results: dict = {"data_source": data_source, "timeframes": {}}
    cm = CostModel()
    # Grid of 32 SL distances x 64 exit configs = 2,048 exact backtests per call
    n_sl = 32
    tp_grid = np.linspace(0.5, 6.8, 32)
    params_list = [SimParams(tp_r=float(t)) for t in tp_grid] + [
        SimParams(tp_r=float(t), be_trigger_r=1.0, trail_mult=2.0) for t in tp_grid
    ]
    n_exit = len(params_list)
    total_cfgs = n_sl * n_exit
    p_arr = pack_params_array(params_list)

    for tf in ("1H", "15m"):
        bars = resample_from_m1(ts, o, h, l, c, v, tf)
        n = len(bars)
        # Realistic trend signal (~4% of bars signal)
        sma_f = pd.Series(bars.close).rolling(20).mean().to_numpy()
        sma_s = pd.Series(bars.close).rolling(80).mean().to_numpy()
        sig_dir = np.where((sma_f > sma_s) & (np.roll(sma_f, 1) <= np.roll(sma_s, 1)), 1,
                           np.where((sma_f < sma_s) & (np.roll(sma_f, 1) >= np.roll(sma_s, 1)), -1, 0)).astype(np.int8)
        sig_dir[:100] = 0
        atr = pd.Series(np.maximum(bars.high - bars.low, 0.2)).rolling(14).mean().bfill().to_numpy()
        sl_mults = np.linspace(0.5, 5.0, n_sl)
        sl_mat = np.ascontiguousarray(sl_mults[:, None] * atr[None, :], dtype=np.float64)
        ns = build_next_sig_idx(sig_dir)

        tf_res: dict = {"bars": n, "configs": total_cfgs}

        # 1. Pure Python Exact Decimal (time 3 runs and extrapolate)
        t0 = time.perf_counter()
        for ei in range(3):
            run_exact_decimal_backtest(bars, sig_dir, sl_mat[0], None, None, atr, None, cm, params_list[ei], h, l, record_trades=False)
        dt_dec = (time.perf_counter() - t0) / 3.0
        tf_res["python_decimal"] = {
            "sec_per_bt": round(dt_dec, 4),
            "bt_per_sec": round(1.0 / max(dt_dec, 1e-9), 2),
            "bar_evals_per_sec": round(n / max(dt_dec, 1e-9), 0),
        }

        # 2. Numba @njit(parallel=True) (warmup then timed)
        run_numba_batch_multi_sl(bars, sig_dir, sl_mat[:2], params_list[:4], atr, ns, cm, h, l)
        t0 = time.perf_counter()
        run_numba_batch_multi_sl(bars, sig_dir, sl_mat, params_list, atr, ns, cm, h, l)
        dt_nb = time.perf_counter() - t0
        tf_res["numba_parallel"] = {
            "elapsed_sec": round(dt_nb, 4),
            "bt_per_sec": round(total_cfgs / max(dt_nb, 1e-9), 1),
            "bar_evals_per_sec": round(total_cfgs * n / max(dt_nb, 1e-9), 0),
        }

        # 3. C AVX-512 + OpenMP
        run_c_batch_multi_sl(bars, sig_dir, sl_mat[:2], p_arr, 4, None, None, atr, None, ns, cm, h, l)
        t0 = time.perf_counter()
        run_c_batch_multi_sl(bars, sig_dir, sl_mat, p_arr, n_exit, None, None, atr, None, ns, cm, h, l)
        dt_c = time.perf_counter() - t0
        tf_res["c_avx512_omp"] = {
            "elapsed_sec": round(dt_c, 4),
            "bt_per_sec": round(total_cfgs / max(dt_c, 1e-9), 1),
            "bar_evals_per_sec": round(total_cfgs * n / max(dt_c, 1e-9), 0),
        }

        # 3b. C AVX-512 + OpenMP (64-byte CompactBar cache-hot AoS)
        from xau_factory.backtest.native_engine import pack_compact_bars, run_c_fine_micro_sweep
        cb = pack_compact_bars(bars, atr=atr)
        run_c_fine_micro_sweep(cb, bars.tf_minutes, sig_dir, sl_mat[:2], p_arr, 4, ns, cm, h, l, 0, n, int(bars.year[0]), int(bars.year[-1]), True)
        t0 = time.perf_counter()
        run_c_fine_micro_sweep(cb, bars.tf_minutes, sig_dir, sl_mat, p_arr, n_exit, ns, cm, h, l, 0, n, int(bars.year[0]), int(bars.year[-1]), True)
        dt_cb = time.perf_counter() - t0
        tf_res["c_compact_bar_omp"] = {
            "elapsed_sec": round(dt_cb, 4),
            "bt_per_sec": round(total_cfgs / max(dt_cb, 1e-9), 1),
            "bar_evals_per_sec": round(total_cfgs * n / max(dt_cb, 1e-9), 0),
        }

        # 4. Rust multi-threaded
        run_rust_batch_multi_sl(bars, sig_dir, sl_mat[:2], params_list[:4], None, None, atr, None, ns, cm, h, l, n_threads=4)
        t0 = time.perf_counter()
        run_rust_batch_multi_sl(bars, sig_dir, sl_mat, params_list, None, None, atr, None, ns, cm, h, l, n_threads=4)
        dt_r = time.perf_counter() - t0
        tf_res["rust_std_threads"] = {
            "elapsed_sec": round(dt_r, 4),
            "bt_per_sec": round(total_cfgs / max(dt_r, 1e-9), 1),
            "bar_evals_per_sec": round(total_cfgs * n / max(dt_r, 1e-9), 0),
        }

        # Pick fastest
        speeds = {
            k: tf_res[k]["bt_per_sec"]
            for k in ("numba_parallel", "c_avx512_omp", "c_compact_bar_omp", "rust_std_threads")
        }
        tf_res["fastest_backend"] = max(speeds, key=speeds.get)  # type: ignore[arg-type]
        results["timeframes"][tf] = tf_res
        print(f"[Benchmark {tf}, {n:,} bars] {json.dumps(tf_res, indent=2)}")

    out_path = ROOT / "artifacts" / "engine_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_benchmark()
