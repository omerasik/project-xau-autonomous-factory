"""ctypes bindings to the compiled C AVX-512 + OpenMP exact backtesting engine."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

from xau_factory.backtest.models import (
    EXIT_NAMES,
    BacktestResult,
    CostModel,
    SimParams,
    TradeRecord,
)
from xau_factory.data.timeframes import BarData

ROOT = Path(__file__).resolve().parents[2]
C_SRC = ROOT / "native" / "c_engine" / "xau_sim.c"
C_LIB = ROOT / "native" / "c_engine" / "libxau_sim.so"


class CSimParams(ctypes.Structure):
    _fields_ = [
        ("initial_capital", ctypes.c_double),
        ("risk_pct", ctypes.c_double),
        ("leverage", ctypes.c_double),
        ("order_type", ctypes.c_int32),
        ("order_offset_atr", ctypes.c_double),
        ("tp_r", ctypes.c_double),
        ("partial_tp_r", ctypes.c_double),
        ("partial_tp_frac", ctypes.c_double),
        ("be_trigger_r", ctypes.c_double),
        ("be_offset_r", ctypes.c_double),
        ("be_on_partial", ctypes.c_int32),
        ("trail_mult", ctypes.c_double),
        ("trail_start_r", ctypes.c_double),
        ("max_hold_bars", ctypes.c_int32),
        ("use_signal_exit", ctypes.c_int32),
        ("use_regime_exit", ctypes.c_int32),
        ("cooldown_bars", ctypes.c_int32),
        ("allow_long", ctypes.c_int32),
        ("allow_short", ctypes.c_int32),
        ("latency_bars", ctypes.c_int32),
        ("min_sl_dist", ctypes.c_double),
    ]


class CCostModel(ctypes.Structure):
    _fields_ = [
        ("base_spread_usd", ctypes.c_double),
        ("rollover_spread_usd", ctypes.c_double),
        ("slippage_per_side_usd", ctypes.c_double),
        ("commission_rt_usd", ctypes.c_double),
        ("swap_annual_long", ctypes.c_double),
        ("swap_annual_short", ctypes.c_double),
        ("cost_multiplier", ctypes.c_double),
        ("cost_in_bps", ctypes.c_int32),
    ]


class CTrade(ctypes.Structure):
    _fields_ = [
        ("direction", ctypes.c_int32),
        ("entry_bar", ctypes.c_int32),
        ("exit_bar", ctypes.c_int32),
        ("exit_reason", ctypes.c_int32),
        ("entry_price", ctypes.c_double),
        ("exit_price", ctypes.c_double),
        ("initial_sl", ctypes.c_double),
        ("realized_r", ctypes.c_double),
        ("net_pnl_fixed", ctypes.c_double),
        ("cost_fixed", ctypes.c_double),
        ("swap_fixed", ctypes.c_double),
        ("partial_taken", ctypes.c_int32),
        ("ambig", ctypes.c_int32),
        ("entry_regime", ctypes.c_int32),
    ]


class CSummary(ctypes.Structure):
    _fields_ = [
        ("n_trades", ctypes.c_int32),
        ("n_wins", ctypes.c_int32),
        ("n_losses", ctypes.c_int32),
        ("ambiguous_bars", ctypes.c_int32),
        ("total_net_r", ctypes.c_double),
        ("gross_win_r", ctypes.c_double),
        ("gross_loss_r", ctypes.c_double),
        ("max_dd_r", ctypes.c_double),
        ("max_dd_fixed_pct", ctypes.c_double),
        ("max_dd_comp_pct", ctypes.c_double),
        ("final_eq_fixed", ctypes.c_double),
        ("final_eq_comp", ctypes.c_double),
        ("sum_r_sq", ctypes.c_double),
        ("years_ge_30r", ctypes.c_int32),
        ("daily_sharpe", ctypes.c_double),
        ("worst_year_r", ctypes.c_double),
        ("min_year_r_gt0", ctypes.c_double),
    ]


# Structured numpy dtype matching CSummary byte-for-byte
SUMMARY_DTYPE = np.dtype(
    [
        ("n_trades", np.int32),
        ("n_wins", np.int32),
        ("n_losses", np.int32),
        ("ambiguous_bars", np.int32),
        ("total_net_r", np.float64),
        ("gross_win_r", np.float64),
        ("gross_loss_r", np.float64),
        ("max_dd_r", np.float64),
        ("max_dd_fixed_pct", np.float64),
        ("max_dd_comp_pct", np.float64),
        ("final_eq_fixed", np.float64),
        ("final_eq_comp", np.float64),
        ("sum_r_sq", np.float64),
        ("years_ge_30r", np.int32),
        ("daily_sharpe", np.float64),
        ("worst_year_r", np.float64),
        ("min_year_r_gt0", np.float64),
    ],
    align=True,
)


def to_c_cost(cm: CostModel) -> CCostModel:
    return CCostModel(
        cm.base_spread_usd,
        cm.rollover_spread_usd,
        cm.slippage_per_side_usd,
        cm.commission_rt_usd,
        cm.swap_annual_long,
        cm.swap_annual_short,
        cm.cost_multiplier,
        int(cm.cost_in_bps),
    )


def to_c_params(p: SimParams) -> CSimParams:
    return CSimParams(
        p.initial_capital,
        p.risk_pct,
        p.leverage,
        p.order_type,
        p.order_offset_atr,
        p.tp_r,
        p.partial_tp_r,
        p.partial_tp_frac,
        p.be_trigger_r,
        p.be_offset_r,
        p.be_on_partial,
        p.trail_mult,
        p.trail_start_r,
        p.max_hold_bars,
        p.use_signal_exit,
        p.use_regime_exit,
        p.cooldown_bars,
        p.allow_long,
        p.allow_short,
        p.latency_bars,
        p.min_sl_dist,
    )


def compile_c_engine(force: bool = False) -> Path:
    if C_LIB.exists() and not force and C_LIB.stat().st_mtime >= C_SRC.stat().st_mtime:
        return C_LIB
    cmd = [
        "gcc",
        "-O3",
        "-march=native",
        "-mavx512f",
        "-funroll-loops",
        "-fopenmp",
        "-shared",
        "-fPIC",
        "-o",
        str(C_LIB),
        str(C_SRC),
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"C engine compile failed:\n{res.stderr}")
    return C_LIB


_LIB: ctypes.CDLL | None = None


def get_c_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib_path = compile_c_engine(False)
        lib = ctypes.CDLL(str(lib_path))
        lib.build_next_sig_idx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.build_next_sig_idx.restype = None
        lib.simulate_single_exact.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(CCostModel),
            ctypes.POINTER(CSimParams),
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(CSummary),
        ]
        lib.simulate_single_exact.restype = None
        lib.simulate_batch_sweep.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(CCostModel),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        lib.simulate_batch_sweep.restype = None
        lib.simulate_batch_multi_sl_sweep.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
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
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        lib.simulate_batch_multi_sl_sweep.restype = None
        lib.pack_compact_bars.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.pack_compact_bars.restype = None
        lib.simulate_fine_micro_sweep.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(CCostModel),
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.simulate_fine_micro_sweep.restype = None
        _LIB = lib
    return _LIB


def build_next_sig_idx(sig_dir: np.ndarray, start_idx: int = 0, end_idx: int | None = None) -> np.ndarray:
    lib = get_c_lib()
    n = len(sig_dir)
    if end_idx is None:
        end_idx = n
    s_arr = np.ascontiguousarray(sig_dir, dtype=np.int8)
    out = np.full(n, -1, dtype=np.int32)
    lib.build_next_sig_idx(s_arr.ctypes.data, n, start_idx, end_idx, out.ctypes.data)
    return out


def run_c_single(
    bars: BarData,
    sig_dir: np.ndarray,
    sig_sl_dist: np.ndarray,
    sig_exit_long: np.ndarray | None = None,
    sig_exit_short: np.ndarray | None = None,
    atr: np.ndarray | None = None,
    regime_id: np.ndarray | None = None,
    cost_model: CostModel = CostModel(),
    params: SimParams = SimParams(),
    m1_high: np.ndarray | None = None,
    m1_low: np.ndarray | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    record_trades: bool = True,
    max_trades: int = 200_000,
) -> BacktestResult:
    lib = get_c_lib()
    n = len(bars)
    if end_idx is None or end_idx > n:
        end_idx = n
    sd = np.ascontiguousarray(sig_dir, dtype=np.int8)
    sl = np.ascontiguousarray(sig_sl_dist, dtype=np.float64)
    el = np.ascontiguousarray(sig_exit_long, dtype=np.int8) if sig_exit_long is not None else np.zeros(n, dtype=np.int8)
    es = np.ascontiguousarray(sig_exit_short, dtype=np.int8) if sig_exit_short is not None else np.zeros(n, dtype=np.int8)
    at = np.ascontiguousarray(atr, dtype=np.float64) if atr is not None else np.ascontiguousarray(np.maximum(bars.high - bars.low, 0.1), dtype=np.float64)
    rg = np.ascontiguousarray(regime_id, dtype=np.int8) if regime_id is not None else np.zeros(n, dtype=np.int8)

    use_m1 = int(bars.tf_minutes > 1 and m1_high is not None and m1_low is not None)
    mh_ptr = np.ascontiguousarray(m1_high, dtype=np.float64).ctypes.data if use_m1 else 0
    ml_ptr = np.ascontiguousarray(m1_low, dtype=np.float64).ctypes.data if use_m1 else 0

    min_yr = int(bars.year[start_idx]) if end_idx > start_idx else 2004
    max_yr = int(bars.year[end_idx - 1]) if end_idx > start_idx else 2026
    n_yrs = max(1, max_yr - min_yr + 1)

    ann_r = np.zeros(n_yrs, dtype=np.float64)
    ann_tr = np.zeros(n_yrs, dtype=np.int32)
    max_days = max(16, int(end_idx - start_idx) + 4)
    max_days = min(max_days, 20_000)
    d_ret_f = np.zeros(max_days, dtype=np.float64)
    d_ret_c = np.zeros(max_days, dtype=np.float64)
    d_ids = np.zeros(max_days, dtype=np.int64)
    n_days_c = ctypes.c_int32(0)

    tr_buf = (CTrade * max_trades)() if record_trades else None
    summ = CSummary()
    ccm = to_c_cost(cost_model)
    ccp = to_c_params(params)

    lib.simulate_single_exact(
        n,
        bars.open.ctypes.data, bars.high.ctypes.data, bars.low.ctypes.data, bars.close.ctypes.data,
        bars.year.ctypes.data, bars.dow.ctypes.data, bars.hour_utc.ctypes.data, bars.day_id.ctypes.data,
        bars.m1_start_idx.ctypes.data, bars.m1_end_idx.ctypes.data, int(bars.tf_minutes),
        mh_ptr, ml_ptr, use_m1,
        sd.ctypes.data, sl.ctypes.data, el.ctypes.data, es.ctypes.data, at.ctypes.data, rg.ctypes.data,
        ctypes.byref(ccm), ctypes.byref(ccp),
        int(start_idx), int(end_idx), min_yr, n_yrs,
        ann_r.ctypes.data, ann_tr.ctypes.data,
        d_ret_f.ctypes.data, d_ret_c.ctypes.data, d_ids.ctypes.data, ctypes.byref(n_days_c),
        ctypes.byref(tr_buf) if tr_buf is not None else 0, max_trades if record_trades else 0,
        ctypes.byref(summ),
    )

    nd = int(n_days_c.value)
    trades: list[TradeRecord] = []
    if record_trades and tr_buf is not None:
        nt = min(int(summ.n_trades), max_trades)
        for i in range(nt):
            t = tr_buf[i]
            eb, xb = int(t.entry_bar), int(t.exit_bar)
            trades.append(
                TradeRecord(
                    trade_id=i + 1,
                    direction=int(t.direction),
                    entry_bar=eb,
                    exit_bar=xb,
                    entry_ts_ns=int(bars.open_ts_ns[eb]),
                    exit_ts_ns=int(bars.close_ts_ns[xb]),
                    entry_year=int(bars.year[eb]),
                    exit_year=int(bars.year[xb]),
                    entry_price=float(t.entry_price),
                    exit_price=float(t.exit_price),
                    initial_sl=float(t.initial_sl),
                    initial_sl_dist=abs(float(t.entry_price) - float(t.initial_sl)),
                    units_oz=0.0,
                    initial_risk_usd=params.initial_capital * params.risk_pct,
                    gross_pnl_usd=float(t.net_pnl_fixed + t.cost_fixed - t.swap_fixed),
                    cost_usd=float(t.cost_fixed),
                    swap_usd=float(t.swap_fixed),
                    net_pnl_usd=float(t.net_pnl_fixed),
                    realized_r=float(t.realized_r),
                    partial_taken=bool(t.partial_taken),
                    exit_reason=EXIT_NAMES.get(int(t.exit_reason), "OTHER"),
                    hold_bars=xb - eb + 1,
                    ambiguous_bar=bool(t.ambig),
                    entry_regime=int(t.entry_regime),
                )
            )

    pf = (summ.gross_win_r / summ.gross_loss_r) if summ.gross_loss_r > 0 else (999.0 if summ.gross_win_r > 0 else 0.0)
    annual_r_map = {min_yr + i: float(ann_r[i]) for i in range(n_yrs) if ann_tr[i] > 0}
    annual_tr_map = {min_yr + i: int(ann_tr[i]) for i in range(n_yrs) if ann_tr[i] > 0}
    return BacktestResult(
        engine_name="c_avx512_omp",
        n_trades=int(summ.n_trades),
        n_wins=int(summ.n_wins),
        n_losses=int(summ.n_losses),
        ambiguous_bars=int(summ.ambiguous_bars),
        total_net_r=float(summ.total_net_r),
        profit_factor=float(pf),
        max_dd_r=float(summ.max_dd_r),
        max_dd_fixed_pct=float(summ.max_dd_fixed_pct),
        max_dd_comp_pct=float(summ.max_dd_comp_pct),
        final_equity_fixed=float(summ.final_eq_fixed),
        final_equity_comp=float(summ.final_eq_comp),
        annual_r=annual_r_map,
        annual_trades=annual_tr_map,
        daily_returns_fixed=d_ret_f[:nd].copy(),
        daily_returns_comp=d_ret_c[:nd].copy(),
        daily_day_ids=d_ids[:nd].copy(),
        trades=trades,
    )


def pack_params_array(params_list: list[SimParams]) -> ctypes.Array:
    arr = (CSimParams * len(params_list))()
    for i, p in enumerate(params_list):
        arr[i] = to_c_params(p)
    return arr


def run_c_batch_multi_sl(
    bars: BarData,
    sig_dir: np.ndarray,
    sl_mat: np.ndarray,
    params_arr: ctypes.Array,
    n_exit: int,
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
    return_annual_mat: bool = False,
    track_daily_sharpe: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Run exact OpenMP-parallel sweep over (n_sl x n_exit) sharing one entry signal."""
    lib = get_c_lib()
    n = len(bars)
    if end_idx is None or end_idx > n:
        end_idx = n
    sd = np.ascontiguousarray(sig_dir, dtype=np.int8)
    slm = np.ascontiguousarray(sl_mat, dtype=np.float64)
    n_sl = int(slm.shape[0])
    el = np.ascontiguousarray(sig_exit_long, dtype=np.int8) if sig_exit_long is not None else np.zeros(n, dtype=np.int8)
    es = np.ascontiguousarray(sig_exit_short, dtype=np.int8) if sig_exit_short is not None else np.zeros(n, dtype=np.int8)
    at = np.ascontiguousarray(atr, dtype=np.float64) if atr is not None else np.ascontiguousarray(np.maximum(bars.high - bars.low, 0.1), dtype=np.float64)
    rg = np.ascontiguousarray(regime_id, dtype=np.int8) if regime_id is not None else np.zeros(n, dtype=np.int8)
    ns_ptr = np.ascontiguousarray(next_sig_idx, dtype=np.int32).ctypes.data if next_sig_idx is not None else 0

    use_m1 = int(bars.tf_minutes > 1 and m1_high is not None and m1_low is not None)
    mh_ptr = np.ascontiguousarray(m1_high, dtype=np.float64).ctypes.data if use_m1 else 0
    ml_ptr = np.ascontiguousarray(m1_low, dtype=np.float64).ctypes.data if use_m1 else 0

    min_yr = int(bars.year[start_idx]) if end_idx > start_idx else 2004
    max_yr = int(bars.year[end_idx - 1]) if end_idx > start_idx else 2026
    n_yrs = max(1, max_yr - min_yr + 1)

    total = n_sl * n_exit
    out_sum = np.empty(total, dtype=SUMMARY_DTYPE)
    ann_mat = np.zeros((total, n_yrs), dtype=np.float64) if return_annual_mat else None
    ccm = to_c_cost(cost_model)

    lib.simulate_batch_multi_sl_sweep(
        n,
        bars.open.ctypes.data, bars.high.ctypes.data, bars.low.ctypes.data, bars.close.ctypes.data,
        bars.year.ctypes.data, bars.dow.ctypes.data, bars.hour_utc.ctypes.data, bars.day_id.ctypes.data,
        bars.m1_start_idx.ctypes.data, bars.m1_end_idx.ctypes.data, int(bars.tf_minutes),
        mh_ptr, ml_ptr, use_m1,
        sd.ctypes.data,
        slm.ctypes.data, n_sl,
        el.ctypes.data, es.ctypes.data, at.ctypes.data, rg.ctypes.data,
        ns_ptr,
        ctypes.byref(ccm),
        ctypes.byref(params_arr), int(n_exit),
        int(start_idx), int(end_idx), min_yr, n_yrs,
        out_sum.ctypes.data,
        ann_mat.ctypes.data if ann_mat is not None else 0,
        1 if track_daily_sharpe else 0,
    )
    return out_sum, ann_mat, min_yr


COMPACT_BAR_DTYPE = np.dtype(
    [
        ("open", np.float64),
        ("high", np.float64),
        ("low", np.float64),
        ("close", np.float64),
        ("atr", np.float64),
        ("day_id", np.int64),
        ("m1_start", np.int32),
        ("m1_end", np.int32),
        ("year", np.int16),
        ("dow", np.int8),
        ("hour_utc", np.int8),
        ("regime_id", np.int8),
        ("sig_xl", np.int8),
        ("sig_xs", np.int8),
        ("pad", np.int8),
    ],
    align=True,
)


def pack_compact_bars(
    bars: BarData,
    atr: np.ndarray | None = None,
    regime_id: np.ndarray | None = None,
    sig_exit_long: np.ndarray | None = None,
    sig_exit_short: np.ndarray | None = None,
) -> np.ndarray:
    """Pack BarData + atr/regime/exit signals once into 64-byte cache-line-aligned AoS array."""
    lib = get_c_lib()
    n = len(bars)
    cb = np.empty(n, dtype=COMPACT_BAR_DTYPE)
    at = np.ascontiguousarray(atr, dtype=np.float64) if atr is not None else 0
    rg = np.ascontiguousarray(regime_id, dtype=np.int8) if regime_id is not None else 0
    el = np.ascontiguousarray(sig_exit_long, dtype=np.int8) if sig_exit_long is not None else 0
    es = np.ascontiguousarray(sig_exit_short, dtype=np.int8) if sig_exit_short is not None else 0
    lib.pack_compact_bars(
        n,
        bars.open.ctypes.data, bars.high.ctypes.data, bars.low.ctypes.data, bars.close.ctypes.data,
        at.ctypes.data if isinstance(at, np.ndarray) else 0,
        bars.day_id.ctypes.data, bars.m1_start_idx.ctypes.data, bars.m1_end_idx.ctypes.data,
        bars.year.ctypes.data, bars.dow.ctypes.data, bars.hour_utc.ctypes.data,
        rg.ctypes.data if isinstance(rg, np.ndarray) else 0,
        el.ctypes.data if isinstance(el, np.ndarray) else 0,
        es.ctypes.data if isinstance(es, np.ndarray) else 0,
        cb.ctypes.data,
    )
    return cb


def run_c_fine_micro_sweep(
    cb: np.ndarray,
    tf_minutes: int,
    sig_dir: np.ndarray,
    sl_mat: np.ndarray,
    params_arr: ctypes.Array,
    n_exit: int,
    next_sig_idx: np.ndarray | None = None,
    cost_model: CostModel = CostModel(),
    m1_high: np.ndarray | None = None,
    m1_low: np.ndarray | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    min_year: int = 2004,
    max_year: int = 2021,
    return_annual_mat: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Execute cache-hot CompactBar OpenMP sweep across (n_sl x n_exit)."""
    lib = get_c_lib()
    n = len(cb)
    if end_idx is None or end_idx > n:
        end_idx = n
    sd = np.ascontiguousarray(sig_dir, dtype=np.int8)
    slm = np.ascontiguousarray(sl_mat, dtype=np.float64)
    n_sl = int(slm.shape[0])
    ns_ptr = np.ascontiguousarray(next_sig_idx, dtype=np.int32).ctypes.data if next_sig_idx is not None else 0
    use_m1 = int(tf_minutes > 1 and m1_high is not None and m1_low is not None)
    mh_ptr = np.ascontiguousarray(m1_high, dtype=np.float64).ctypes.data if use_m1 else 0
    ml_ptr = np.ascontiguousarray(m1_low, dtype=np.float64).ctypes.data if use_m1 else 0
    n_yrs = max(1, max_year - min_year + 1)
    total = n_sl * n_exit
    out_sum = np.empty(total, dtype=SUMMARY_DTYPE)
    ann_mat = np.zeros((total, n_yrs), dtype=np.float64) if return_annual_mat else None
    ccm = to_c_cost(cost_model)
    lib.simulate_fine_micro_sweep(
        cb.ctypes.data, n, int(tf_minutes),
        mh_ptr, ml_ptr, use_m1,
        sd.ctypes.data, slm.ctypes.data, n_sl, ns_ptr,
        ctypes.byref(ccm), ctypes.byref(params_arr), int(n_exit),
        int(start_idx), int(end_idx), int(min_year), int(n_yrs),
        out_sum.ctypes.data,
        ann_mat.ctypes.data if ann_mat is not None else 0,
    )
    return out_sum, ann_mat, min_year

