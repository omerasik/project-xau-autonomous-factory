"""Numba @njit(parallel=True) exact backtesting engine for head-to-head benchmarking."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from xau_factory.backtest.models import CostModel, SimParams
from xau_factory.data.timeframes import BarData

_TOL = 1e-9


@njit(inline="always")
def _hs_at(base_sp: float, roll_sp: float, cmult: float, hr: int) -> float:
    sp = roll_sp if (hr == 21 or hr == 22) else base_sp
    return 0.5 * sp * cmult


@njit(parallel=True, fastmath=False)
def _numba_sweep_kernel(
    open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray,
    dow_a: np.ndarray, hour_a: np.ndarray, day_a: np.ndarray,
    m1_s: np.ndarray, m1_e: np.ndarray, tf_min: int,
    m1_h: np.ndarray, m1_l: np.ndarray, use_m1: int,
    sig_dir: np.ndarray, sl_mat: np.ndarray, atr: np.ndarray,
    next_sig: np.ndarray,
    tp_r_arr: np.ndarray, trail_arr: np.ndarray, be_arr: np.ndarray, hold_arr: np.ndarray,
    init_cap: float, risk_pct: float, leverage: float,
    base_sp: float, roll_sp: float, slip_side: float, comm_rt: float,
    swap_ann_l: float, swap_ann_s: float, cmult: float,
    start_idx: int, end_idx: int,
    out_trades: np.ndarray, out_net_r: np.ndarray, out_mdd_r: np.ndarray,
) -> None:
    n_sl = sl_mat.shape[0]
    n_exit = tp_r_arr.shape[0]
    total = n_sl * n_exit
    slip = slip_side * cmult
    hcomm = 0.5 * comm_rt * cmult
    base_hs = 0.5 * base_sp * cmult
    swap_l = (swap_ann_l / 365.0) * (cmult if swap_ann_l < 0.0 else 1.0)
    swap_s = (swap_ann_s / 365.0) * (cmult if swap_ann_s < 0.0 else 1.0)

    for idx in prange(total):
        si = idx // n_exit
        ei = idx % n_exit
        tp_r = tp_r_arr[ei]
        trail_m = trail_arr[ei]
        be_tr = be_arr[ei]
        max_h = hold_arr[ei]
        has_tp = tp_r > 0.0
        has_be = be_tr > 0.0
        has_trail = trail_m > 0.0

        eq_r = 0.0
        peak_r = 0.0
        mdd_r = 0.0
        n_tr = 0

        in_pos = False
        pos_dir = 0
        entry_bar = 0
        entry_px = 0.0
        cur_sl = 0.0
        sl_dist = 0.0
        tp_px = 0.0
        units_f = 0.0
        init_risk_f = 0.0
        rpnl_f = 0.0
        swap_f = 0.0
        best_fav = 0.0
        last_day = -1
        last_close = 0.0

        b = start_idx
        while b < end_idx:
            if not in_pos:
                if b <= start_idx or sig_dir[b - 1] == 0:
                    q_idx = start_idx if b <= start_idx else b - 1
                    tgt = next_sig[q_idx]
                    if tgt < 0:
                        break
                    jmp = tgt + 1
                    if jmp >= end_idx:
                        break
                    if jmp > b:
                        last_day = day_a[jmp - 1]
                        last_close = close_a[jmp - 1]
                        b = jmp

            o = open_a[b]
            h = high_a[b]
            l = low_a[b]
            c = close_a[b]
            hr = hour_a[b]
            did = day_a[b]

            if last_day != -1 and did != last_day and in_pos and b > entry_bar:
                mult = 3.0 if dow_a[b - 1] == 2 else 1.0
                rate = swap_l if pos_dir > 0 else swap_s
                swap_f += units_f * last_close * rate * mult

            if not in_pos and b > start_idx:
                d_sig = sig_dir[b - 1]
                if d_sig != 0:
                    sdist = sl_mat[si, b - 1]
                    if np.isfinite(sdist) and sdist > 0.0:
                        pos_dir = d_sig
                        sl_dist = sdist if sdist >= 0.10 else 0.10
                        entry_bar = b
                        entry_px = o
                        cur_sl = entry_px - pos_dir * sl_dist
                        tp_px = entry_px + pos_dir * tp_r * sl_dist
                        ec = _hs_at(base_sp, roll_sp, cmult, hr) + hcomm + slip
                        risk_oz = sl_dist + ec + (base_hs + hcomm + slip)
                        units_f = min((init_cap * risk_pct) / risk_oz, (init_cap * leverage) / entry_px)
                        init_risk_f = units_f * risk_oz
                        rpnl_f = -ec * units_f
                        swap_f = 0.0
                        best_fav = entry_px
                        in_pos = True

            if in_pos:
                closed = False
                exit_px = 0.0
                exit_hr = hr
                is_stop_like = True

                if b > entry_bar:
                    if pos_dir > 0:
                        if o <= cur_sl + _TOL:
                            exit_px = o
                            closed = True
                        elif has_tp and o >= tp_px - _TOL:
                            exit_px = o
                            is_stop_like = False
                            closed = True
                    else:
                        if o >= cur_sl - _TOL:
                            exit_px = o
                            closed = True
                        elif has_tp and o <= tp_px + _TOL:
                            exit_px = o
                            is_stop_like = False
                            closed = True

                if not closed:
                    if pos_dir > 0:
                        sh = l <= cur_sl + _TOL
                        th = has_tp and h >= tp_px - _TOL
                    else:
                        sh = h >= cur_sl - _TOL
                        th = has_tp and l <= tp_px + _TOL
                    if sh and th:
                        if use_m1 == 1 and tf_min > 1 and m1_e[b] > m1_s[b]:
                            exit_px = cur_sl
                            closed = True
                            for m in range(m1_s[b], m1_e[b]):
                                if pos_dir > 0:
                                    s1 = m1_l[m] <= cur_sl + _TOL
                                    t1 = m1_h[m] >= tp_px - _TOL
                                else:
                                    s1 = m1_h[m] >= cur_sl - _TOL
                                    t1 = m1_l[m] <= tp_px + _TOL
                                if s1:
                                    exit_px = cur_sl
                                    break
                                if t1:
                                    exit_px = tp_px
                                    is_stop_like = False
                                    break
                        else:
                            exit_px = cur_sl
                            closed = True
                    elif sh:
                        exit_px = cur_sl
                        closed = True
                    elif th:
                        exit_px = tp_px
                        is_stop_like = False
                        closed = True

                if not closed:
                    if b == end_idx - 1:
                        exit_px = c
                        closed = True
                    elif max_h > 0 and (b - entry_bar + 1) >= max_h:
                        exit_px = open_a[b + 1]
                        exit_hr = hour_a[b + 1]
                        closed = True

                if closed:
                    c_oz = _hs_at(base_sp, roll_sp, cmult, exit_hr) + hcomm + (slip if is_stop_like else 0.0)
                    rpnl_f += (exit_px - entry_px) * pos_dir * units_f - c_oz * units_f
                    net_f = rpnl_f + swap_f
                    rv = net_f / init_risk_f if init_risk_f > 0.0 else 0.0
                    eq_r += rv
                    if eq_r > peak_r:
                        peak_r = eq_r
                    if peak_r - eq_r > mdd_r:
                        mdd_r = peak_r - eq_r
                    n_tr += 1
                    in_pos = False
                else:
                    if pos_dir > 0:
                        if h > best_fav:
                            best_fav = h
                        fr = (best_fav - entry_px) / sl_dist
                        if has_be and fr >= be_tr:
                            bl = entry_px + 0.05 * sl_dist
                            if bl > cur_sl:
                                cur_sl = bl
                        if has_trail and atr[b] > 0.0:
                            tl = best_fav - trail_m * atr[b]
                            if tl > cur_sl:
                                cur_sl = tl
                    else:
                        if l < best_fav:
                            best_fav = l
                        fr = (entry_px - best_fav) / sl_dist
                        if has_be and fr >= be_tr:
                            bl = entry_px - 0.05 * sl_dist
                            if bl < cur_sl:
                                cur_sl = bl
                        if has_trail and atr[b] > 0.0:
                            tl = best_fav + trail_m * atr[b]
                            if tl < cur_sl:
                                cur_sl = tl

            last_day = did
            last_close = c
            b += 1

        out_trades[idx] = n_tr
        out_net_r[idx] = eq_r
        out_mdd_r[idx] = mdd_r


def run_numba_batch_multi_sl(
    bars: BarData,
    sig_dir: np.ndarray,
    sl_mat: np.ndarray,
    params_list: list[SimParams],
    atr: np.ndarray,
    next_sig_idx: np.ndarray,
    cost_model: CostModel = CostModel(),
    m1_high: np.ndarray | None = None,
    m1_low: np.ndarray | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if end_idx is None:
        end_idx = len(bars)
    n_sl = sl_mat.shape[0]
    n_exit = len(params_list)
    tp_arr = np.array([p.tp_r for p in params_list], dtype=np.float64)
    tr_arr = np.array([p.trail_mult for p in params_list], dtype=np.float64)
    be_arr = np.array([p.be_trigger_r for p in params_list], dtype=np.float64)
    hd_arr = np.array([p.max_hold_bars for p in params_list], dtype=np.int32)
    out_tr = np.empty(n_sl * n_exit, dtype=np.int32)
    out_r = np.empty(n_sl * n_exit, dtype=np.float64)
    out_dd = np.empty(n_sl * n_exit, dtype=np.float64)
    use_m1 = 1 if (bars.tf_minutes > 1 and m1_high is not None and m1_low is not None) else 0
    mh = m1_high if use_m1 else np.empty(0, dtype=np.float64)
    ml = m1_low if use_m1 else np.empty(0, dtype=np.float64)
    _numba_sweep_kernel(
        bars.open, bars.high, bars.low, bars.close,
        bars.dow, bars.hour_utc, bars.day_id,
        bars.m1_start_idx, bars.m1_end_idx, int(bars.tf_minutes),
        mh, ml, use_m1,
        sig_dir, sl_mat, atr, next_sig_idx,
        tp_arr, tr_arr, be_arr, hd_arr,
        params_list[0].initial_capital, params_list[0].risk_pct, params_list[0].leverage,
        cost_model.base_spread_usd, cost_model.rollover_spread_usd,
        cost_model.slippage_per_side_usd, cost_model.commission_rt_usd,
        cost_model.swap_annual_long, cost_model.swap_annual_short,
        cost_model.cost_multiplier,
        start_idx, end_idx,
        out_tr, out_r, out_dd,
    )
    return out_tr, out_r, out_dd
