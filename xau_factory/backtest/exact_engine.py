"""Exact Decimal reference backtesting engine for Project XAU.

Every price, position size, fill, cost, swap, equity update, and Realized R is
computed in Python `decimal.Decimal` (50-digit precision) so there is zero silent
floating-point drift. This is the authoritative oracle against which C/AVX-512,
Rust, and Numba kernels are reconciled trade-by-trade.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Final

import numpy as np

from xau_factory.backtest.models import (
    EXIT_BREAKEVEN,
    EXIT_NAMES,
    EXIT_PARTIAL_AND_STOP,
    EXIT_PARTIAL_AND_TARGET,
    EXIT_REGIME,
    EXIT_SIGNAL,
    EXIT_STOP,
    EXIT_TARGET,
    EXIT_TIME,
    EXIT_TRAILING,
    EXIT_WINDOW_END,
    ORDER_LIMIT,
    ORDER_MARKET,
    ORDER_STOP,
    TIE_TOLERANCE,
    BacktestResult,
    CostModel,
    SimParams,
    TradeRecord,
)
from xau_factory.data.timeframes import BarData

_D = lambda x: Decimal(repr(float(x)))
_ZERO: Final = Decimal(0)
_ONE: Final = Decimal(1)
_TOL: Final = Decimal(str(TIE_TOLERANCE))


def _check_m1_order(
    direction: int,
    sl_px: Decimal,
    tp_px: Decimal | None,
    ptp_px: Decimal | None,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_s: int,
    m1_e: int,
) -> tuple[bool, bool, bool, bool]:
    """Scan canonical M1 bars chronologically when multiple barriers lie inside a HTF bar.

    Returns (sl_first, tp_hit, ptp_hit_before_sl, same_m1_ambiguous).
    """
    ptp_first = False
    for m in range(m1_s, m1_e):
        mh = _D(m1_high[m])
        ml = _D(m1_low[m])
        if direction > 0:
            s_hit = ml <= sl_px + _TOL
            t_hit = (tp_px is not None) and (mh >= tp_px - _TOL)
            p_hit = (ptp_px is not None) and (not ptp_first) and (mh >= ptp_px - _TOL)
        else:
            s_hit = mh >= sl_px - _TOL
            t_hit = (tp_px is not None) and (ml <= tp_px + _TOL)
            p_hit = (ptp_px is not None) and (not ptp_first) and (ml <= ptp_px + _TOL)

        if s_hit and (t_hit or p_hit):
            # Conservative rule: SL hits first inside the same M1 bar
            return True, False, ptp_first, True
        if s_hit:
            return True, False, ptp_first, False
        if t_hit:
            return False, True, ptp_first, False
        if p_hit:
            ptp_first = True
    return False, False, ptp_first, False


def run_exact_decimal_backtest(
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
) -> BacktestResult:
    """Run exact Decimal event-driven bar simulation on [start_idx, end_idx)."""
    n = len(bars)
    if end_idx is None or end_idx > n:
        end_idx = n
    if sig_exit_long is None:
        sig_exit_long = np.zeros(n, dtype=np.int8)
    if sig_exit_short is None:
        sig_exit_short = np.zeros(n, dtype=np.int8)
    if atr is None:
        atr = np.maximum(bars.high - bars.low, 0.1)
    if regime_id is None:
        regime_id = np.zeros(n, dtype=np.int8)

    use_m1 = (
        bars.tf_minutes > 1
        and m1_high is not None
        and m1_low is not None
    )

    with localcontext() as ctx:
        ctx.prec = 50

        init_cap = _D(params.initial_capital)
        risk_pct = _D(params.risk_pct)
        leverage = _D(params.leverage)
        tp_r_d = _D(params.tp_r)
        ptp_r_d = _D(params.partial_tp_r)
        ptp_frac_d = _D(params.partial_tp_frac)
        be_trig_d = _D(params.be_trigger_r)
        be_off_d = _D(params.be_offset_r)
        trail_mult_d = _D(params.trail_mult)
        trail_start_d = _D(params.trail_start_r)
        ord_off_atr_d = _D(params.order_offset_atr)
        min_sl_d = _D(params.min_sl_dist)

        in_bps = bool(cost_model.cost_in_bps)
        bps_scale = Decimal("0.0001")
        slip_d = _D(cost_model.slippage())
        hcomm_d = _D(cost_model.half_comm())
        base_hs_d = _D(cost_model.half_spread(12))
        swap_long_d = _D(cost_model.daily_swap_rate(1))
        swap_short_d = _D(cost_model.daily_swap_rate(-1))

        eq_fixed = init_cap
        eq_comp = init_cap
        peak_fixed = init_cap
        peak_comp = init_cap
        max_dd_fixed = _ZERO
        max_dd_comp = _ZERO

        eq_r = _ZERO
        peak_r = _ZERO
        max_dd_r = _ZERO

        gross_win_r = _ZERO
        gross_loss_r = _ZERO
        n_wins = 0
        n_losses = 0
        ambiguous_bars = 0

        trades: list[TradeRecord] = []
        annual_r_d: dict[int, Decimal] = {}
        annual_trades: dict[int, int] = {}

        # Daily MtM tracking
        daily_day_ids: list[int] = []
        daily_eq_fixed: list[Decimal] = []
        daily_eq_comp: list[Decimal] = []

        # Position state
        in_pos = False
        pos_dir = 0
        entry_bar = -1
        entry_px = _ZERO
        entry_regime = 0
        init_sl = _ZERO
        cur_sl = _ZERO
        sl_dist = _ZERO
        tp_px: Decimal | None = None
        ptp_px: Decimal | None = None
        units_fixed = _ZERO
        units_comp = _ZERO
        rem_frac = _ONE
        init_risk_fixed = _ZERO
        init_risk_comp = _ZERO
        realized_pnl_fixed = _ZERO
        realized_pnl_comp = _ZERO
        realized_cost_fixed = _ZERO
        swap_acc_fixed = _ZERO
        swap_acc_comp = _ZERO
        best_fav = _ZERO
        partial_taken = False
        sl_is_be = False
        sl_is_trail = False
        ambig_trade = False
        non_mkt_fill_this_bar = False
        fill_m = -1
        cooldown_until = start_idx

        last_day = -1
        last_close_d = _ZERO

        def _scale_px(val: Decimal, px: Decimal) -> Decimal:
            return val * px * bps_scale if in_bps else val

        def hs_at(hr: int, px: Decimal) -> Decimal:
            return _scale_px(_D(cost_model.half_spread(int(hr))), px)

        def base_hs_at(px: Decimal) -> Decimal:
            return _scale_px(base_hs_d, px)

        def hcomm_at(px: Decimal) -> Decimal:
            return _scale_px(hcomm_d, px)

        def slip_at(px: Decimal) -> Decimal:
            return _scale_px(slip_d, px)

        def close_leg(qty_f: Decimal, qty_c: Decimal, fill_px: Decimal, hr: int, is_stop_like: bool) -> tuple[Decimal, Decimal, Decimal, Decimal]:
            hs = hs_at(hr, fill_px)
            c_per_oz = hs + hcomm_at(fill_px) + (slip_at(fill_px) if is_stop_like else _ZERO)
            gross_f = (fill_px - entry_px) * Decimal(pos_dir) * qty_f
            gross_c = (fill_px - entry_px) * Decimal(pos_dir) * qty_c
            cost_f = c_per_oz * qty_f
            cost_c = c_per_oz * qty_c
            return gross_f, cost_f, gross_c, cost_c

        def finalize_trade(exit_bar_i: int, reason_code: int, exit_px_final: Decimal, hr: int, is_stop_like: bool) -> None:
            nonlocal in_pos, eq_fixed, eq_comp, eq_r, peak_r, max_dd_r
            nonlocal peak_fixed, max_dd_fixed, peak_comp, max_dd_comp
            nonlocal gross_win_r, gross_loss_r, n_wins, n_losses, cooldown_until
            nonlocal realized_pnl_fixed, realized_pnl_comp, realized_cost_fixed

            qf = units_fixed * rem_frac
            qc = units_comp * rem_frac
            gf, cf, gc, cc = close_leg(qf, qc, exit_px_final, hr, is_stop_like)
            realized_pnl_fixed += gf - cf
            realized_pnl_comp += gc - cc
            realized_cost_fixed += cf

            net_f = realized_pnl_fixed + swap_acc_fixed
            net_c = realized_pnl_comp + swap_acc_comp
            gross_total_f = net_f + realized_cost_fixed - swap_acc_fixed

            r_val = net_f / init_risk_fixed if init_risk_fixed > _ZERO else _ZERO

            eq_fixed += net_f
            eq_comp += net_c
            if eq_comp < _ZERO:
                eq_comp = _ZERO

            eq_r += r_val
            if eq_r > peak_r:
                peak_r = eq_r
            dd_r = peak_r - eq_r
            if dd_r > max_dd_r:
                max_dd_r = dd_r

            if eq_fixed > peak_fixed:
                peak_fixed = eq_fixed
            if peak_fixed > _ZERO:
                ddf = (peak_fixed - eq_fixed) / peak_fixed
                if ddf > max_dd_fixed:
                    max_dd_fixed = ddf

            if eq_comp > peak_comp:
                peak_comp = eq_comp
            if peak_comp > _ZERO:
                ddc = (peak_comp - eq_comp) / peak_comp
                if ddc > max_dd_comp:
                    max_dd_comp = ddc

            if r_val > _ZERO:
                n_wins += 1
                gross_win_r += r_val
            else:
                n_losses += 1
                gross_loss_r += -r_val

            yr = int(bars.year[exit_bar_i])
            annual_r_d[yr] = annual_r_d.get(yr, _ZERO) + r_val
            annual_trades[yr] = annual_trades.get(yr, 0) + 1

            if record_trades:
                trades.append(
                    TradeRecord(
                        trade_id=len(trades) + 1,
                        direction=pos_dir,
                        entry_bar=entry_bar,
                        exit_bar=exit_bar_i,
                        entry_ts_ns=int(bars.open_ts_ns[entry_bar]),
                        exit_ts_ns=int(bars.close_ts_ns[exit_bar_i]),
                        entry_year=int(bars.year[entry_bar]),
                        exit_year=yr,
                        entry_price=float(entry_px),
                        exit_price=float(exit_px_final),
                        initial_sl=float(init_sl),
                        initial_sl_dist=float(sl_dist),
                        units_oz=float(units_fixed),
                        initial_risk_usd=float(init_risk_fixed),
                        gross_pnl_usd=float(gross_total_f),
                        cost_usd=float(realized_cost_fixed),
                        swap_usd=float(swap_acc_fixed),
                        net_pnl_usd=float(net_f),
                        realized_r=float(r_val),
                        partial_taken=partial_taken,
                        exit_reason=EXIT_NAMES.get(reason_code, "OTHER"),
                        hold_bars=exit_bar_i - entry_bar + 1,
                        ambiguous_bar=ambig_trade,
                        entry_regime=entry_regime,
                    )
                )

            in_pos = False
            cooldown_until = exit_bar_i + 1 + params.cooldown_bars

        def _stop_reason_code() -> int:
            if partial_taken:
                return EXIT_PARTIAL_AND_STOP
            if sl_is_trail:
                return EXIT_TRAILING
            if sl_is_be:
                return EXIT_BREAKEVEN
            return EXIT_STOP

        def open_position(bar_i: int, sig_i: int, fill_px: Decimal, is_limit: bool) -> None:
            nonlocal in_pos, pos_dir, entry_bar, entry_px, entry_regime, init_sl, cur_sl
            nonlocal sl_dist, tp_px, ptp_px, units_fixed, units_comp, rem_frac
            nonlocal init_risk_fixed, init_risk_comp, realized_pnl_fixed, realized_pnl_comp
            nonlocal realized_cost_fixed, swap_acc_fixed, swap_acc_comp, best_fav
            nonlocal partial_taken, sl_is_be, sl_is_trail, ambig_trade

            pos_dir = int(sig_dir[sig_i])
            raw_sl = _D(sig_sl_dist[sig_i])
            if raw_sl < min_sl_d:
                raw_sl = min_sl_d
            sl_dist = raw_sl
            entry_bar = bar_i
            entry_px = fill_px
            entry_regime = int(regime_id[sig_i])
            init_sl = entry_px - Decimal(pos_dir) * sl_dist
            cur_sl = init_sl
            tp_px = (entry_px + Decimal(pos_dir) * tp_r_d * sl_dist) if tp_r_d > _ZERO else None
            ptp_px = (
                (entry_px + Decimal(pos_dir) * ptp_r_d * sl_dist)
                if (ptp_r_d > _ZERO and ptp_frac_d > _ZERO and ptp_frac_d < _ONE)
                else None
            )

            hs = hs_at(int(bars.hour_utc[bar_i]), entry_px)
            entry_c_oz = hs + hcomm_at(entry_px) + (_ZERO if is_limit else slip_at(entry_px))
            est_exit_c_oz = base_hs_at(entry_px) + hcomm_at(entry_px) + slip_at(entry_px)
            risk_per_oz = sl_dist + entry_c_oz + est_exit_c_oz

            risk_f_target = init_cap * risk_pct
            max_oz_f = (init_cap * leverage) / entry_px
            units_fixed = risk_f_target / risk_per_oz
            if units_fixed > max_oz_f:
                units_fixed = max_oz_f
            init_risk_fixed = units_fixed * risk_per_oz

            risk_c_target = eq_comp * risk_pct
            max_oz_c = (eq_comp * leverage) / entry_px
            units_comp = risk_c_target / risk_per_oz if risk_per_oz > _ZERO else _ZERO
            if units_comp > max_oz_c:
                units_comp = max_oz_c
            init_risk_comp = units_comp * risk_per_oz

            rem_frac = _ONE
            realized_pnl_fixed = -entry_c_oz * units_fixed
            realized_pnl_comp = -entry_c_oz * units_comp
            realized_cost_fixed = entry_c_oz * units_fixed
            swap_acc_fixed = _ZERO
            swap_acc_comp = _ZERO
            best_fav = entry_px
            partial_taken = False
            sl_is_be = False
            sl_is_trail = False
            ambig_trade = False
            in_pos = True

        for b in range(start_idx, end_idx):
            o = _D(bars.open[b])
            h = _D(bars.high[b])
            l = _D(bars.low[b])
            c = _D(bars.close[b])
            hr = int(bars.hour_utc[b])
            did = int(bars.day_id[b])
            non_mkt_fill_this_bar = False
            fill_m = -1

            # Daily MtM snapshot on day change
            if last_day != -1 and did != last_day:
                mtm_f = eq_fixed
                mtm_c = eq_comp
                if in_pos:
                    mtm_f += realized_pnl_fixed + swap_acc_fixed + (last_close_d - entry_px) * Decimal(pos_dir) * (units_fixed * rem_frac)
                    mtm_c += realized_pnl_comp + swap_acc_comp + (last_close_d - entry_px) * Decimal(pos_dir) * (units_comp * rem_frac)
                daily_day_ids.append(last_day)
                daily_eq_fixed.append(mtm_f)
                daily_eq_comp.append(mtm_c if mtm_c > _ZERO else _ZERO)

                # Daily rollover swap if holding position across day boundary
                if in_pos and b > entry_bar:
                    prev_dow = int(bars.dow[b - 1])
                    mult = Decimal(3) if prev_dow == 2 else _ONE
                    rate = swap_long_d if pos_dir > 0 else swap_short_d
                    swap_acc_fixed += (units_fixed * rem_frac) * last_close_d * rate * mult
                    swap_acc_comp += (units_comp * rem_frac) * last_close_d * rate * mult

            # Attempt entry if flat (signal evaluated at sig_i = b - 1 - latency_bars)
            if not in_pos and b >= cooldown_until and eq_comp > _ZERO:
                sig_i = b - 1 - params.latency_bars
                if sig_i >= start_idx:
                    d_sig = int(sig_dir[sig_i])
                    if (d_sig > 0 and params.allow_long) or (d_sig < 0 and params.allow_short):
                        sdist = float(sig_sl_dist[sig_i])
                        if np.isfinite(sdist) and sdist > 0.0:
                            if params.order_type == ORDER_MARKET:
                                open_position(b, sig_i, o, is_limit=False)
                            elif params.order_type == ORDER_LIMIT or params.order_type == ORDER_STOP:
                                is_lim_ord = params.order_type == ORDER_LIMIT
                                sig_c = _D(bars.close[sig_i])
                                sig_a = _D(atr[sig_i])
                                trig = (
                                    sig_c - Decimal(d_sig) * ord_off_atr_d * sig_a
                                    if is_lim_ord
                                    else sig_c + Decimal(d_sig) * ord_off_atr_d * sig_a
                                )
                                want_low = (is_lim_ord and d_sig > 0) or ((not is_lim_ord) and d_sig < 0)
                                bar_hit = (l <= trig + _TOL) if want_low else (h >= trig - _TOL)
                                if bar_hit:
                                    m1s = int(bars.m1_start_idx[b])
                                    m1e = int(bars.m1_end_idx[b])
                                    if use_m1 and m1e > m1s:
                                        found_m = -1
                                        for m in range(m1s, m1e):
                                            hit_m = (
                                                (_D(m1_low[m]) <= trig + _TOL)  # type: ignore[index]
                                                if want_low
                                                else (_D(m1_high[m]) >= trig - _TOL)  # type: ignore[index]
                                            )
                                            if hit_m:
                                                found_m = m
                                                break
                                        if found_m >= 0:
                                            if found_m == m1s:
                                                fill = (o if o < trig else trig) if want_low else (o if o > trig else trig)
                                            else:
                                                fill = trig
                                            open_position(b, sig_i, fill, is_limit=is_lim_ord)
                                            non_mkt_fill_this_bar = True
                                            fill_m = found_m
                                    else:
                                        fill = (o if o < trig else trig) if want_low else (o if o > trig else trig)
                                        open_position(b, sig_i, fill, is_limit=is_lim_ord)
                                        non_mkt_fill_this_bar = True
                                        fill_m = -1

            # Manage open position
            if in_pos:
                closed = False
                # Gap check at bar open (only strictly after entry bar)
                if b > entry_bar:
                    if pos_dir > 0:
                        if o <= cur_sl + _TOL:
                            finalize_trade(b, _stop_reason_code(), o, hr, is_stop_like=True)
                            closed = True
                        elif tp_px is not None and o >= tp_px - _TOL:
                            finalize_trade(b, EXIT_PARTIAL_AND_TARGET if partial_taken else EXIT_TARGET, o, hr, is_stop_like=False)
                            closed = True
                    else:
                        if o >= cur_sl - _TOL:
                            finalize_trade(b, _stop_reason_code(), o, hr, is_stop_like=True)
                            closed = True
                        elif tp_px is not None and o <= tp_px + _TOL:
                            finalize_trade(b, EXIT_PARTIAL_AND_TARGET if partial_taken else EXIT_TARGET, o, hr, is_stop_like=False)
                            closed = True

                # Intrabar SL / Partial TP / TP checks
                if not closed:
                    if non_mkt_fill_this_bar:
                        # Strict chronological order after LIMIT/STOP entry fill:
                        # Never check SL/TP before fill_m; on fill_m itself, conservatively check SL only.
                        if use_m1 and fill_m >= 0:
                            mh_f = _D(m1_high[fill_m])  # type: ignore[index]
                            ml_f = _D(m1_low[fill_m])  # type: ignore[index]
                            if pos_dir > 0:
                                s_f = ml_f <= cur_sl + _TOL
                                t_f = (tp_px is not None) and (mh_f >= tp_px - _TOL)
                                p_f = (ptp_px is not None) and (not partial_taken) and (mh_f >= ptp_px - _TOL)
                            else:
                                s_f = mh_f >= cur_sl - _TOL
                                t_f = (tp_px is not None) and (ml_f <= tp_px + _TOL)
                                p_f = (ptp_px is not None) and (not partial_taken) and (ml_f <= ptp_px + _TOL)
                            if s_f:
                                if t_f or p_f:
                                    ambiguous_bars += 1
                                    ambig_trade = True
                                finalize_trade(b, _stop_reason_code(), cur_sl, hr, is_stop_like=True)
                                closed = True
                            elif (fill_m + 1) < int(bars.m1_end_idx[b]):
                                sl_first, m1_tp, m1_ptp, same_amb = _check_m1_order(
                                    pos_dir,
                                    cur_sl,
                                    tp_px,
                                    ptp_px if not partial_taken else None,
                                    m1_high,  # type: ignore[arg-type]
                                    m1_low,   # type: ignore[arg-type]
                                    fill_m + 1,
                                    int(bars.m1_end_idx[b]),
                                )
                                if same_amb:
                                    ambiguous_bars += 1
                                    ambig_trade = True
                                if m1_ptp and not partial_taken and ptp_px is not None:
                                    gf, cf, gc, cc = close_leg(units_fixed * ptp_frac_d, units_comp * ptp_frac_d, ptp_px, hr, is_stop_like=False)
                                    realized_pnl_fixed += gf - cf
                                    realized_pnl_comp += gc - cc
                                    realized_cost_fixed += cf
                                    rem_frac -= ptp_frac_d
                                    partial_taken = True
                                    if params.be_on_partial:
                                        be_lvl = entry_px + Decimal(pos_dir) * be_off_d * sl_dist
                                        if (pos_dir > 0 and be_lvl > cur_sl) or (pos_dir < 0 and be_lvl < cur_sl):
                                            cur_sl = be_lvl
                                            sl_is_be = True
                                if sl_first:
                                    finalize_trade(b, _stop_reason_code(), cur_sl, hr, is_stop_like=True)
                                    closed = True
                                elif m1_tp and tp_px is not None:
                                    finalize_trade(b, EXIT_PARTIAL_AND_TARGET if partial_taken else EXIT_TARGET, tp_px, hr, is_stop_like=False)
                                    closed = True
                        else:
                            sl_hit_nm = (l <= cur_sl + _TOL) if pos_dir > 0 else (h >= cur_sl - _TOL)
                            if sl_hit_nm:
                                finalize_trade(b, _stop_reason_code(), cur_sl, hr, is_stop_like=True)
                                closed = True
                    else:
                        if pos_dir > 0:
                            sl_hit = l <= cur_sl + _TOL
                            tp_hit = (tp_px is not None) and (h >= tp_px - _TOL)
                            ptp_hit = (ptp_px is not None) and (not partial_taken) and (h >= ptp_px - _TOL)
                        else:
                            sl_hit = h >= cur_sl - _TOL
                            tp_hit = (tp_px is not None) and (l <= tp_px + _TOL)
                            ptp_hit = (ptp_px is not None) and (not partial_taken) and (l <= ptp_px + _TOL)

                        if sl_hit and (tp_hit or ptp_hit):
                            if use_m1 and int(bars.m1_end_idx[b]) > int(bars.m1_start_idx[b]):
                                sl_first, m1_tp, m1_ptp, same_amb = _check_m1_order(
                                    pos_dir,
                                    cur_sl,
                                    tp_px,
                                    ptp_px if not partial_taken else None,
                                    m1_high,  # type: ignore[arg-type]
                                    m1_low,   # type: ignore[arg-type]
                                    int(bars.m1_start_idx[b]),
                                    int(bars.m1_end_idx[b]),
                                )
                                if same_amb:
                                    ambiguous_bars += 1
                                    ambig_trade = True
                                if m1_ptp and not partial_taken and ptp_px is not None:
                                    gf, cf, gc, cc = close_leg(units_fixed * ptp_frac_d, units_comp * ptp_frac_d, ptp_px, hr, is_stop_like=False)
                                    realized_pnl_fixed += gf - cf
                                    realized_pnl_comp += gc - cc
                                    realized_cost_fixed += cf
                                    rem_frac -= ptp_frac_d
                                    partial_taken = True
                                    if params.be_on_partial:
                                        be_lvl = entry_px + Decimal(pos_dir) * be_off_d * sl_dist
                                        if (pos_dir > 0 and be_lvl > cur_sl) or (pos_dir < 0 and be_lvl < cur_sl):
                                            cur_sl = be_lvl
                                            sl_is_be = True
                                if sl_first:
                                    finalize_trade(b, _stop_reason_code(), cur_sl, hr, is_stop_like=True)
                                    closed = True
                                elif m1_tp and tp_px is not None:
                                    finalize_trade(b, EXIT_PARTIAL_AND_TARGET if partial_taken else EXIT_TARGET, tp_px, hr, is_stop_like=False)
                                    closed = True
                            else:
                                ambiguous_bars += 1
                                ambig_trade = True
                                finalize_trade(b, _stop_reason_code(), cur_sl, hr, is_stop_like=True)
                                closed = True
                        elif sl_hit:
                            finalize_trade(b, _stop_reason_code(), cur_sl, hr, is_stop_like=True)
                            closed = True
                        else:
                            if ptp_hit and ptp_px is not None:
                                gf, cf, gc, cc = close_leg(units_fixed * ptp_frac_d, units_comp * ptp_frac_d, ptp_px, hr, is_stop_like=False)
                                realized_pnl_fixed += gf - cf
                                realized_pnl_comp += gc - cc
                                realized_cost_fixed += cf
                                rem_frac -= ptp_frac_d
                                partial_taken = True
                                if params.be_on_partial:
                                    be_lvl = entry_px + Decimal(pos_dir) * be_off_d * sl_dist
                                    if (pos_dir > 0 and be_lvl > cur_sl) or (pos_dir < 0 and be_lvl < cur_sl):
                                        cur_sl = be_lvl
                                        sl_is_be = True
                            if tp_hit and tp_px is not None:
                                finalize_trade(b, EXIT_PARTIAL_AND_TARGET if partial_taken else EXIT_TARGET, tp_px, hr, is_stop_like=False)
                                closed = True

                # End-of-bar exits (executed at next bar open, or current close on final bar)
                if not closed:
                    if b == end_idx - 1:
                        finalize_trade(b, EXIT_WINDOW_END, c, hr, is_stop_like=True)
                        closed = True
                    else:
                        exit_code = 0
                        if params.max_hold_bars > 0 and (b - entry_bar + 1) >= params.max_hold_bars:
                            exit_code = EXIT_TIME
                        elif params.use_regime_exit and int(regime_id[b]) != entry_regime:
                            exit_code = EXIT_REGIME
                        elif params.use_signal_exit:
                            if pos_dir > 0 and sig_exit_long[b]:
                                exit_code = EXIT_SIGNAL
                            elif pos_dir < 0 and sig_exit_short[b]:
                                exit_code = EXIT_SIGNAL
                        if exit_code != 0:
                            next_o = _D(bars.open[b + 1])
                            next_hr = int(bars.hour_utc[b + 1])
                            finalize_trade(b + 1, exit_code, next_o, next_hr, is_stop_like=True)
                            closed = True

                # Update trailing stop & break-even strictly AFTER bar close (for bar b+1!)
                if not closed:
                    if non_mkt_fill_this_bar:
                        post_h = entry_px
                        post_l = entry_px
                        if use_m1 and fill_m >= 0:
                            m1e_b = int(bars.m1_end_idx[b])
                            for m in range(fill_m + 1, m1e_b):
                                mh_p = _D(m1_high[m])  # type: ignore[index]
                                ml_p = _D(m1_low[m])  # type: ignore[index]
                                if mh_p > post_h:
                                    post_h = mh_p
                                if ml_p < post_l:
                                    post_l = ml_p
                    else:
                        post_h = h
                        post_l = l

                    if pos_dir > 0:
                        if post_h > best_fav:
                            best_fav = post_h
                        fav_r = (best_fav - entry_px) / sl_dist
                        if be_trig_d > _ZERO and fav_r >= be_trig_d:
                            be_lvl = entry_px + be_off_d * sl_dist
                            if be_lvl > cur_sl:
                                cur_sl = be_lvl
                                sl_is_be = True
                        if trail_mult_d > _ZERO and fav_r >= trail_start_d:
                            t_scale = _D(atr[b])
                            if t_scale > _ZERO:
                                t_lvl = best_fav - trail_mult_d * t_scale
                                if t_lvl > cur_sl:
                                    cur_sl = t_lvl
                                    sl_is_trail = True
                    else:
                        if post_l < best_fav:
                            best_fav = post_l
                        fav_r = (entry_px - best_fav) / sl_dist
                        if be_trig_d > _ZERO and fav_r >= be_trig_d:
                            be_lvl = entry_px - be_off_d * sl_dist
                            if be_lvl < cur_sl:
                                cur_sl = be_lvl
                                sl_is_be = True
                        if trail_mult_d > _ZERO and fav_r >= trail_start_d:
                            t_scale = _D(atr[b])
                            if t_scale > _ZERO:
                                t_lvl = best_fav + trail_mult_d * t_scale
                                if t_lvl < cur_sl:
                                    cur_sl = t_lvl
                                    sl_is_trail = True

            last_day = did
            last_close_d = c

        # Final daily MtM point
        if last_day != -1:
            daily_day_ids.append(last_day)
            daily_eq_fixed.append(eq_fixed)
            daily_eq_comp.append(eq_comp if eq_comp > _ZERO else _ZERO)

        # Daily simple returns
        n_days = len(daily_eq_fixed)
        d_ret_f = np.zeros(n_days, dtype=np.float64)
        d_ret_c = np.zeros(n_days, dtype=np.float64)
        prev_f = init_cap
        prev_c = init_cap
        for i in range(n_days):
            ef = daily_eq_fixed[i]
            ec = daily_eq_comp[i]
            d_ret_f[i] = float((ef - prev_f) / init_cap)
            d_ret_c[i] = float((ec - prev_c) / prev_c) if prev_c > _ZERO else 0.0
            prev_f = ef
            prev_c = ec

        pf = float(gross_win_r / gross_loss_r) if gross_loss_r > _ZERO else (999.0 if gross_win_r > _ZERO else 0.0)
        return BacktestResult(
            engine_name="exact_decimal",
            n_trades=n_wins + n_losses,
            n_wins=n_wins,
            n_losses=n_losses,
            ambiguous_bars=ambiguous_bars,
            total_net_r=float(eq_r),
            profit_factor=pf,
            max_dd_r=float(max_dd_r),
            max_dd_fixed_pct=float(max_dd_fixed * Decimal(100)),
            max_dd_comp_pct=float(max_dd_comp * Decimal(100)),
            final_equity_fixed=float(eq_fixed),
            final_equity_comp=float(eq_comp),
            annual_r={k: float(v) for k, v in sorted(annual_r_d.items())},
            annual_trades=dict(sorted(annual_trades.items())),
            daily_returns_fixed=d_ret_f,
            daily_returns_comp=d_ret_c,
            daily_day_ids=np.asarray(daily_day_ids, dtype=np.int64),
            trades=trades,
        )
