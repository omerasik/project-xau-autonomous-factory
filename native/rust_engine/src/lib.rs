//! Zero-dependency Rust multi-threaded exact backtesting engine for Project XAU.
//! Mirrors `native/c_engine/xau_sim.c` and `exact_engine.py` identically.

use std::slice;
use std::thread;

const TIE_TOL: f64 = 1e-9;
const ORDER_MARKET: i32 = 0;
const ORDER_LIMIT: i32 = 1;
const ORDER_STOP: i32 = 2;

const EXIT_STOP: i32 = 1;
const EXIT_TARGET: i32 = 2;
const EXIT_PARTIAL_AND_STOP: i32 = 3;
const EXIT_PARTIAL_AND_TARGET: i32 = 4;
const EXIT_TRAILING: i32 = 5;
const EXIT_BREAKEVEN: i32 = 6;
const EXIT_TIME: i32 = 7;
const EXIT_SIGNAL: i32 = 8;
const EXIT_REGIME: i32 = 9;
const EXIT_WINDOW_END: i32 = 11;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RSimParams {
    pub initial_capital: f64,
    pub risk_pct: f64,
    pub leverage: f64,
    pub order_type: i32,
    pub order_offset_atr: f64,
    pub tp_r: f64,
    pub partial_tp_r: f64,
    pub partial_tp_frac: f64,
    pub be_trigger_r: f64,
    pub be_offset_r: f64,
    pub be_on_partial: i32,
    pub trail_mult: f64,
    pub trail_start_r: f64,
    pub max_hold_bars: i32,
    pub use_signal_exit: i32,
    pub use_regime_exit: i32,
    pub cooldown_bars: i32,
    pub allow_long: i32,
    pub allow_short: i32,
    pub latency_bars: i32,
    pub min_sl_dist: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RCostModel {
    pub base_spread_usd: f64,
    pub rollover_spread_usd: f64,
    pub slippage_per_side_usd: f64,
    pub commission_rt_usd: f64,
    pub swap_annual_long: f64,
    pub swap_annual_short: f64,
    pub cost_multiplier: f64,
    pub cost_in_bps: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RSummary {
    pub n_trades: i32,
    pub n_wins: i32,
    pub n_losses: i32,
    pub ambiguous_bars: i32,
    pub total_net_r: f64,
    pub gross_win_r: f64,
    pub gross_loss_r: f64,
    pub max_dd_r: f64,
    pub max_dd_fixed_pct: f64,
    pub max_dd_comp_pct: f64,
    pub final_eq_fixed: f64,
    pub final_eq_comp: f64,
    pub sum_r_sq: f64,
    pub years_ge_30r: i32,
    pub daily_sharpe: f64,
    pub worst_year_r: f64,
    pub min_year_r_gt0: f64,
}

#[inline(always)]
fn scale_cost_px(cm: &RCostModel, val: f64, px: f64) -> f64 {
    if cm.cost_in_bps != 0 { val * px * 1e-4 } else { val }
}

#[inline(always)]
fn hs_at(cm: &RCostModel, hr: i8) -> f64 {
    let sp = if hr == 21 || hr == 22 {
        cm.rollover_spread_usd
    } else {
        cm.base_spread_usd
    };
    0.5 * sp * cm.cost_multiplier
}

#[inline(always)]
fn hs_at_px(cm: &RCostModel, hr: i8, px: f64) -> f64 {
    scale_cost_px(cm, hs_at(cm, hr), px)
}

#[inline(always)]
fn swap_rate(cm: &RCostModel, dir: i32) -> f64 {
    let ann = if dir > 0 { cm.swap_annual_long } else { cm.swap_annual_short };
    let mut r = ann / 365.0;
    if r < 0.0 {
        r *= cm.cost_multiplier;
    }
    r
}

#[inline(always)]
fn stop_reason(pt: bool, tr: bool, be: bool) -> i32 {
    if pt { EXIT_PARTIAL_AND_STOP }
    else if tr { EXIT_TRAILING }
    else if be { EXIT_BREAKEVEN }
    else { EXIT_STOP }
}

#[inline(always)]
fn check_m1(
    dir: i32, sl_px: f64, has_tp: bool, tp_px: f64, has_ptp: bool, ptp_px: f64,
    m1_h: &[f64], m1_l: &[f64], m1_s: usize, m1_e: usize,
) -> (bool, bool, bool, bool) {
    let mut ptp_first = false;
    for m in m1_s..m1_e {
        let mh = m1_h[m];
        let ml = m1_l[m];
        let (s_hit, t_hit, p_hit) = if dir > 0 {
            (ml <= sl_px + TIE_TOL, has_tp && mh >= tp_px - TIE_TOL, has_ptp && !ptp_first && mh >= ptp_px - TIE_TOL)
        } else {
            (mh >= sl_px - TIE_TOL, has_tp && ml <= tp_px + TIE_TOL, has_ptp && !ptp_first && ml <= ptp_px + TIE_TOL)
        };
        if s_hit && (t_hit || p_hit) { return (true, false, ptp_first, true); }
        if s_hit { return (true, false, ptp_first, false); }
        if t_hit { return (false, true, ptp_first, false); }
        if p_hit { ptp_first = true; }
    }
    (false, false, ptp_first, false)
}

#[inline(always)]
fn find_m1_fill(
    want_low: bool, trig: f64, bar_open: f64,
    m1_h: &[f64], m1_l: &[f64], m1_s: usize, m1_e: usize,
) -> Option<(f64, usize)> {
    for m in m1_s..m1_e {
        let hit = if want_low { m1_l[m] <= trig + TIE_TOL } else { m1_h[m] >= trig - TIE_TOL };
        if hit {
            let px = if m == m1_s {
                if want_low { bar_open.min(trig) } else { bar_open.max(trig) }
            } else {
                trig
            };
            return Some((px, m));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn sim_one(
    open: &[f64], high: &[f64], low: &[f64], close: &[f64],
    year: &[i32], dow: &[i8], hour_utc: &[i8], day_id: &[i64],
    m1_start: &[i64], m1_end: &[i64], tf_minutes: i32,
    m1_h: &[f64], m1_l: &[f64], use_m1: bool,
    sig_dir: &[i8], sig_sl: &[f64],
    sig_xl: &[i8], sig_xs: &[i8],
    atr: &[f64], regime: &[i8],
    next_sig: Option<&[i32]>,
    cm: &RCostModel, p: &RSimParams,
    start_idx: usize, end_idx: usize,
    min_year: i32, n_years: usize,
) -> RSummary {
    let init_cap = p.initial_capital;
    let slip = cm.slippage_per_side_usd * cm.cost_multiplier;
    let hcomm = 0.5 * cm.commission_rt_usd * cm.cost_multiplier;
    let base_hs = 0.5 * cm.base_spread_usd * cm.cost_multiplier;
    let swap_l = swap_rate(cm, 1);
    let swap_s = swap_rate(cm, -1);
    let has_tp = p.tp_r > 0.0;
    let has_ptp = p.partial_tp_r > 0.0 && p.partial_tp_frac > 0.0 && p.partial_tp_frac < 1.0;
    let has_be = p.be_trigger_r > 0.0;
    let has_trail = p.trail_mult > 0.0;

    let mut eq_f = init_cap;
    let mut eq_c = init_cap;
    let mut peak_f = init_cap;
    let mut peak_c = init_cap;
    let mut mdd_f = 0.0_f64;
    let mut mdd_c = 0.0_f64;
    let mut eq_r = 0.0_f64;
    let mut peak_r = 0.0_f64;
    let mut mdd_r = 0.0_f64;
    let mut gwin = 0.0_f64;
    let mut gloss = 0.0_f64;
    let mut sum_r2 = 0.0_f64;
    let mut n_tr = 0_i32;
    let mut n_w = 0_i32;
    let mut n_l = 0_i32;
    let mut ambig_tot = 0_i32;

    let mut yr_r = [0.0_f64; 64];
    let ny = n_years.min(64);

    let mut in_pos = false;
    let mut pos_dir = 0_i32;
    let mut entry_bar = 0_usize;
    let mut entry_regime = 0_i8;
    let mut entry_px = 0.0;
    let mut cur_sl = 0.0;
    let mut sl_dist = 0.0;
    let mut tp_px = 0.0;
    let mut ptp_px = 0.0;
    let mut units_f = 0.0;
    let mut units_c = 0.0;
    let mut rem_frac = 1.0;
    let mut init_risk_f = 0.0;
    let mut rpnl_f = 0.0;
    let mut rpnl_c = 0.0;
    let mut swap_f = 0.0;
    let mut swap_c = 0.0;
    let mut best_fav = 0.0;
    let mut partial_taken = false;
    let mut sl_is_be = false;
    let mut sl_is_trail = false;
    let mut cooldown_until = start_idx;
    let mut last_day = -1_i64;
    let mut last_close = 0.0;

    let mut b = start_idx;
    while b < end_idx {
        if !in_pos && b >= cooldown_until {
            if let Some(ns) = next_sig {
                let lat = 1 + (p.latency_bars as usize);
                let sig_start = if b < start_idx + lat {
                    start_idx
                } else {
                    let s = b - lat;
                    if sig_dir[s] != 0 { s } else { s }
                };
                if b < start_idx + lat || sig_dir[b - lat] == 0 {
                    let target = ns[sig_start];
                    if target < 0 { break; }
                    let jmp = (target as usize) + lat;
                    if jmp >= end_idx { break; }
                    if jmp > b {
                        last_day = day_id[jmp - 1];
                        last_close = close[jmp - 1];
                        b = jmp;
                    }
                }
            }
        }
        let o = open[b];
        let h = high[b];
        let l = low[b];
        let c = close[b];
        let hr = hour_utc[b];
        let did = day_id[b];
        let mut non_mkt_fill_this_bar = false;
        let mut fill_m: Option<usize> = None;

        if last_day != -1 && did != last_day && in_pos && b > entry_bar {
            let mult = if dow[b - 1] == 2 { 3.0 } else { 1.0 };
            let rate = if pos_dir > 0 { swap_l } else { swap_s };
            swap_f += (units_f * rem_frac) * last_close * rate * mult;
            swap_c += (units_c * rem_frac) * last_close * rate * mult;
        }

        if !in_pos && b >= cooldown_until && eq_c > 0.0 {
            let lat = 1 + (p.latency_bars as usize);
            if b >= start_idx + lat {
                let sig_i = b - lat;
                let d_sig = sig_dir[sig_i];
                if (d_sig > 0 && p.allow_long != 0) || (d_sig < 0 && p.allow_short != 0) {
                    let sdist = sig_sl[sig_i];
                    if sdist.is_finite() && sdist > 0.0 {
                        let mut filled = false;
                        let mut is_lim = false;
                        let mut fill_px = 0.0;
                        if p.order_type == ORDER_MARKET {
                            fill_px = o; filled = true;
                        } else if p.order_type == ORDER_LIMIT || p.order_type == ORDER_STOP {
                            let is_lim_ord = p.order_type == ORDER_LIMIT;
                            let trig = if is_lim_ord {
                                close[sig_i] - (d_sig as f64) * p.order_offset_atr * atr[sig_i]
                            } else {
                                close[sig_i] + (d_sig as f64) * p.order_offset_atr * atr[sig_i]
                            };
                            let want_low = (is_lim_ord && d_sig > 0) || (!is_lim_ord && d_sig < 0);
                            let bar_hit = if want_low { l <= trig + TIE_TOL } else { h >= trig - TIE_TOL };
                            if bar_hit {
                                if use_m1 && tf_minutes > 1 && m1_end[b] > m1_start[b] {
                                    if let Some((px, fm)) = find_m1_fill(want_low, trig, o, m1_h, m1_l, m1_start[b] as usize, m1_end[b] as usize) {
                                        fill_px = px; filled = true; is_lim = is_lim_ord;
                                        non_mkt_fill_this_bar = true; fill_m = Some(fm);
                                    }
                                } else {
                                    fill_px = if want_low { o.min(trig) } else { o.max(trig) };
                                    filled = true; is_lim = is_lim_ord;
                                    non_mkt_fill_this_bar = true; fill_m = None;
                                }
                            }
                        }
                        if filled {
                            pos_dir = d_sig as i32;
                            sl_dist = sdist.max(p.min_sl_dist);
                            entry_bar = b;
                            entry_px = fill_px;
                            entry_regime = regime[sig_i];
                            cur_sl = entry_px - (pos_dir as f64) * sl_dist;
                            tp_px = entry_px + (pos_dir as f64) * p.tp_r * sl_dist;
                            ptp_px = entry_px + (pos_dir as f64) * p.partial_tp_r * sl_dist;
                            let ec = hs_at_px(cm, hr, entry_px) + scale_cost_px(cm, hcomm, entry_px) + if is_lim { 0.0 } else { scale_cost_px(cm, slip, entry_px) };
                            let risk_oz = sl_dist + ec + scale_cost_px(cm, base_hs + hcomm + slip, entry_px);
                            units_f = ((init_cap * p.risk_pct) / risk_oz).min((init_cap * p.leverage) / entry_px);
                            init_risk_f = units_f * risk_oz;
                            units_c = if risk_oz > 0.0 { ((eq_c * p.risk_pct) / risk_oz).min((eq_c * p.leverage) / entry_px) } else { 0.0 };
                            rem_frac = 1.0;
                            rpnl_f = -ec * units_f;
                            rpnl_c = -ec * units_c;
                            swap_f = 0.0; swap_c = 0.0;
                            best_fav = entry_px;
                            partial_taken = false; sl_is_be = false; sl_is_trail = false;
                            in_pos = true;
                        }
                    }
                }
            }
        }

        if in_pos {
            let mut closed = false;
            let mut exit_bar_i = b;
            let mut exit_code = 0_i32;
            let mut is_stop_like = true;
            let mut exit_px_f = 0.0;
            let mut exit_hr = hr;

            if b > entry_bar {
                if pos_dir > 0 {
                    if o <= cur_sl + TIE_TOL { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = o; closed = true; }
                    else if has_tp && o >= tp_px - TIE_TOL { exit_code = if partial_taken { EXIT_PARTIAL_AND_TARGET } else { EXIT_TARGET }; exit_px_f = o; is_stop_like = false; closed = true; }
                } else {
                    if o >= cur_sl - TIE_TOL { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = o; closed = true; }
                    else if has_tp && o <= tp_px + TIE_TOL { exit_code = if partial_taken { EXIT_PARTIAL_AND_TARGET } else { EXIT_TARGET }; exit_px_f = o; is_stop_like = false; closed = true; }
                }
            }

            if !closed {
                if non_mkt_fill_this_bar {
                    if let Some(fm) = fill_m {
                        let mh_f = m1_h[fm];
                        let ml_f = m1_l[fm];
                        let (s_f, t_f, p_f) = if pos_dir > 0 {
                            (ml_f <= cur_sl + TIE_TOL, has_tp && mh_f >= tp_px - TIE_TOL, has_ptp && !partial_taken && mh_f >= ptp_px - TIE_TOL)
                        } else {
                            (mh_f >= cur_sl - TIE_TOL, has_tp && ml_f <= tp_px + TIE_TOL, has_ptp && !partial_taken && ml_f <= ptp_px + TIE_TOL)
                        };
                        if s_f {
                            if t_f || p_f { ambig_tot += 1; }
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl; closed = true;
                        } else if fm + 1 < (m1_end[b] as usize) {
                            let (sf, mtp, mptp, samb) = check_m1(
                                pos_dir, cur_sl, has_tp, tp_px, has_ptp && !partial_taken, ptp_px,
                                m1_h, m1_l, fm + 1, m1_end[b] as usize,
                            );
                            if samb { ambig_tot += 1; }
                            if mptp && !partial_taken {
                                let c_oz = hs_at_px(cm, hr, ptp_px) + scale_cost_px(cm, hcomm, ptp_px);
                                let qf = units_f * p.partial_tp_frac;
                                let qc = units_c * p.partial_tp_frac;
                                rpnl_f += (ptp_px - entry_px) * (pos_dir as f64) * qf - c_oz * qf;
                                rpnl_c += (ptp_px - entry_px) * (pos_dir as f64) * qc - c_oz * qc;
                                rem_frac -= p.partial_tp_frac;
                                partial_taken = true;
                                if p.be_on_partial != 0 {
                                    let bl = entry_px + (pos_dir as f64) * p.be_offset_r * sl_dist;
                                    if (pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl) { cur_sl = bl; sl_is_be = true; }
                                }
                            }
                            if sf { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = cur_sl; closed = true; }
                            else if mtp { exit_code = if partial_taken { EXIT_PARTIAL_AND_TARGET } else { EXIT_TARGET }; exit_px_f = tp_px; is_stop_like = false; closed = true; }
                        }
                    } else {
                        let sl_hit_nm = if pos_dir > 0 { l <= cur_sl + TIE_TOL } else { h >= cur_sl - TIE_TOL };
                        if sl_hit_nm {
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl; closed = true;
                        }
                    }
                } else {
                    let (sl_hit, tp_hit, ptp_hit) = if pos_dir > 0 {
                        (l <= cur_sl + TIE_TOL, has_tp && h >= tp_px - TIE_TOL, has_ptp && !partial_taken && h >= ptp_px - TIE_TOL)
                    } else {
                        (h >= cur_sl - TIE_TOL, has_tp && l <= tp_px + TIE_TOL, has_ptp && !partial_taken && l <= ptp_px + TIE_TOL)
                    };
                    if sl_hit && (tp_hit || ptp_hit) {
                        if use_m1 && tf_minutes > 1 && m1_end[b] > m1_start[b] {
                            let (sf, mtp, mptp, samb) = check_m1(
                                pos_dir, cur_sl, has_tp, tp_px, has_ptp && !partial_taken, ptp_px,
                                m1_h, m1_l, m1_start[b] as usize, m1_end[b] as usize,
                            );
                            if samb { ambig_tot += 1; }
                            if mptp && !partial_taken {
                                let c_oz = hs_at_px(cm, hr, ptp_px) + scale_cost_px(cm, hcomm, ptp_px);
                                let qf = units_f * p.partial_tp_frac;
                                let qc = units_c * p.partial_tp_frac;
                                rpnl_f += (ptp_px - entry_px) * (pos_dir as f64) * qf - c_oz * qf;
                                rpnl_c += (ptp_px - entry_px) * (pos_dir as f64) * qc - c_oz * qc;
                                rem_frac -= p.partial_tp_frac;
                                partial_taken = true;
                                if p.be_on_partial != 0 {
                                    let bl = entry_px + (pos_dir as f64) * p.be_offset_r * sl_dist;
                                    if (pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl) { cur_sl = bl; sl_is_be = true; }
                                }
                            }
                            if sf { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = cur_sl; closed = true; }
                            else if mtp { exit_code = if partial_taken { EXIT_PARTIAL_AND_TARGET } else { EXIT_TARGET }; exit_px_f = tp_px; is_stop_like = false; closed = true; }
                        } else {
                            ambig_tot += 1;
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl;
                            closed = true;
                        }
                    } else if sl_hit {
                        exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                        exit_px_f = cur_sl;
                        closed = true;
                    } else {
                        if ptp_hit {
                            let c_oz = hs_at_px(cm, hr, ptp_px) + scale_cost_px(cm, hcomm, ptp_px);
                            let qf = units_f * p.partial_tp_frac;
                            let qc = units_c * p.partial_tp_frac;
                            rpnl_f += (ptp_px - entry_px) * (pos_dir as f64) * qf - c_oz * qf;
                            rpnl_c += (ptp_px - entry_px) * (pos_dir as f64) * qc - c_oz * qc;
                            rem_frac -= p.partial_tp_frac;
                            partial_taken = true;
                            if p.be_on_partial != 0 {
                                let bl = entry_px + (pos_dir as f64) * p.be_offset_r * sl_dist;
                                if (pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl) { cur_sl = bl; sl_is_be = true; }
                            }
                        }
                        if tp_hit {
                            exit_code = if partial_taken { EXIT_PARTIAL_AND_TARGET } else { EXIT_TARGET };
                            exit_px_f = tp_px; is_stop_like = false; closed = true;
                        }
                    }
                }
            }

            if !closed {
                if b == end_idx - 1 {
                    exit_code = EXIT_WINDOW_END; exit_px_f = c; closed = true;
                } else {
                    let mut ec = 0_i32;
                    if p.max_hold_bars > 0 && (b - entry_bar + 1) as i32 >= p.max_hold_bars { ec = EXIT_TIME; }
                    else if p.use_regime_exit != 0 && regime[b] != entry_regime { ec = EXIT_REGIME; }
                    else if p.use_signal_exit != 0 {
                        if pos_dir > 0 && sig_xl[b] != 0 { ec = EXIT_SIGNAL; }
                        else if pos_dir < 0 && sig_xs[b] != 0 { ec = EXIT_SIGNAL; }
                    }
                    if ec != 0 {
                        exit_bar_i = b + 1;
                        exit_code = ec;
                        exit_px_f = open[b + 1];
                        exit_hr = hour_utc[b + 1];
                        closed = true;
                    }
                }
            }

            if closed {
                let c_oz = hs_at_px(cm, exit_hr, exit_px_f) + scale_cost_px(cm, hcomm, exit_px_f) + if is_stop_like { scale_cost_px(cm, slip, exit_px_f) } else { 0.0 };
                let qf = units_f * rem_frac;
                let qc = units_c * rem_frac;
                rpnl_f += (exit_px_f - entry_px) * (pos_dir as f64) * qf - c_oz * qf;
                rpnl_c += (exit_px_f - entry_px) * (pos_dir as f64) * qc - c_oz * qc;
                let net_f = rpnl_f + swap_f;
                let net_c = rpnl_c + swap_c;
                let r_val = if init_risk_f > 0.0 { net_f / init_risk_f } else { 0.0 };
                let _ = exit_code;

                eq_f += net_f;
                eq_c = (eq_c + net_c).max(0.0);
                eq_r += r_val;
                sum_r2 += r_val * r_val;
                if eq_r > peak_r { peak_r = eq_r; }
                mdd_r = mdd_r.max(peak_r - eq_r);
                if eq_f > peak_f { peak_f = eq_f; }
                if peak_f > 0.0 { mdd_f = mdd_f.max((peak_f - eq_f) / peak_f); }
                if eq_c > peak_c { peak_c = eq_c; }
                if peak_c > 0.0 { mdd_c = mdd_c.max((peak_c - eq_c) / peak_c); }
                if r_val > 0.0 { n_w += 1; gwin += r_val; } else { n_l += 1; gloss += -r_val; }
                let yi = (year[exit_bar_i] - min_year) as isize;
                if yi >= 0 && (yi as usize) < ny { yr_r[yi as usize] += r_val; }
                n_tr += 1;
                in_pos = false;
                cooldown_until = exit_bar_i + 1 + (p.cooldown_bars as usize);
            } else {
                let (mut post_h, mut post_l) = (h, l);
                if non_mkt_fill_this_bar {
                    post_h = entry_px;
                    post_l = entry_px;
                    if let Some(fm) = fill_m {
                        for m in (fm + 1)..(m1_end[b] as usize) {
                            if m1_h[m] > post_h { post_h = m1_h[m]; }
                            if m1_l[m] < post_l { post_l = m1_l[m]; }
                        }
                    }
                }
                if pos_dir > 0 {
                    if post_h > best_fav { best_fav = post_h; }
                    let fr = (best_fav - entry_px) / sl_dist;
                    if has_be && fr >= p.be_trigger_r {
                        let bl = entry_px + p.be_offset_r * sl_dist;
                        if bl > cur_sl { cur_sl = bl; sl_is_be = true; }
                    }
                    if has_trail && fr >= p.trail_start_r && atr[b] > 0.0 {
                        let tl = best_fav - p.trail_mult * atr[b];
                        if tl > cur_sl { cur_sl = tl; sl_is_trail = true; }
                    }
                } else {
                    if post_l < best_fav { best_fav = post_l; }
                    let fr = (entry_px - best_fav) / sl_dist;
                    if has_be && fr >= p.be_trigger_r {
                        let bl = entry_px - p.be_offset_r * sl_dist;
                        if bl < cur_sl { cur_sl = bl; sl_is_be = true; }
                    }
                    if has_trail && fr >= p.trail_start_r && atr[b] > 0.0 {
                        let tl = best_fav + p.trail_mult * atr[b];
                        if tl < cur_sl { cur_sl = tl; sl_is_trail = true; }
                    }
                }
            }
        }
        last_day = did;
        last_close = c;
        b += 1;
    }

    let mut yrs30 = 0_i32;
    let mut worst_yr = if ny > 0 { yr_r[0] } else { 0.0 };
    for v in &yr_r[..ny] {
        if *v >= 30.0 { yrs30 += 1; }
        if *v < worst_yr { worst_yr = *v; }
    }

    RSummary {
        n_trades: n_tr,
        n_wins: n_w,
        n_losses: n_l,
        ambiguous_bars: ambig_tot,
        total_net_r: eq_r,
        gross_win_r: gwin,
        gross_loss_r: gloss,
        max_dd_r: mdd_r,
        max_dd_fixed_pct: mdd_f * 100.0,
        max_dd_comp_pct: mdd_c * 100.0,
        final_eq_fixed: eq_f,
        final_eq_comp: eq_c,
        sum_r_sq: sum_r2,
        years_ge_30r: yrs30,
        daily_sharpe: 0.0,
        worst_year_r: worst_yr,
        min_year_r_gt0: if worst_yr > 0.0 { 1.0 } else { 0.0 },
    }
}

#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn rust_batch_multi_sl_sweep(
    n_bars: i32,
    open_p: *const f64, high_p: *const f64, low_p: *const f64, close_p: *const f64,
    year_p: *const i32, dow_p: *const i8, hour_p: *const i8, day_p: *const i64,
    m1_s_p: *const i64, m1_e_p: *const i64, tf_minutes: i32,
    m1_h_p: *const f64, m1_l_p: *const f64, m1_len: i64, use_m1: i32,
    sig_dir_p: *const i8,
    sl_mat_p: *const f64, n_sl: i32,
    sig_xl_p: *const i8, sig_xs_p: *const i8,
    atr_p: *const f64, reg_p: *const i8,
    next_sig_p: *const i32,
    cm_p: *const RCostModel,
    params_p: *const RSimParams, n_exit: i32,
    start_idx: i32, end_idx: i32,
    min_year: i32, n_years: i32,
    out_sum_p: *mut RSummary,
    n_threads: i32,
) {
    let n = n_bars as usize;
    let open = slice::from_raw_parts(open_p, n);
    let high = slice::from_raw_parts(high_p, n);
    let low = slice::from_raw_parts(low_p, n);
    let close = slice::from_raw_parts(close_p, n);
    let year = slice::from_raw_parts(year_p, n);
    let dow = slice::from_raw_parts(dow_p, n);
    let hour = slice::from_raw_parts(hour_p, n);
    let day = slice::from_raw_parts(day_p, n);
    let m1_s = slice::from_raw_parts(m1_s_p, n);
    let m1_e = slice::from_raw_parts(m1_e_p, n);
    let m1_h: &[f64] = if use_m1 != 0 && !m1_h_p.is_null() { slice::from_raw_parts(m1_h_p, m1_len as usize) } else { &[] };
    let m1_l: &[f64] = if use_m1 != 0 && !m1_l_p.is_null() { slice::from_raw_parts(m1_l_p, m1_len as usize) } else { &[] };
    let sig_dir = slice::from_raw_parts(sig_dir_p, n);
    let sl_mat = slice::from_raw_parts(sl_mat_p, (n_sl as usize) * n);
    let sig_xl = slice::from_raw_parts(sig_xl_p, n);
    let sig_xs = slice::from_raw_parts(sig_xs_p, n);
    let atr = slice::from_raw_parts(atr_p, n);
    let reg = slice::from_raw_parts(reg_p, n);
    let next_sig: Option<&[i32]> = if !next_sig_p.is_null() { Some(slice::from_raw_parts(next_sig_p, n)) } else { None };
    let cm = *cm_p;
    let params = slice::from_raw_parts(params_p, n_exit as usize);
    let total = (n_sl as usize) * (n_exit as usize);
    let out_sum = slice::from_raw_parts_mut(out_sum_p, total);

    let nt = (n_threads.max(1) as usize).min(total.max(1));
    let chunk = (total + nt - 1) / nt;
    thread::scope(|s| {
        for (tid, out_chunk) in out_sum.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + local_i;
                    let si = idx / (n_exit as usize);
                    let ei = idx % (n_exit as usize);
                    *dst = sim_one(
                        open, high, low, close, year, dow, hour, day,
                        m1_s, m1_e, tf_minutes, m1_h, m1_l, use_m1 != 0,
                        sig_dir, &sl_mat[si * n..(si + 1) * n],
                        sig_xl, sig_xs, atr, reg, next_sig,
                        &cm, &params[ei], start_idx as usize, end_idx as usize,
                        min_year, n_years as usize,
                    );
                }
            });
        }
    });
}
