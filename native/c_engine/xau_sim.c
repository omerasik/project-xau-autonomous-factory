#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define TIE_TOL 1e-9

#define ORDER_MARKET 0
#define ORDER_LIMIT  1
#define ORDER_STOP   2

#define EXIT_STOP               1
#define EXIT_TARGET             2
#define EXIT_PARTIAL_AND_STOP   3
#define EXIT_PARTIAL_AND_TARGET 4
#define EXIT_TRAILING           5
#define EXIT_BREAKEVEN          6
#define EXIT_TIME               7
#define EXIT_SIGNAL             8
#define EXIT_REGIME             9
#define EXIT_WINDOW_END         11

typedef struct {
    double initial_capital;
    double risk_pct;
    double leverage;
    int32_t order_type;
    double order_offset_atr;
    double tp_r;
    double partial_tp_r;
    double partial_tp_frac;
    double be_trigger_r;
    double be_offset_r;
    int32_t be_on_partial;
    double trail_mult;
    double trail_start_r;
    int32_t max_hold_bars;
    int32_t use_signal_exit;
    int32_t use_regime_exit;
    int32_t cooldown_bars;
    int32_t allow_long;
    int32_t allow_short;
    int32_t latency_bars;
    double min_sl_dist;
} CSimParams;

typedef struct {
    double base_spread_usd;
    double rollover_spread_usd;
    double slippage_per_side_usd;
    double commission_rt_usd;
    double swap_annual_long;
    double swap_annual_short;
    double cost_multiplier;
    int32_t cost_in_bps;
} CCostModel;

typedef struct {
    int32_t direction;
    int32_t entry_bar;
    int32_t exit_bar;
    int32_t exit_reason;
    double entry_price;
    double exit_price;
    double initial_sl;
    double realized_r;
    double net_pnl_fixed;
    double cost_fixed;
    double swap_fixed;
    int32_t partial_taken;
    int32_t ambig;
    int32_t entry_regime;
} CTrade;

typedef struct {
    int32_t n_trades;
    int32_t n_wins;
    int32_t n_losses;
    int32_t ambiguous_bars;
    double total_net_r;
    double gross_win_r;
    double gross_loss_r;
    double max_dd_r;
    double max_dd_fixed_pct;
    double max_dd_comp_pct;
    double final_eq_fixed;
    double final_eq_comp;
    double sum_r_sq;
    int32_t years_ge_30r;
    double daily_sharpe;
    double worst_year_r;
    double min_year_r_gt0;
} CSummary;

static inline double scale_cost_px(const CCostModel* cm, double val, double px) {
    return cm->cost_in_bps ? (val * px * 1e-4) : val;
}

static inline double hs_at(const CCostModel* cm, int32_t hr) {
    double sp = (hr == 21 || hr == 22) ? cm->rollover_spread_usd : cm->base_spread_usd;
    return 0.5 * sp * cm->cost_multiplier;
}

static inline double hs_at_px(const CCostModel* cm, int32_t hr, double px) {
    return scale_cost_px(cm, hs_at(cm, hr), px);
}

static inline double swap_rate_daily(const CCostModel* cm, int32_t dir) {
    double ann = (dir > 0) ? cm->swap_annual_long : cm->swap_annual_short;
    double r = ann / 365.0;
    if (r < 0.0) r *= cm->cost_multiplier;
    return r;
}

static inline int32_t stop_reason(int32_t partial_taken, int32_t sl_is_trail, int32_t sl_is_be) {
    if (partial_taken) return EXIT_PARTIAL_AND_STOP;
    if (sl_is_trail) return EXIT_TRAILING;
    if (sl_is_be) return EXIT_BREAKEVEN;
    return EXIT_STOP;
}

static inline void check_m1_order(
    int32_t dir, double sl_px, int32_t has_tp, double tp_px, int32_t has_ptp, double ptp_px,
    const double* m1_h, const double* m1_l, int64_t m1_s, int64_t m1_e,
    int32_t* out_sl_first, int32_t* out_tp_hit, int32_t* out_ptp_first, int32_t* out_same_amb
) {
    int32_t ptp_first = 0;
    for (int64_t m = m1_s; m < m1_e; ++m) {
        double mh = m1_h[m];
        double ml = m1_l[m];
        int32_t s_hit, t_hit, p_hit;
        if (dir > 0) {
            s_hit = (ml <= sl_px + TIE_TOL);
            t_hit = has_tp && (mh >= tp_px - TIE_TOL);
            p_hit = has_ptp && (!ptp_first) && (mh >= ptp_px - TIE_TOL);
        } else {
            s_hit = (mh >= sl_px - TIE_TOL);
            t_hit = has_tp && (ml <= tp_px + TIE_TOL);
            p_hit = has_ptp && (!ptp_first) && (ml <= ptp_px + TIE_TOL);
        }
        if (s_hit && (t_hit || p_hit)) {
            *out_sl_first = 1; *out_tp_hit = 0; *out_ptp_first = ptp_first; *out_same_amb = 1;
            return;
        }
        if (s_hit) {
            *out_sl_first = 1; *out_tp_hit = 0; *out_ptp_first = ptp_first; *out_same_amb = 0;
            return;
        }
        if (t_hit) {
            *out_sl_first = 0; *out_tp_hit = 1; *out_ptp_first = ptp_first; *out_same_amb = 0;
            return;
        }
        if (p_hit) {
            ptp_first = 1;
        }
    }
    *out_sl_first = 0; *out_tp_hit = 0; *out_ptp_first = ptp_first; *out_same_amb = 0;
}

static inline int32_t find_m1_fill(
    int32_t want_low, double trig, double bar_open,
    const double* m1_h, const double* m1_l, int64_t m1_s, int64_t m1_e,
    double* out_fill_px, int64_t* out_fill_m
) {
    for (int64_t m = m1_s; m < m1_e; ++m) {
        int32_t hit = want_low ? (m1_l[m] <= trig + TIE_TOL) : (m1_h[m] >= trig - TIE_TOL);
        if (hit) {
            if (m == m1_s) {
                *out_fill_px = want_low ? ((bar_open < trig) ? bar_open : trig) : ((bar_open > trig) ? bar_open : trig);
            } else {
                *out_fill_px = trig;
            }
            *out_fill_m = m;
            return 1;
        }
    }
    return 0;
}

static void simulate_core(
    int32_t n_bars,
    const double* open, const double* high, const double* low, const double* close,
    const int32_t* year, const int8_t* dow, const int8_t* hour_utc, const int64_t* day_id,
    const int64_t* m1_start, const int64_t* m1_end, int32_t tf_minutes,
    const double* m1_high, const double* m1_low, int32_t use_m1,
    const int8_t* sig_dir, const double* sig_sl_dist,
    const int8_t* sig_exit_long, const int8_t* sig_exit_short,
    const double* atr, const int8_t* regime_id,
    const int32_t* next_sig_idx,   /* NULL ok; jump-table for exact zero-loss skipping when flat */
    const CCostModel* cm,
    const CSimParams* p,
    int32_t start_idx, int32_t end_idx,
    int32_t min_year, int32_t n_years,
    double* out_annual_r, int32_t* out_annual_trades,
    double* out_daily_ret_f, double* out_daily_ret_c, int64_t* out_daily_day_ids, int32_t* out_n_days,
    CTrade* out_trades, int32_t max_trades,
    CSummary* out_sum,
    int32_t track_daily_sharpe
) {
    const double init_cap = p->initial_capital;
    const double risk_pct = p->risk_pct;
    const double leverage = p->leverage;
    const double slip = cm->slippage_per_side_usd * cm->cost_multiplier;
    const double hcomm = 0.5 * cm->commission_rt_usd * cm->cost_multiplier;
    const double base_hs = 0.5 * cm->base_spread_usd * cm->cost_multiplier;
    const double swap_l = swap_rate_daily(cm, 1);
    const double swap_s = swap_rate_daily(cm, -1);
    const int32_t has_tp = (p->tp_r > 0.0);
    const int32_t has_ptp = (p->partial_tp_r > 0.0 && p->partial_tp_frac > 0.0 && p->partial_tp_frac < 1.0);
    const int32_t has_be = (p->be_trigger_r > 0.0);
    const int32_t has_trail = (p->trail_mult > 0.0);

    double eq_fixed = init_cap, eq_comp = init_cap;
    double peak_fixed = init_cap, peak_comp = init_cap;
    double max_dd_fixed = 0.0, max_dd_comp = 0.0;
    double eq_r = 0.0, peak_r = 0.0, max_dd_r = 0.0;
    double gross_win_r = 0.0, gross_loss_r = 0.0, sum_r_sq = 0.0;
    int32_t n_trades = 0, n_wins = 0, n_losses = 0, ambig_total = 0;

    if (out_annual_r && n_years > 0) {
        memset(out_annual_r, 0, (size_t)n_years * sizeof(double));
    }
    if (out_annual_trades && n_years > 0) {
        memset(out_annual_trades, 0, (size_t)n_years * sizeof(int32_t));
    }

    int32_t in_pos = 0, pos_dir = 0, entry_bar = -1, entry_regime = 0;
    double entry_px = 0.0, init_sl = 0.0, cur_sl = 0.0, sl_dist = 0.0;
    double tp_px = 0.0, ptp_px = 0.0;
    double units_f = 0.0, units_c = 0.0, rem_frac = 1.0;
    double init_risk_f = 0.0, real_pnl_f = 0.0, real_pnl_c = 0.0, real_cost_f = 0.0;
    double swap_f = 0.0, swap_c = 0.0, best_fav = 0.0;
    int32_t partial_taken = 0, sl_is_be = 0, sl_is_trail = 0, ambig_trade = 0;
    int32_t cooldown_until = start_idx;
    int64_t last_day = -1;
    double last_close = 0.0;

    /* Online daily Sharpe accumulator (Welford) when track_daily_sharpe=1 and no array passed */
    int32_t d_count = 0;
    double d_prev_f = init_cap, d_prev_c = init_cap;
    double d_mean = 0.0, d_m2 = 0.0;

    /* Local small annual accumulator when caller doesn't pass out_annual_r */
    double local_yr_r[64];
    int32_t use_local_yr = (out_annual_r == NULL && n_years > 0 && n_years <= 64);
    if (use_local_yr) memset(local_yr_r, 0, sizeof(local_yr_r));

    int32_t b = start_idx;
    while (b < end_idx) {
        /* Exact jump-table skip ONLY when flat and past cooldown and no daily tracking needed */
        if (!in_pos && next_sig_idx != NULL && !track_daily_sharpe && out_daily_ret_f == NULL && b >= cooldown_until) {
            int32_t sig_start = b - 1 - p->latency_bars;
            if (sig_start < start_idx) {
                int32_t sig_target = next_sig_idx[start_idx];
                if (sig_target < 0) break;
                int32_t jump_bar = sig_target + 1 + p->latency_bars;
                if (jump_bar >= end_idx) break;
                if (jump_bar > b) {
                    last_day = day_id[jump_bar - 1];
                    last_close = close[jump_bar - 1];
                    b = jump_bar;
                }
            } else if (sig_dir[sig_start] == 0) {
                int32_t sig_target = next_sig_idx[sig_start];
                if (sig_target < 0) break;
                int32_t jump_bar = sig_target + 1 + p->latency_bars;
                if (jump_bar >= end_idx) break;
                if (jump_bar > b) {
                    last_day = day_id[jump_bar - 1];
                    last_close = close[jump_bar - 1];
                    b = jump_bar;
                }
            }
        }

        double o = open[b], h = high[b], l = low[b], c = close[b];
        int32_t hr = hour_utc[b];
        int64_t did = day_id[b];
        int32_t non_mkt_fill_this_bar = 0;
        int64_t fill_m = -1;

        if (last_day != -1 && did != last_day) {
            if (track_daily_sharpe || out_daily_ret_f != NULL) {
                double mtm_f = eq_fixed, mtm_c = eq_comp;
                if (in_pos) {
                    mtm_f += real_pnl_f + swap_f + (last_close - entry_px) * (double)pos_dir * (units_f * rem_frac);
                    mtm_c += real_pnl_c + swap_c + (last_close - entry_px) * (double)pos_dir * (units_c * rem_frac);
                }
                if (mtm_c < 0.0) mtm_c = 0.0;
                double rf = (mtm_f - d_prev_f) / init_cap;
                double rc = (d_prev_c > 0.0) ? (mtm_c - d_prev_c) / d_prev_c : 0.0;
                if (out_daily_ret_f) out_daily_ret_f[d_count] = rf;
                if (out_daily_ret_c) out_daily_ret_c[d_count] = rc;
                if (out_daily_day_ids) out_daily_day_ids[d_count] = last_day;
                double delta = rf - d_mean;
                d_count++;
                d_mean += delta / (double)d_count;
                d_m2 += delta * (rf - d_mean);
                d_prev_f = mtm_f;
                d_prev_c = mtm_c;
            }
            if (in_pos && b > entry_bar) {
                double mult = (dow[b - 1] == 2) ? 3.0 : 1.0;
                double rate = (pos_dir > 0) ? swap_l : swap_s;
                swap_f += (units_f * rem_frac) * last_close * rate * mult;
                swap_c += (units_c * rem_frac) * last_close * rate * mult;
            }
        }

        if (!in_pos && b >= cooldown_until && eq_comp > 0.0) {
            int32_t sig_i = b - 1 - p->latency_bars;
            if (sig_i >= start_idx) {
                int8_t d_sig = sig_dir[sig_i];
                if ((d_sig > 0 && p->allow_long) || (d_sig < 0 && p->allow_short)) {
                    double sdist = sig_sl_dist[sig_i];
                    if (isfinite(sdist) && sdist > 0.0) {
                        int32_t filled = 0, is_lim = 0;
                        double fill_px = 0.0;
                        if (p->order_type == ORDER_MARKET) {
                            fill_px = o; filled = 1; is_lim = 0;
                        } else if (p->order_type == ORDER_LIMIT || p->order_type == ORDER_STOP) {
                            int32_t is_lim_ord = (p->order_type == ORDER_LIMIT);
                            double trig = is_lim_ord
                                ? (close[sig_i] - (double)d_sig * p->order_offset_atr * atr[sig_i])
                                : (close[sig_i] + (double)d_sig * p->order_offset_atr * atr[sig_i]);
                            int32_t want_low = (is_lim_ord && d_sig > 0) || (!is_lim_ord && d_sig < 0);
                            int32_t bar_hit = want_low ? (l <= trig + TIE_TOL) : (h >= trig - TIE_TOL);
                            if (bar_hit) {
                                if (use_m1 && tf_minutes > 1 && m1_end[b] > m1_start[b]) {
                                    if (find_m1_fill(want_low, trig, o, m1_high, m1_low, m1_start[b], m1_end[b], &fill_px, &fill_m)) {
                                        filled = 1; is_lim = is_lim_ord; non_mkt_fill_this_bar = 1;
                                    }
                                } else {
                                    fill_px = want_low ? ((o < trig) ? o : trig) : ((o > trig) ? o : trig);
                                    filled = 1; is_lim = is_lim_ord; non_mkt_fill_this_bar = 1; fill_m = -1;
                                }
                            }
                        }
                        if (filled) {
                            pos_dir = (int32_t)d_sig;
                            sl_dist = (sdist < p->min_sl_dist) ? p->min_sl_dist : sdist;
                            entry_bar = b;
                            entry_px = fill_px;
                            entry_regime = regime_id ? (int32_t)regime_id[sig_i] : 0;
                            init_sl = entry_px - (double)pos_dir * sl_dist;
                            cur_sl = init_sl;
                            tp_px = entry_px + (double)pos_dir * p->tp_r * sl_dist;
                            ptp_px = entry_px + (double)pos_dir * p->partial_tp_r * sl_dist;

                            double hs = hs_at_px(cm, hr, entry_px);
                            double entry_c_oz = hs + scale_cost_px(cm, hcomm, entry_px) + (is_lim ? 0.0 : scale_cost_px(cm, slip, entry_px));
                            double est_exit_c_oz = scale_cost_px(cm, base_hs, entry_px) + scale_cost_px(cm, hcomm, entry_px) + scale_cost_px(cm, slip, entry_px);
                            double risk_per_oz = sl_dist + entry_c_oz + est_exit_c_oz;

                            double max_oz_f = (init_cap * leverage) / entry_px;
                            units_f = (init_cap * risk_pct) / risk_per_oz;
                            if (units_f > max_oz_f) units_f = max_oz_f;
                            init_risk_f = units_f * risk_per_oz;

                            double max_oz_c = (eq_comp * leverage) / entry_px;
                            units_c = (risk_per_oz > 0.0) ? ((eq_comp * risk_pct) / risk_per_oz) : 0.0;
                            if (units_c > max_oz_c) units_c = max_oz_c;

                            rem_frac = 1.0;
                            real_pnl_f = -entry_c_oz * units_f;
                            real_pnl_c = -entry_c_oz * units_c;
                            real_cost_f = entry_c_oz * units_f;
                            swap_f = 0.0; swap_c = 0.0;
                            best_fav = entry_px;
                            partial_taken = 0; sl_is_be = 0; sl_is_trail = 0; ambig_trade = 0;
                            in_pos = 1;
                        }
                    }
                }
            }
        }

        if (in_pos) {
            int32_t closed = 0, exit_bar_i = b, exit_code = 0, is_stop_like = 1;
            double exit_px_f = 0.0;
            int32_t exit_hr = hr;

            if (b > entry_bar) {
                if (pos_dir > 0) {
                    if (o <= cur_sl + TIE_TOL) {
                        exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                        exit_px_f = o; is_stop_like = 1; closed = 1;
                    } else if (has_tp && o >= tp_px - TIE_TOL) {
                        exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET;
                        exit_px_f = o; is_stop_like = 0; closed = 1;
                    }
                } else {
                    if (o >= cur_sl - TIE_TOL) {
                        exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                        exit_px_f = o; is_stop_like = 1; closed = 1;
                    } else if (has_tp && o <= tp_px + TIE_TOL) {
                        exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET;
                        exit_px_f = o; is_stop_like = 0; closed = 1;
                    }
                }
            }

            if (!closed) {
                if (non_mkt_fill_this_bar) {
                    if (use_m1 && tf_minutes > 1 && fill_m >= 0) {
                        double mh_f = m1_high[fill_m], ml_f = m1_low[fill_m];
                        int32_t s_f, t_f, p_f;
                        if (pos_dir > 0) {
                            s_f = (ml_f <= cur_sl + TIE_TOL);
                            t_f = has_tp && (mh_f >= tp_px - TIE_TOL);
                            p_f = has_ptp && (!partial_taken) && (mh_f >= ptp_px - TIE_TOL);
                        } else {
                            s_f = (mh_f >= cur_sl - TIE_TOL);
                            t_f = has_tp && (ml_f <= tp_px + TIE_TOL);
                            p_f = has_ptp && (!partial_taken) && (ml_f <= ptp_px + TIE_TOL);
                        }
                        if (s_f) {
                            if (t_f || p_f) { ambig_total++; ambig_trade = 1; }
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl; is_stop_like = 1; closed = 1;
                        } else if ((fill_m + 1) < m1_end[b]) {
                            int32_t sl_first = 0, m1_tp = 0, m1_ptp = 0, same_amb = 0;
                            check_m1_order(
                                pos_dir, cur_sl, has_tp, tp_px, (has_ptp && !partial_taken), ptp_px,
                                m1_high, m1_low, fill_m + 1, m1_end[b],
                                &sl_first, &m1_tp, &m1_ptp, &same_amb
                            );
                            if (same_amb) { ambig_total++; ambig_trade = 1; }
                            if (m1_ptp && !partial_taken) {
                                double hs = hs_at_px(cm, hr, ptp_px);
                                double c_oz = hs + scale_cost_px(cm, hcomm, ptp_px);
                                double qf = units_f * p->partial_tp_frac;
                                double qc = units_c * p->partial_tp_frac;
                                real_pnl_f += (ptp_px - entry_px) * (double)pos_dir * qf - c_oz * qf;
                                real_pnl_c += (ptp_px - entry_px) * (double)pos_dir * qc - c_oz * qc;
                                real_cost_f += c_oz * qf;
                                rem_frac -= p->partial_tp_frac;
                                partial_taken = 1;
                                if (p->be_on_partial) {
                                    double be_lvl = entry_px + (double)pos_dir * p->be_offset_r * sl_dist;
                                    if ((pos_dir > 0 && be_lvl > cur_sl) || (pos_dir < 0 && be_lvl < cur_sl)) {
                                        cur_sl = be_lvl; sl_is_be = 1;
                                    }
                                }
                            }
                            if (sl_first) {
                                exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                                exit_px_f = cur_sl; is_stop_like = 1; closed = 1;
                            } else if (m1_tp) {
                                exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET;
                                exit_px_f = tp_px; is_stop_like = 0; closed = 1;
                            }
                        }
                    } else {
                        int32_t sl_hit_nm = (pos_dir > 0) ? (l <= cur_sl + TIE_TOL) : (h >= cur_sl - TIE_TOL);
                        if (sl_hit_nm) {
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl; is_stop_like = 1; closed = 1;
                        }
                    }
                } else {
                    int32_t sl_hit, tp_hit, ptp_hit;
                    if (pos_dir > 0) {
                        sl_hit = (l <= cur_sl + TIE_TOL);
                        tp_hit = has_tp && (h >= tp_px - TIE_TOL);
                        ptp_hit = has_ptp && (!partial_taken) && (h >= ptp_px - TIE_TOL);
                    } else {
                        sl_hit = (h >= cur_sl - TIE_TOL);
                        tp_hit = has_tp && (l <= tp_px + TIE_TOL);
                        ptp_hit = has_ptp && (!partial_taken) && (l <= ptp_px + TIE_TOL);
                    }

                    if (sl_hit && (tp_hit || ptp_hit)) {
                        if (use_m1 && tf_minutes > 1 && m1_end[b] > m1_start[b]) {
                            int32_t sl_first = 0, m1_tp = 0, m1_ptp = 0, same_amb = 0;
                            check_m1_order(
                                pos_dir, cur_sl, has_tp, tp_px, (has_ptp && !partial_taken), ptp_px,
                                m1_high, m1_low, m1_start[b], m1_end[b],
                                &sl_first, &m1_tp, &m1_ptp, &same_amb
                            );
                            if (same_amb) { ambig_total++; ambig_trade = 1; }
                            if (m1_ptp && !partial_taken) {
                                double hs = hs_at_px(cm, hr, ptp_px);
                                double c_oz = hs + scale_cost_px(cm, hcomm, ptp_px);
                                double qf = units_f * p->partial_tp_frac;
                                double qc = units_c * p->partial_tp_frac;
                                real_pnl_f += (ptp_px - entry_px) * (double)pos_dir * qf - c_oz * qf;
                                real_pnl_c += (ptp_px - entry_px) * (double)pos_dir * qc - c_oz * qc;
                                real_cost_f += c_oz * qf;
                                rem_frac -= p->partial_tp_frac;
                                partial_taken = 1;
                                if (p->be_on_partial) {
                                    double be_lvl = entry_px + (double)pos_dir * p->be_offset_r * sl_dist;
                                    if ((pos_dir > 0 && be_lvl > cur_sl) || (pos_dir < 0 && be_lvl < cur_sl)) {
                                        cur_sl = be_lvl; sl_is_be = 1;
                                    }
                                }
                            }
                            if (sl_first) {
                                exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                                exit_px_f = cur_sl; is_stop_like = 1; closed = 1;
                            } else if (m1_tp) {
                                exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET;
                                exit_px_f = tp_px; is_stop_like = 0; closed = 1;
                            }
                        } else {
                            ambig_total++; ambig_trade = 1;
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl; is_stop_like = 1; closed = 1;
                        }
                    } else if (sl_hit) {
                        exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                        exit_px_f = cur_sl; is_stop_like = 1; closed = 1;
                    } else {
                        if (ptp_hit) {
                            double hs = hs_at_px(cm, hr, ptp_px);
                            double c_oz = hs + scale_cost_px(cm, hcomm, ptp_px);
                            double qf = units_f * p->partial_tp_frac;
                            double qc = units_c * p->partial_tp_frac;
                            real_pnl_f += (ptp_px - entry_px) * (double)pos_dir * qf - c_oz * qf;
                            real_pnl_c += (ptp_px - entry_px) * (double)pos_dir * qc - c_oz * qc;
                            real_cost_f += c_oz * qf;
                            rem_frac -= p->partial_tp_frac;
                            partial_taken = 1;
                            if (p->be_on_partial) {
                                double be_lvl = entry_px + (double)pos_dir * p->be_offset_r * sl_dist;
                                if ((pos_dir > 0 && be_lvl > cur_sl) || (pos_dir < 0 && be_lvl < cur_sl)) {
                                    cur_sl = be_lvl; sl_is_be = 1;
                                }
                            }
                        }
                        if (tp_hit) {
                            exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET;
                            exit_px_f = tp_px; is_stop_like = 0; closed = 1;
                        }
                    }
                }
            }

            if (!closed) {
                if (b == end_idx - 1) {
                    exit_code = EXIT_WINDOW_END; exit_px_f = c; is_stop_like = 1; closed = 1;
                } else {
                    int32_t ecode = 0;
                    if (p->max_hold_bars > 0 && (b - entry_bar + 1) >= p->max_hold_bars) ecode = EXIT_TIME;
                    else if (p->use_regime_exit && regime_id && (int32_t)regime_id[b] != entry_regime) ecode = EXIT_REGIME;
                    else if (p->use_signal_exit) {
                        if (pos_dir > 0 && sig_exit_long && sig_exit_long[b]) ecode = EXIT_SIGNAL;
                        else if (pos_dir < 0 && sig_exit_short && sig_exit_short[b]) ecode = EXIT_SIGNAL;
                    }
                    if (ecode != 0) {
                        exit_bar_i = b + 1;
                        exit_code = ecode;
                        exit_px_f = open[b + 1];
                        exit_hr = hour_utc[b + 1];
                        is_stop_like = 1;
                        closed = 1;
                    }
                }
            }

            if (closed) {
                double hs = hs_at_px(cm, exit_hr, exit_px_f);
                double c_oz = hs + scale_cost_px(cm, hcomm, exit_px_f) + (is_stop_like ? scale_cost_px(cm, slip, exit_px_f) : 0.0);
                double qf = units_f * rem_frac;
                double qc = units_c * rem_frac;
                real_pnl_f += (exit_px_f - entry_px) * (double)pos_dir * qf - c_oz * qf;
                real_pnl_c += (exit_px_f - entry_px) * (double)pos_dir * qc - c_oz * qc;
                real_cost_f += c_oz * qf;

                double net_f = real_pnl_f + swap_f;
                double net_c = real_pnl_c + swap_c;
                double r_val = (init_risk_f > 0.0) ? (net_f / init_risk_f) : 0.0;

                eq_fixed += net_f;
                eq_comp += net_c;
                if (eq_comp < 0.0) eq_comp = 0.0;

                eq_r += r_val;
                sum_r_sq += r_val * r_val;
                if (eq_r > peak_r) peak_r = eq_r;
                double dd_r = peak_r - eq_r;
                if (dd_r > max_dd_r) max_dd_r = dd_r;

                if (eq_fixed > peak_fixed) peak_fixed = eq_fixed;
                if (peak_fixed > 0.0) {
                    double ddf = (peak_fixed - eq_fixed) / peak_fixed;
                    if (ddf > max_dd_fixed) max_dd_fixed = ddf;
                }
                if (eq_comp > peak_comp) peak_comp = eq_comp;
                if (peak_comp > 0.0) {
                    double ddc = (peak_comp - eq_comp) / peak_comp;
                    if (ddc > max_dd_comp) max_dd_comp = ddc;
                }

                if (r_val > 0.0) { n_wins++; gross_win_r += r_val; }
                else { n_losses++; gross_loss_r += -r_val; }

                int32_t yi = year[exit_bar_i] - min_year;
                if (yi >= 0 && yi < n_years) {
                    if (out_annual_r) out_annual_r[yi] += r_val;
                    else if (use_local_yr) local_yr_r[yi] += r_val;
                    if (out_annual_trades) out_annual_trades[yi]++;
                }

                if (out_trades && n_trades < max_trades) {
                    CTrade* tr = &out_trades[n_trades];
                    tr->direction = pos_dir;
                    tr->entry_bar = entry_bar;
                    tr->exit_bar = exit_bar_i;
                    tr->exit_reason = exit_code;
                    tr->entry_price = entry_px;
                    tr->exit_price = exit_px_f;
                    tr->initial_sl = init_sl;
                    tr->realized_r = r_val;
                    tr->net_pnl_fixed = net_f;
                    tr->cost_fixed = real_cost_f;
                    tr->swap_fixed = swap_f;
                    tr->partial_taken = partial_taken;
                    tr->ambig = ambig_trade;
                    tr->entry_regime = entry_regime;
                }
                n_trades++;
                in_pos = 0;
                cooldown_until = exit_bar_i + 1 + p->cooldown_bars;
                /* If end-of-bar exit executed on b+1 open, advance last_day cleanly on next step */
                if (exit_bar_i > b) {
                    /* Note: exact engine loop evaluates b+1 after trade closes on b+1 open, so last_day stays b */
                }
            } else {
                /* Trailing stop & break-even strictly after bar close */
                double post_h = h, post_l = l;
                if (non_mkt_fill_this_bar) {
                    post_h = entry_px;
                    post_l = entry_px;
                    if (use_m1 && tf_minutes > 1 && fill_m >= 0) {
                        for (int64_t m = fill_m + 1; m < m1_end[b]; ++m) {
                            if (m1_high[m] > post_h) post_h = m1_high[m];
                            if (m1_low[m] < post_l) post_l = m1_low[m];
                        }
                    }
                }
                if (pos_dir > 0) {
                    if (post_h > best_fav) best_fav = post_h;
                    double fav_r = (best_fav - entry_px) / sl_dist;
                    if (has_be && fav_r >= p->be_trigger_r) {
                        double be_lvl = entry_px + p->be_offset_r * sl_dist;
                        if (be_lvl > cur_sl) { cur_sl = be_lvl; sl_is_be = 1; }
                    }
                    if (has_trail && fav_r >= p->trail_start_r) {
                        double ts = atr[b];
                        if (ts > 0.0) {
                            double t_lvl = best_fav - p->trail_mult * ts;
                            if (t_lvl > cur_sl) { cur_sl = t_lvl; sl_is_trail = 1; }
                        }
                    }
                } else {
                    if (post_l < best_fav) best_fav = post_l;
                    double fav_r = (entry_px - best_fav) / sl_dist;
                    if (has_be && fav_r >= p->be_trigger_r) {
                        double be_lvl = entry_px - p->be_offset_r * sl_dist;
                        if (be_lvl < cur_sl) { cur_sl = be_lvl; sl_is_be = 1; }
                    }
                    if (has_trail && fav_r >= p->trail_start_r) {
                        double ts = atr[b];
                        if (ts > 0.0) {
                            double t_lvl = best_fav + p->trail_mult * ts;
                            if (t_lvl < cur_sl) { cur_sl = t_lvl; sl_is_trail = 1; }
                        }
                    }
                }
            }
        }

        last_day = did;
        last_close = c;
        b++;
    }

    if (last_day != -1 && (track_daily_sharpe || out_daily_ret_f != NULL)) {
        double rf = (eq_fixed - d_prev_f) / init_cap;
        double rc = (d_prev_c > 0.0) ? (eq_comp - d_prev_c) / d_prev_c : 0.0;
        if (out_daily_ret_f) out_daily_ret_f[d_count] = rf;
        if (out_daily_ret_c) out_daily_ret_c[d_count] = rc;
        if (out_daily_day_ids) out_daily_day_ids[d_count] = last_day;
        double delta = rf - d_mean;
        d_count++;
        d_mean += delta / (double)d_count;
        d_m2 += delta * (rf - d_mean);
    }
    if (out_n_days) *out_n_days = d_count;

    int32_t yrs_30 = 0;
    double worst_yr = 0.0;
    const double* yr_ptr = out_annual_r ? out_annual_r : (use_local_yr ? local_yr_r : NULL);
    if (yr_ptr && n_years > 0) {
        worst_yr = yr_ptr[0];
        for (int32_t i = 0; i < n_years; ++i) {
            if (yr_ptr[i] >= 30.0) yrs_30++;
            if (yr_ptr[i] < worst_yr) worst_yr = yr_ptr[i];
        }
    }

    double d_sharpe = 0.0;
    if (d_count > 10) {
        double var = d_m2 / (double)d_count;
        if (var > 1e-24) d_sharpe = (d_mean / sqrt(var)) * sqrt(252.0);
    }

    out_sum->n_trades = n_trades;
    out_sum->n_wins = n_wins;
    out_sum->n_losses = n_losses;
    out_sum->ambiguous_bars = ambig_total;
    out_sum->total_net_r = eq_r;
    out_sum->gross_win_r = gross_win_r;
    out_sum->gross_loss_r = gross_loss_r;
    out_sum->max_dd_r = max_dd_r;
    out_sum->max_dd_fixed_pct = max_dd_fixed * 100.0;
    out_sum->max_dd_comp_pct = max_dd_comp * 100.0;
    out_sum->final_eq_fixed = eq_fixed;
    out_sum->final_eq_comp = eq_comp;
    out_sum->sum_r_sq = sum_r_sq;
    out_sum->years_ge_30r = yrs_30;
    out_sum->daily_sharpe = d_sharpe;
    out_sum->worst_year_r = worst_yr;
    out_sum->min_year_r_gt0 = (worst_yr > 0.0) ? 1.0 : 0.0;
}

void simulate_single_exact(
    int32_t n_bars,
    const double* open, const double* high, const double* low, const double* close,
    const int32_t* year, const int8_t* dow, const int8_t* hour_utc, const int64_t* day_id,
    const int64_t* m1_start, const int64_t* m1_end, int32_t tf_minutes,
    const double* m1_high, const double* m1_low, int32_t use_m1,
    const int8_t* sig_dir, const double* sig_sl_dist,
    const int8_t* sig_exit_long, const int8_t* sig_exit_short,
    const double* atr, const int8_t* regime_id,
    const CCostModel* cm,
    const CSimParams* p,
    int32_t start_idx, int32_t end_idx,
    int32_t min_year, int32_t n_years,
    double* out_annual_r, int32_t* out_annual_trades,
    double* out_daily_ret_f, double* out_daily_ret_c, int64_t* out_daily_day_ids, int32_t* out_n_days,
    CTrade* out_trades, int32_t max_trades,
    CSummary* out_sum
) {
    simulate_core(
        n_bars, open, high, low, close, year, dow, hour_utc, day_id,
        m1_start, m1_end, tf_minutes, m1_high, m1_low, use_m1,
        sig_dir, sig_sl_dist, sig_exit_long, sig_exit_short, atr, regime_id,
        NULL, cm, p, start_idx, end_idx, min_year, n_years,
        out_annual_r, out_annual_trades,
        out_daily_ret_f, out_daily_ret_c, out_daily_day_ids, out_n_days,
        out_trades, max_trades, out_sum, 1
    );
}

void simulate_batch_sweep(
    int32_t n_bars,
    const double* open, const double* high, const double* low, const double* close,
    const int32_t* year, const int8_t* dow, const int8_t* hour_utc, const int64_t* day_id,
    const int64_t* m1_start, const int64_t* m1_end, int32_t tf_minutes,
    const double* m1_high, const double* m1_low, int32_t use_m1,
    const int8_t* sig_dir, const double* sig_sl_dist,
    const int8_t* sig_exit_long, const int8_t* sig_exit_short,
    const double* atr, const int8_t* regime_id,
    const int32_t* next_sig_idx,
    const CCostModel* cm,
    const CSimParams* params_arr,
    int32_t n_configs,
    int32_t start_idx, int32_t end_idx,
    int32_t min_year, int32_t n_years,
    CSummary* out_summaries,
    double* out_annual_r_mat, /* optional: n_configs * n_years */
    int32_t track_daily_sharpe
) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t k = 0; k < n_configs; ++k) {
        double* yr_out = out_annual_r_mat ? (out_annual_r_mat + (int64_t)k * n_years) : NULL;
        simulate_core(
            n_bars, open, high, low, close, year, dow, hour_utc, day_id,
            m1_start, m1_end, tf_minutes, m1_high, m1_low, use_m1,
            sig_dir, sig_sl_dist, sig_exit_long, sig_exit_short, atr, regime_id,
            next_sig_idx, cm, &params_arr[k], start_idx, end_idx, min_year, n_years,
            yr_out, NULL, NULL, NULL, NULL, NULL, NULL, 0,
            &out_summaries[k], track_daily_sharpe
        );
    }
}

void build_next_sig_idx(const int8_t* sig_dir, int32_t n_bars, int32_t start_idx, int32_t end_idx, int32_t* out_next) {
    int32_t last = -1;
    for (int32_t i = end_idx - 1; i >= start_idx; --i) {
        if (sig_dir[i] != 0) last = i;
        out_next[i] = last;
    }
}

void simulate_batch_multi_sl_sweep(
    int32_t n_bars,
    const double* open, const double* high, const double* low, const double* close,
    const int32_t* year, const int8_t* dow, const int8_t* hour_utc, const int64_t* day_id,
    const int64_t* m1_start, const int64_t* m1_end, int32_t tf_minutes,
    const double* m1_high, const double* m1_low, int32_t use_m1,
    const int8_t* sig_dir,
    const double* sl_mat,          /* n_sl * n_bars */
    int32_t n_sl,
    const int8_t* sig_exit_long, const int8_t* sig_exit_short,
    const double* atr, const int8_t* regime_id,
    const int32_t* next_sig_idx,
    const CCostModel* cm,
    const CSimParams* params_arr,  /* n_exit */
    int32_t n_exit,
    int32_t start_idx, int32_t end_idx,
    int32_t min_year, int32_t n_years,
    CSummary* out_summaries,       /* n_sl * n_exit */
    double* out_annual_r_mat,      /* optional: n_sl * n_exit * n_years */
    int32_t track_daily_sharpe
) {
    const int64_t total = (int64_t)n_sl * (int64_t)n_exit;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int64_t idx = 0; idx < total; ++idx) {
        int32_t si = (int32_t)(idx / n_exit);
        int32_t ei = (int32_t)(idx % n_exit);
        double* yr_out = out_annual_r_mat ? (out_annual_r_mat + idx * n_years) : NULL;
        simulate_core(
            n_bars, open, high, low, close, year, dow, hour_utc, day_id,
            m1_start, m1_end, tf_minutes, m1_high, m1_low, use_m1,
            sig_dir, sl_mat + (int64_t)si * n_bars,
            sig_exit_long, sig_exit_short, atr, regime_id,
            next_sig_idx, cm, &params_arr[ei], start_idx, end_idx, min_year, n_years,
            yr_out, NULL, NULL, NULL, NULL, NULL, NULL, 0,
            &out_summaries[idx], track_daily_sharpe
        );
    }
}

/* -------------------------------------------------------------------------
 * Cache-hot 64-byte AoS CompactBar micro-sweep kernel (1 cache line / bar!)
 * Identical trade math, tie-tolerance, gaps, swaps, and M1 tie-breaking.
 * ------------------------------------------------------------------------- */
typedef struct {
    double open;
    double high;
    double low;
    double close;
    double atr;
    int64_t day_id;
    int32_t m1_start;
    int32_t m1_end;
    int16_t year;
    int8_t dow;
    int8_t hour_utc;
    int8_t regime_id;
    int8_t sig_xl;
    int8_t sig_xs;
    int8_t pad;
} CompactBar;

void pack_compact_bars(
    int32_t n_bars,
    const double* open, const double* high, const double* low, const double* close,
    const double* atr, const int64_t* day_id,
    const int64_t* m1_start, const int64_t* m1_end,
    const int32_t* year, const int8_t* dow, const int8_t* hour_utc,
    const int8_t* regime_id, const int8_t* sig_xl, const int8_t* sig_xs,
    CompactBar* out_cb
) {
    for (int32_t i = 0; i < n_bars; ++i) {
        CompactBar* b = &out_cb[i];
        b->open = open[i];
        b->high = high[i];
        b->low = low[i];
        b->close = close[i];
        b->atr = atr ? atr[i] : (high[i] - low[i]);
        b->day_id = day_id[i];
        b->m1_start = (int32_t)m1_start[i];
        b->m1_end = (int32_t)m1_end[i];
        b->year = (int16_t)year[i];
        b->dow = dow[i];
        b->hour_utc = hour_utc[i];
        b->regime_id = regime_id ? regime_id[i] : 0;
        b->sig_xl = sig_xl ? sig_xl[i] : 0;
        b->sig_xs = sig_xs ? sig_xs[i] : 0;
        b->pad = 0;
    }
}

static inline void simulate_compact_core(
    const CompactBar* __restrict__ cb,
    int32_t tf_minutes,
    const double* __restrict__ m1_high,
    const double* __restrict__ m1_low,
    int32_t use_m1,
    const int8_t* __restrict__ sig_dir,
    const double* __restrict__ sig_sl_dist,
    const int32_t* __restrict__ next_sig_idx,
    const CCostModel* __restrict__ cm,
    const CSimParams* __restrict__ p,
    int32_t start_idx, int32_t end_idx,
    int32_t min_year, int32_t n_years,
    double* __restrict__ out_annual_r,
    CSummary* __restrict__ out_sum
) {
    const double init_cap = p->initial_capital;
    const double risk_pct = p->risk_pct;
    const double leverage = p->leverage;
    const double slip = cm->slippage_per_side_usd * cm->cost_multiplier;
    const double hcomm = 0.5 * cm->commission_rt_usd * cm->cost_multiplier;
    const double base_hs = 0.5 * cm->base_spread_usd * cm->cost_multiplier;
    const double swap_l = swap_rate_daily(cm, 1);
    const double swap_s = swap_rate_daily(cm, -1);
    const int32_t has_tp = (p->tp_r > 0.0);
    const int32_t has_ptp = (p->partial_tp_r > 0.0 && p->partial_tp_frac > 0.0 && p->partial_tp_frac < 1.0);
    const int32_t has_be = (p->be_trigger_r > 0.0);
    const int32_t has_trail = (p->trail_mult > 0.0);
    const int32_t lat = 1 + p->latency_bars;

    double eq_fixed = init_cap, eq_comp = init_cap;
    double peak_fixed = init_cap, peak_comp = init_cap;
    double max_dd_fixed = 0.0, max_dd_comp = 0.0;
    double eq_r = 0.0, peak_r = 0.0, max_dd_r = 0.0;
    double gross_win_r = 0.0, gross_loss_r = 0.0, sum_r_sq = 0.0;
    int32_t n_trades = 0, n_wins = 0, n_losses = 0, ambig_total = 0;

    double local_yr_r[64];
    int32_t ny = (n_years > 64) ? 64 : n_years;
    if (out_annual_r && n_years > 0) memset(out_annual_r, 0, (size_t)n_years * sizeof(double));
    else memset(local_yr_r, 0, sizeof(local_yr_r));

    int32_t in_pos = 0, pos_dir = 0, entry_bar = -1, entry_regime = 0;
    double entry_px = 0.0, init_sl = 0.0, cur_sl = 0.0, sl_dist = 0.0;
    double tp_px = 0.0, ptp_px = 0.0;
    double units_f = 0.0, units_c = 0.0, rem_frac = 1.0;
    double init_risk_f = 0.0, real_pnl_f = 0.0, real_pnl_c = 0.0;
    double swap_f = 0.0, swap_c = 0.0, best_fav = 0.0;
    int32_t partial_taken = 0, sl_is_be = 0, sl_is_trail = 0;
    int32_t cooldown_until = start_idx;
    int64_t last_day = -1;
    double last_close = 0.0;

    int32_t b = start_idx;
    while (b < end_idx) {
        if (!in_pos && next_sig_idx != NULL && b >= cooldown_until) {
            int32_t sig_start = b - lat;
            if (sig_start < start_idx) {
                int32_t tgt = next_sig_idx[start_idx];
                if (tgt < 0) break;
                int32_t jmp = tgt + lat;
                if (jmp >= end_idx) break;
                if (jmp > b) {
                    last_day = cb[jmp - 1].day_id;
                    last_close = cb[jmp - 1].close;
                    b = jmp;
                }
            } else if (sig_dir[sig_start] == 0) {
                int32_t tgt = next_sig_idx[sig_start];
                if (tgt < 0) break;
                int32_t jmp = tgt + lat;
                if (jmp >= end_idx) break;
                if (jmp > b) {
                    last_day = cb[jmp - 1].day_id;
                    last_close = cb[jmp - 1].close;
                    b = jmp;
                }
            }
        }

        const CompactBar bar = cb[b];
        int32_t non_mkt_fill_this_bar = 0;
        int64_t fill_m = -1;
        if (last_day != -1 && bar.day_id != last_day && in_pos && b > entry_bar) {
            double mult = (cb[b - 1].dow == 2) ? 3.0 : 1.0;
            double rate = (pos_dir > 0) ? swap_l : swap_s;
            swap_f += (units_f * rem_frac) * last_close * rate * mult;
            swap_c += (units_c * rem_frac) * last_close * rate * mult;
        }

        if (!in_pos && b >= cooldown_until && eq_comp > 0.0) {
            int32_t sig_i = b - lat;
            if (sig_i >= start_idx) {
                int8_t d_sig = sig_dir[sig_i];
                if ((d_sig > 0 && p->allow_long) || (d_sig < 0 && p->allow_short)) {
                    double sdist = sig_sl_dist[sig_i];
                    if (isfinite(sdist) && sdist > 0.0) {
                        int32_t filled = 0, is_lim = 0;
                        double fill_px = 0.0;
                        if (p->order_type == ORDER_MARKET) {
                            fill_px = bar.open; filled = 1; is_lim = 0;
                        } else if (p->order_type == ORDER_LIMIT || p->order_type == ORDER_STOP) {
                            int32_t is_lim_ord = (p->order_type == ORDER_LIMIT);
                            double trig = is_lim_ord
                                ? (cb[sig_i].close - (double)d_sig * p->order_offset_atr * cb[sig_i].atr)
                                : (cb[sig_i].close + (double)d_sig * p->order_offset_atr * cb[sig_i].atr);
                            int32_t want_low = (is_lim_ord && d_sig > 0) || (!is_lim_ord && d_sig < 0);
                            int32_t bar_hit = want_low ? (bar.low <= trig + TIE_TOL) : (bar.high >= trig - TIE_TOL);
                            if (bar_hit) {
                                if (use_m1 && tf_minutes > 1 && bar.m1_end > bar.m1_start) {
                                    if (find_m1_fill(want_low, trig, bar.open, m1_high, m1_low, (int64_t)bar.m1_start, (int64_t)bar.m1_end, &fill_px, &fill_m)) {
                                        filled = 1; is_lim = is_lim_ord; non_mkt_fill_this_bar = 1;
                                    }
                                } else {
                                    fill_px = want_low ? ((bar.open < trig) ? bar.open : trig) : ((bar.open > trig) ? bar.open : trig);
                                    filled = 1; is_lim = is_lim_ord; non_mkt_fill_this_bar = 1; fill_m = -1;
                                }
                            }
                        }
                        if (filled) {
                            pos_dir = (int32_t)d_sig;
                            sl_dist = (sdist < p->min_sl_dist) ? p->min_sl_dist : sdist;
                            entry_bar = b;
                            entry_px = fill_px;
                            entry_regime = (int32_t)cb[sig_i].regime_id;
                            init_sl = entry_px - (double)pos_dir * sl_dist;
                            cur_sl = init_sl;
                            tp_px = entry_px + (double)pos_dir * p->tp_r * sl_dist;
                            ptp_px = entry_px + (double)pos_dir * p->partial_tp_r * sl_dist;

                            double hs = hs_at_px(cm, (int32_t)bar.hour_utc, entry_px);
                            double ec = hs + scale_cost_px(cm, hcomm, entry_px) + (is_lim ? 0.0 : scale_cost_px(cm, slip, entry_px));
                            double risk_oz = sl_dist + ec + scale_cost_px(cm, base_hs + hcomm + slip, entry_px);
                            double max_f = (init_cap * leverage) / entry_px;
                            units_f = (init_cap * risk_pct) / risk_oz;
                            if (units_f > max_f) units_f = max_f;
                            init_risk_f = units_f * risk_oz;
                            double max_c = (eq_comp * leverage) / entry_px;
                            units_c = (risk_oz > 0.0) ? ((eq_comp * risk_pct) / risk_oz) : 0.0;
                            if (units_c > max_c) units_c = max_c;

                            rem_frac = 1.0;
                            real_pnl_f = -ec * units_f;
                            real_pnl_c = -ec * units_c;
                            swap_f = 0.0; swap_c = 0.0;
                            best_fav = entry_px;
                            partial_taken = 0; sl_is_be = 0; sl_is_trail = 0;
                            in_pos = 1;
                        }
                    }
                }
            }
        }

        if (in_pos) {
            int32_t closed = 0, exit_bar_i = b, exit_code = 0, is_stop_like = 1;
            double exit_px_f = 0.0;
            int32_t exit_hr = (int32_t)bar.hour_utc;

            if (b > entry_bar) {
                if (pos_dir > 0) {
                    if (bar.open <= cur_sl + TIE_TOL) { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = bar.open; closed = 1; }
                    else if (has_tp && bar.open >= tp_px - TIE_TOL) { exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET; exit_px_f = bar.open; is_stop_like = 0; closed = 1; }
                } else {
                    if (bar.open >= cur_sl - TIE_TOL) { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = bar.open; closed = 1; }
                    else if (has_tp && bar.open <= tp_px + TIE_TOL) { exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET; exit_px_f = bar.open; is_stop_like = 0; closed = 1; }
                }
            }

            if (!closed) {
                if (non_mkt_fill_this_bar) {
                    if (use_m1 && tf_minutes > 1 && fill_m >= 0) {
                        double mh_f = m1_high[fill_m], ml_f = m1_low[fill_m];
                        int32_t s_f, t_f, p_f;
                        if (pos_dir > 0) {
                            s_f = (ml_f <= cur_sl + TIE_TOL);
                            t_f = has_tp && (mh_f >= tp_px - TIE_TOL);
                            p_f = has_ptp && (!partial_taken) && (mh_f >= ptp_px - TIE_TOL);
                        } else {
                            s_f = (mh_f >= cur_sl - TIE_TOL);
                            t_f = has_tp && (ml_f <= tp_px + TIE_TOL);
                            p_f = has_ptp && (!partial_taken) && (ml_f <= ptp_px + TIE_TOL);
                        }
                        if (s_f) {
                            if (t_f || p_f) ambig_total++;
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl; closed = 1;
                        } else if ((fill_m + 1) < (int64_t)bar.m1_end) {
                            int32_t sf = 0, mtp = 0, mptp = 0, samb = 0;
                            check_m1_order(pos_dir, cur_sl, has_tp, tp_px, (has_ptp && !partial_taken), ptp_px,
                                           m1_high, m1_low, fill_m + 1, (int64_t)bar.m1_end,
                                           &sf, &mtp, &mptp, &samb);
                            if (samb) ambig_total++;
                            if (mptp && !partial_taken) {
                                double c_oz = hs_at_px(cm, exit_hr, ptp_px) + scale_cost_px(cm, hcomm, ptp_px);
                                double qf = units_f * p->partial_tp_frac;
                                double qc = units_c * p->partial_tp_frac;
                                real_pnl_f += (ptp_px - entry_px) * (double)pos_dir * qf - c_oz * qf;
                                real_pnl_c += (ptp_px - entry_px) * (double)pos_dir * qc - c_oz * qc;
                                rem_frac -= p->partial_tp_frac;
                                partial_taken = 1;
                                if (p->be_on_partial) {
                                    double bl = entry_px + (double)pos_dir * p->be_offset_r * sl_dist;
                                    if ((pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl)) { cur_sl = bl; sl_is_be = 1; }
                                }
                            }
                            if (sf) { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = cur_sl; closed = 1; }
                            else if (mtp) { exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET; exit_px_f = tp_px; is_stop_like = 0; closed = 1; }
                        }
                    } else {
                        int32_t sl_hit_nm = (pos_dir > 0) ? (bar.low <= cur_sl + TIE_TOL) : (bar.high >= cur_sl - TIE_TOL);
                        if (sl_hit_nm) { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = cur_sl; closed = 1; }
                    }
                } else {
                    int32_t sl_hit, tp_hit, ptp_hit;
                    if (pos_dir > 0) {
                        sl_hit = (bar.low <= cur_sl + TIE_TOL);
                        tp_hit = has_tp && (bar.high >= tp_px - TIE_TOL);
                        ptp_hit = has_ptp && (!partial_taken) && (bar.high >= ptp_px - TIE_TOL);
                    } else {
                        sl_hit = (bar.high >= cur_sl - TIE_TOL);
                        tp_hit = has_tp && (bar.low <= tp_px + TIE_TOL);
                        ptp_hit = has_ptp && (!partial_taken) && (bar.low <= ptp_px + TIE_TOL);
                    }
                    if (sl_hit && (tp_hit || ptp_hit)) {
                        if (use_m1 && tf_minutes > 1 && bar.m1_end > bar.m1_start) {
                            int32_t sf = 0, mtp = 0, mptp = 0, samb = 0;
                            check_m1_order(pos_dir, cur_sl, has_tp, tp_px, (has_ptp && !partial_taken), ptp_px,
                                           m1_high, m1_low, (int64_t)bar.m1_start, (int64_t)bar.m1_end,
                                           &sf, &mtp, &mptp, &samb);
                            if (samb) ambig_total++;
                            if (mptp && !partial_taken) {
                                double c_oz = hs_at_px(cm, exit_hr, ptp_px) + scale_cost_px(cm, hcomm, ptp_px);
                                double qf = units_f * p->partial_tp_frac;
                                double qc = units_c * p->partial_tp_frac;
                                real_pnl_f += (ptp_px - entry_px) * (double)pos_dir * qf - c_oz * qf;
                                real_pnl_c += (ptp_px - entry_px) * (double)pos_dir * qc - c_oz * qc;
                                rem_frac -= p->partial_tp_frac;
                                partial_taken = 1;
                                if (p->be_on_partial) {
                                    double bl = entry_px + (double)pos_dir * p->be_offset_r * sl_dist;
                                    if ((pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl)) { cur_sl = bl; sl_is_be = 1; }
                                }
                            }
                            if (sf) { exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be); exit_px_f = cur_sl; closed = 1; }
                            else if (mtp) { exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET; exit_px_f = tp_px; is_stop_like = 0; closed = 1; }
                        } else {
                            ambig_total++;
                            exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                            exit_px_f = cur_sl;
                            closed = 1;
                        }
                    } else if (sl_hit) {
                        exit_code = stop_reason(partial_taken, sl_is_trail, sl_is_be);
                        exit_px_f = cur_sl;
                        closed = 1;
                    } else {
                        if (ptp_hit) {
                            double c_oz = hs_at_px(cm, exit_hr, ptp_px) + scale_cost_px(cm, hcomm, ptp_px);
                            double qf = units_f * p->partial_tp_frac;
                            double qc = units_c * p->partial_tp_frac;
                            real_pnl_f += (ptp_px - entry_px) * (double)pos_dir * qf - c_oz * qf;
                            real_pnl_c += (ptp_px - entry_px) * (double)pos_dir * qc - c_oz * qc;
                            rem_frac -= p->partial_tp_frac;
                            partial_taken = 1;
                            if (p->be_on_partial) {
                                double bl = entry_px + (double)pos_dir * p->be_offset_r * sl_dist;
                                if ((pos_dir > 0 && bl > cur_sl) || (pos_dir < 0 && bl < cur_sl)) { cur_sl = bl; sl_is_be = 1; }
                            }
                        }
                        if (tp_hit) {
                            exit_code = partial_taken ? EXIT_PARTIAL_AND_TARGET : EXIT_TARGET;
                            exit_px_f = tp_px; is_stop_like = 0; closed = 1;
                        }
                    }
                }
            }

            if (!closed) {
                if (b == end_idx - 1) {
                    exit_code = EXIT_WINDOW_END; exit_px_f = bar.close; closed = 1;
                } else {
                    int32_t ecode = 0;
                    if (p->max_hold_bars > 0 && (b - entry_bar + 1) >= p->max_hold_bars) ecode = EXIT_TIME;
                    else if (p->use_regime_exit && (int32_t)bar.regime_id != entry_regime) ecode = EXIT_REGIME;
                    else if (p->use_signal_exit) {
                        if (pos_dir > 0 && bar.sig_xl) ecode = EXIT_SIGNAL;
                        else if (pos_dir < 0 && bar.sig_xs) ecode = EXIT_SIGNAL;
                    }
                    if (ecode != 0) {
                        exit_bar_i = b + 1;
                        exit_code = ecode;
                        exit_px_f = cb[b + 1].open;
                        exit_hr = (int32_t)cb[b + 1].hour_utc;
                        closed = 1;
                    }
                }
            }

            if (closed) {
                (void)exit_code;
                double c_oz = hs_at_px(cm, exit_hr, exit_px_f) + scale_cost_px(cm, hcomm, exit_px_f) + (is_stop_like ? scale_cost_px(cm, slip, exit_px_f) : 0.0);
                double qf = units_f * rem_frac;
                double qc = units_c * rem_frac;
                real_pnl_f += (exit_px_f - entry_px) * (double)pos_dir * qf - c_oz * qf;
                real_pnl_c += (exit_px_f - entry_px) * (double)pos_dir * qc - c_oz * qc;
                double net_f = real_pnl_f + swap_f;
                double net_c = real_pnl_c + swap_c;
                double r_val = (init_risk_f > 0.0) ? (net_f / init_risk_f) : 0.0;

                eq_fixed += net_f;
                eq_comp += net_c;
                if (eq_comp < 0.0) eq_comp = 0.0;
                eq_r += r_val;
                sum_r_sq += r_val * r_val;
                if (eq_r > peak_r) peak_r = eq_r;
                if (peak_r - eq_r > max_dd_r) max_dd_r = peak_r - eq_r;
                if (eq_fixed > peak_fixed) peak_fixed = eq_fixed;
                if (peak_fixed > 0.0) {
                    double ddf = (peak_fixed - eq_fixed) / peak_fixed;
                    if (ddf > max_dd_fixed) max_dd_fixed = ddf;
                }
                if (eq_comp > peak_comp) peak_comp = eq_comp;
                if (peak_comp > 0.0) {
                    double ddc = (peak_comp - eq_comp) / peak_comp;
                    if (ddc > max_dd_comp) max_dd_comp = ddc;
                }
                if (r_val > 0.0) { n_wins++; gross_win_r += r_val; }
                else { n_losses++; gross_loss_r += -r_val; }

                int32_t yi = (int32_t)cb[exit_bar_i].year - min_year;
                if (yi >= 0 && yi < n_years) {
                    if (out_annual_r) out_annual_r[yi] += r_val;
                    else if (yi < 64) local_yr_r[yi] += r_val;
                }
                n_trades++;
                in_pos = 0;
                cooldown_until = exit_bar_i + 1 + p->cooldown_bars;
            } else {
                double post_h = bar.high, post_l = bar.low;
                if (non_mkt_fill_this_bar) {
                    post_h = entry_px;
                    post_l = entry_px;
                    if (use_m1 && tf_minutes > 1 && fill_m >= 0) {
                        for (int64_t m = fill_m + 1; m < (int64_t)bar.m1_end; ++m) {
                            if (m1_high[m] > post_h) post_h = m1_high[m];
                            if (m1_low[m] < post_l) post_l = m1_low[m];
                        }
                    }
                }
                if (pos_dir > 0) {
                    if (post_h > best_fav) best_fav = post_h;
                    double fav_r = (best_fav - entry_px) / sl_dist;
                    if (has_be && fav_r >= p->be_trigger_r) {
                        double bl = entry_px + p->be_offset_r * sl_dist;
                        if (bl > cur_sl) { cur_sl = bl; sl_is_be = 1; }
                    }
                    if (has_trail && fav_r >= p->trail_start_r && bar.atr > 0.0) {
                        double tl = best_fav - p->trail_mult * bar.atr;
                        if (tl > cur_sl) { cur_sl = tl; sl_is_trail = 1; }
                    }
                } else {
                    if (post_l < best_fav) best_fav = post_l;
                    double fav_r = (entry_px - best_fav) / sl_dist;
                    if (has_be && fav_r >= p->be_trigger_r) {
                        double bl = entry_px - p->be_offset_r * sl_dist;
                        if (bl < cur_sl) { cur_sl = bl; sl_is_be = 1; }
                    }
                    if (has_trail && fav_r >= p->trail_start_r && bar.atr > 0.0) {
                        double tl = best_fav + p->trail_mult * bar.atr;
                        if (tl < cur_sl) { cur_sl = tl; sl_is_trail = 1; }
                    }
                }
            }
        }
        last_day = bar.day_id;
        last_close = bar.close;
        b++;
    }

    int32_t yrs_30 = 0;
    double worst_yr = 0.0;
    const double* yp = out_annual_r ? out_annual_r : local_yr_r;
    if (ny > 0) {
        worst_yr = yp[0];
        for (int32_t i = 0; i < ny; ++i) {
            if (yp[i] >= 30.0) yrs_30++;
            if (yp[i] < worst_yr) worst_yr = yp[i];
        }
    }

    out_sum->n_trades = n_trades;
    out_sum->n_wins = n_wins;
    out_sum->n_losses = n_losses;
    out_sum->ambiguous_bars = ambig_total;
    out_sum->total_net_r = eq_r;
    out_sum->gross_win_r = gross_win_r;
    out_sum->gross_loss_r = gross_loss_r;
    out_sum->max_dd_r = max_dd_r;
    out_sum->max_dd_fixed_pct = max_dd_fixed * 100.0;
    out_sum->max_dd_comp_pct = max_dd_comp * 100.0;
    out_sum->final_eq_fixed = eq_fixed;
    out_sum->final_eq_comp = eq_comp;
    out_sum->sum_r_sq = sum_r_sq;
    out_sum->years_ge_30r = yrs_30;
    out_sum->daily_sharpe = 0.0;
    out_sum->worst_year_r = worst_yr;
    out_sum->min_year_r_gt0 = (worst_yr > 0.0) ? 1.0 : 0.0;
}

void simulate_fine_micro_sweep(
    const CompactBar* cb,
    int32_t n_bars,
    int32_t tf_minutes,
    const double* m1_high, const double* m1_low, int32_t use_m1,
    const int8_t* sig_dir,
    const double* sl_mat,
    int32_t n_sl,
    const int32_t* next_sig_idx,
    const CCostModel* cm,
    const CSimParams* params_arr,
    int32_t n_exit,
    int32_t start_idx, int32_t end_idx,
    int32_t min_year, int32_t n_years,
    CSummary* out_summaries,
    double* out_annual_r_mat
) {
    const int64_t total = (int64_t)n_sl * (int64_t)n_exit;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t idx = 0; idx < total; ++idx) {
        int32_t si = (int32_t)(idx / n_exit);
        int32_t ei = (int32_t)(idx % n_exit);
        double* yr_out = out_annual_r_mat ? (out_annual_r_mat + idx * n_years) : NULL;
        simulate_compact_core(
            cb, tf_minutes, m1_high, m1_low, use_m1,
            sig_dir, sl_mat + (int64_t)si * n_bars, next_sig_idx,
            cm, &params_arr[ei], start_idx, end_idx, min_year, n_years,
            yr_out, &out_summaries[idx]
        );
    }
}

