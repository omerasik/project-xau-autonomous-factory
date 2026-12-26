"""Per-calendar-year R analytics, Fixed vs Compounding reporting, and Risk of Ruin."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from xau_factory.backtest.models import BacktestResult, TradeRecord


def _max_consecutive_losses(r_vals: list[float]) -> int:
    best = 0
    cur = 0
    for r in r_vals:
        if r <= 0.0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _risk_of_ruin_analytical(r_vals: list[float], ruin_r: float = 20.0) -> float:
    """Estimate probability of hitting -ruin_r drawdown using exact exponential martingale approximation."""
    if len(r_vals) < 10:
        return 1.0
    arr = np.asarray(r_vals, dtype=np.float64)
    mean_r = float(arr.mean())
    if mean_r <= 0.0:
        return 1.0
    var_r = float(arr.var())
    if var_r <= 1e-12:
        return 0.0
    # Solve E[exp(-theta * R)] = 1 for theta > 0 using bisection
    lo, hi = 1e-5, 2.0
    def mgf_minus1(th: float) -> float:
        return float(np.mean(np.exp(np.clip(-th * arr, -40.0, 40.0)))) - 1.0
    if mgf_minus1(hi) <= 0.0:
        theta = hi
    else:
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if mgf_minus1(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        theta = lo
    return float(min(1.0, max(0.0, math.exp(-theta * ruin_r))))


def compute_annual_breakdown(res: BacktestResult, initial_capital: float = 100_000.0, risk_pct: float = 0.01) -> dict[str, Any]:
    """Compute rigorous calendar-year table and overall distribution metrics."""
    by_year: dict[int, list[TradeRecord]] = {}
    for tr in res.trades:
        by_year.setdefault(tr.exit_year, []).append(tr)

    # Map daily returns by calendar year using day_id (UTC epoch day)
    import pandas as pd
    daily_by_year: dict[int, tuple[list[float], list[float]]] = {}
    if len(res.daily_day_ids) > 0:
        yrs = pd.to_datetime(res.daily_day_ids * 86400, unit="s", utc=True).year.to_numpy()
        for yr, rf, rc in zip(yrs, res.daily_returns_fixed, res.daily_returns_comp):
            lst = daily_by_year.setdefault(int(yr), ([], []))
            lst[0].append(float(rf))
            lst[1].append(float(rc))

    all_years = sorted(set(by_year.keys()) | set(daily_by_year.keys()))
    rows: list[dict[str, Any]] = []
    annual_rs: list[float] = []

    for yr in all_years:
        trs = by_year.get(yr, [])
        r_vals = [t.realized_r for t in trs]
        net_r = float(sum(r_vals))
        annual_rs.append(net_r)

        wins = [x for x in r_vals if x > 0.0]
        losses = [x for x in r_vals if x <= 0.0]
        gw = sum(wins)
        gl = -sum(losses)
        pf = (gw / gl) if gl > 0 else (999.0 if gw > 0 else 0.0)
        wr = (len(wins) / len(r_vals)) if r_vals else 0.0

        # Intra-year max drawdown in R
        eq = 0.0; pk = 0.0; mdd_r = 0.0
        for rv in r_vals:
            eq += rv
            if eq > pk:
                pk = eq
            if pk - eq > mdd_r:
                mdd_r = pk - eq

        # Daily MtM returns & Sharpe (both ddof=0 and ddof=1)
        dr_f, dr_c = daily_by_year.get(yr, ([], []))
        if len(dr_f) > 5:
            arr_f = np.asarray(dr_f, dtype=np.float64)
            arr_c = np.asarray(dr_c, dtype=np.float64)
            sd0 = float(arr_f.std(ddof=0))
            sd1 = float(arr_f.std(ddof=1)) if len(arr_f) > 1 else 0.0
            sh0 = float(arr_f.mean() / sd0 * math.sqrt(252.0)) if sd0 > 1e-12 else 0.0
            sh1 = float(arr_f.mean() / sd1 * math.sqrt(252.0)) if sd1 > 1e-12 else 0.0
            fixed_ret_pct = float(arr_f.sum() * 100.0)
            comp_ret_pct = float((np.prod(1.0 + arr_c) - 1.0) * 100.0)
        else:
            sh0 = 0.0; sh1 = 0.0
            fixed_ret_pct = net_r * risk_pct * 100.0
            eq_c_loc = 1.0
            for rv in r_vals:
                eq_c_loc = max(0.0, eq_c_loc * (1.0 + rv * risk_pct))
            comp_ret_pct = (eq_c_loc - 1.0) * 100.0

        rows.append({
            "year": int(yr),
            "net_r": round(net_r, 3),
            "fixed_return_pct": round(fixed_ret_pct, 2),
            "comp_return_pct": round(comp_ret_pct, 2),
            "sharpe_ddof0": round(sh0, 3),
            "sharpe_ddof1": round(sh1, 3),
            "profit_factor": round(pf, 3),
            "max_dd_r": round(mdd_r, 3),
            "win_rate_pct": round(wr * 100.0, 2),
            "n_trades": len(trs),
            "mean_r": round(float(np.mean(r_vals)), 4) if r_vals else 0.0,
            "median_r": round(float(np.median(r_vals)), 4) if r_vals else 0.0,
            "max_consec_losses": _max_consecutive_losses(r_vals),
            "risk_of_ruin_20r": round(_risk_of_ruin_analytical(r_vals, 20.0), 4),
            "met_30r": bool(net_r >= 30.0),
        })

    # Overall daily Sharpe
    all_df = res.daily_returns_fixed
    if len(all_df) > 10 and np.std(all_df) > 1e-12:
        ov_sh0 = float(np.mean(all_df) / np.std(all_df, ddof=0) * math.sqrt(252.0))
        ov_sh1 = float(np.mean(all_df) / np.std(all_df, ddof=1) * math.sqrt(252.0))
        from scipy.stats import kurtosis, skew
        d_skew = float(skew(all_df))
        d_kurt = float(kurtosis(all_df, fisher=False))  # Pearson kurtosis (normal=3)
    else:
        ov_sh0 = 0.0; ov_sh1 = 0.0; d_skew = 0.0; d_kurt = 3.0

    all_r_vals = [t.realized_r for t in res.trades]
    tot_r = float(sum(all_r_vals))
    n_yrs = max(1, len(rows))
    yrs_30 = sum(1 for x in annual_rs if x >= 30.0)
    yrs_pos = sum(1 for x in annual_rs if x > 0.0)
    best_yr = max(annual_rs) if annual_rs else 0.0
    conc = (best_yr / tot_r) if tot_r > 0 else 1.0

    return {
        "years": rows,
        "summary": {
            "total_years": len(rows),
            "total_net_r": round(tot_r, 3),
            "mean_annual_r": round(float(np.mean(annual_rs)), 3) if annual_rs else 0.0,
            "median_annual_r": round(float(np.median(annual_rs)), 3) if annual_rs else 0.0,
            "worst_year_r": round(float(min(annual_rs)), 3) if annual_rs else 0.0,
            "best_year_r": round(float(best_yr), 3) if annual_rs else 0.0,
            "years_meeting_30r": int(yrs_30),
            "years_positive": int(yrs_pos),
            "single_year_concentration": round(float(conc), 4),
            "overall_sharpe_ddof0": round(ov_sh0, 4),
            "overall_sharpe_ddof1": round(ov_sh1, 4),
            "daily_skew": round(d_skew, 4),
            "daily_kurtosis_pearson": round(d_kurt, 4),
            "overall_profit_factor": round(res.profit_factor, 4),
            "overall_max_dd_r": round(res.max_dd_r, 3),
            "overall_max_dd_fixed_pct": round(res.max_dd_fixed_pct, 2),
            "overall_max_dd_comp_pct": round(res.max_dd_comp_pct, 2),
            "final_equity_fixed": round(res.final_equity_fixed, 2),
            "final_equity_comp": round(res.final_equity_comp, 2),
            "total_trades": res.n_trades,
            "win_rate_pct": round(res.n_wins / max(res.n_trades, 1) * 100.0, 2),
            "max_consec_losses": _max_consecutive_losses(all_r_vals),
            "risk_of_ruin_20r": round(_risk_of_ruin_analytical(all_r_vals, 20.0), 4),
            "ambiguous_bars": res.ambiguous_bars,
        },
    }
