"""Adaptive Volatility Intelligence A/B Experiment on Real XAU (GC=F) + GVZ (2008–2026).

Tests Tom Sosnoff's volatility hypotheses empirically with zero lookahead bias and
explicit round-trip transaction costs (5 bps baseline, 15 bps stress):
  1. Mean-reversion test: GVZ (IV) vs RV_20 vs GC=F (Price) — ADF, half-life, autocorr, spike reversion
  2. VRP & Expected Move calibration: IV vs forward RV_20, 1-sigma EM containment rate
  3. Transaction-cost-adjusted A/B strategy comparison (Full, Train 2008–2018, OOS 2019–2026)

Outputs:
  - deliverables/volatility_intelligence/volatility_ab_summary.json
  - deliverables/volatility_intelligence/volatility_ab_equity.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.stattools import adfuller

from xau_factory.features.volatility_intelligence import (
    REGIME_CRISIS_EXTREME,
    compute_volatility_intelligence,
    generate_iv_spike_fade_positions,
    generate_vol_squeeze_positions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data" / "sealed" / "vol_research"
OUT_DIR = REPO_ROOT / "deliverables" / "volatility_intelligence"


def fetch_yahoo_daily(symbol: str, cache_name: str, period1: int = 1200000000, period2: int = 1800000000) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{cache_name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={period1}&period2={period2}&interval=1d"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(ts, unit="s", utc=True).normalize().tz_localize(None),
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
        }
    )
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df["high"].fillna(df["close"])
    df["low"] = df["low"].fillna(df["close"])
    df.to_parquet(path, index=False)
    return df


def _ou_half_life(series: np.ndarray) -> float | None:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return None
    dx = np.diff(x)
    x_lag = x[:-1]
    x_mat = np.column_stack([np.ones_like(x_lag), x_lag])
    beta = np.linalg.lstsq(x_mat, dx, rcond=None)[0][1]
    if beta >= -1e-6:
        return None
    return float(-math.log(2.0) / beta)


def _mean_reversion_stats(name: str, series: np.ndarray, spike_z: np.ndarray | None = None) -> dict:
    s = pd.Series(series, dtype=np.float64).dropna()
    adf_stat, adf_p, *_ = adfuller(s.to_numpy(), maxlag=10, autolag="AIC")
    hl = _ou_half_life(s.to_numpy())
    out = {
        "name": name,
        "n_obs": int(len(s)),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std()), 4),
        "adf_stat": round(float(adf_stat), 3),
        "adf_pvalue": round(float(adf_p), 6),
        "ou_half_life_days": round(hl, 2) if hl is not None else None,
        "autocorr_1d": round(float(s.autocorr(1)), 4),
        "autocorr_5d": round(float(s.autocorr(5)), 4),
        "autocorr_20d": round(float(s.autocorr(20)), 4),
    }
    if spike_z is not None:
        arr = np.asarray(series, dtype=np.float64)
        z = np.asarray(spike_z, dtype=np.float64)
        fwd_20_changes = []
        for i in range(len(arr) - 20):
            if np.isfinite(z[i]) and z[i] >= 2.0 and np.isfinite(arr[i]) and np.isfinite(arr[i + 20]):
                fwd_20_changes.append(arr[i + 20] - arr[i])
        if fwd_20_changes:
            ch = np.array(fwd_20_changes)
            out["spike_events_z2"] = int(len(ch))
            out["post_spike_20d_down_pct"] = round(float(np.mean(ch < 0.0) * 100.0), 2)
            out["post_spike_20d_mean_delta"] = round(float(np.mean(ch)), 4)
    return out


def _baseline_trend_breakout(close: np.ndarray, fast: int = 20, slow: int = 60) -> np.ndarray:
    """Strictly causal dual-horizon trend + breakout baseline in {-1, 0, +1}."""
    s = pd.Series(close, dtype=np.float64)
    ema_f = s.ewm(span=fast, adjust=False).mean().to_numpy()
    ema_s = s.ewm(span=slow, adjust=False).mean().to_numpy()
    pos = np.zeros(len(close), dtype=np.float64)
    for i in range(slow, len(close)):
        if np.isfinite(ema_f[i]) and np.isfinite(ema_s[i]):
            pos[i] = 1.0 if ema_f[i] > ema_s[i] else -1.0
    return pos


def _eval_strategy(
    returns: np.ndarray,
    pos_raw: np.ndarray,
    dates: pd.DatetimeIndex,
    cost_bps_one_way: float = 2.5,
    mask: np.ndarray | None = None,
) -> dict:
    """Strictly causal execution: position decided at close[t-1] earns return[t]."""
    n = len(returns)
    pos = np.nan_to_num(np.asarray(pos_raw, dtype=np.float64), nan=0.0)
    pos_exec = np.zeros(n, dtype=np.float64)
    pos_exec[1:] = pos[:-1]
    turnover = np.abs(np.diff(pos_exec, prepend=0.0))
    cost = turnover * (cost_bps_one_way / 10_000.0)
    net_ret = pos_exec * returns - cost

    if mask is not None:
        net_ret = net_ret[mask]
        turnover = turnover[mask]
        pos_exec = pos_exec[mask]

    if len(net_ret) < 20:
        return {"sharpe": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0, "ann_vol_pct": 0.0}

    eq = np.cumprod(1.0 + net_ret)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    years = len(net_ret) / 252.0
    cagr = (eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0
    ann_mean = float(np.mean(net_ret) * 252.0)
    ann_vol = float(np.std(net_ret, ddof=1) * math.sqrt(252.0))
    sharpe = ann_mean / ann_vol if ann_vol > 1e-9 else 0.0
    downside = net_ret[net_ret < 0.0]
    down_vol = float(np.std(downside, ddof=1) * math.sqrt(252.0)) if len(downside) > 5 else 0.0
    sortino = ann_mean / down_vol if down_vol > 1e-9 else 0.0
    pos_sum = float(np.sum(net_ret[net_ret > 0.0]))
    neg_sum = float(np.abs(np.sum(net_ret[net_ret < 0.0])))
    pf = pos_sum / neg_sum if neg_sum > 1e-9 else 0.0
    return {
        "cagr_pct": round(float(cagr), 2),
        "ann_vol_pct": round(float(ann_vol * 100.0), 2),
        "sharpe": round(float(sharpe), 3),
        "sortino": round(float(sortino), 3),
        "max_dd_pct": round(float(np.min(dd) * 100.0), 2),
        "profit_factor": round(float(pf), 3),
        "ann_turnover": round(float(np.mean(turnover) * 252.0), 2),
        "time_in_market_pct": round(float(np.mean(np.abs(pos_exec) > 1e-6) * 100.0), 1),
    }


def _equity_curve(returns: np.ndarray, pos_raw: np.ndarray, cost_bps_one_way: float = 2.5) -> np.ndarray:
    pos = np.nan_to_num(np.asarray(pos_raw, dtype=np.float64), nan=0.0)
    pos_exec = np.zeros(len(returns), dtype=np.float64)
    pos_exec[1:] = pos[:-1]
    turnover = np.abs(np.diff(pos_exec, prepend=0.0))
    net_ret = pos_exec * returns - turnover * (cost_bps_one_way / 10_000.0)
    return np.cumprod(1.0 + net_ret)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching real daily GC=F (Gold Futures) and ^GVZ (Cboe Gold Vol Index)...")
    gc = fetch_yahoo_daily("GC%3DF", "gc_f_daily")
    gvz = fetch_yahoo_daily("%5EGVZ", "gvz_daily")[["date", "close"]].rename(columns={"close": "gvz"})

    df = pd.merge(gc, gvz, on="date", how="inner").sort_values("date").reset_index(drop=True)
    df["ret"] = df["close"].pct_change().fillna(0.0)
    # Guard against Yahoo glitch bars
    df = df[df["ret"].abs() < 0.25].reset_index(drop=True)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    gvz_arr = df["gvz"].to_numpy(dtype=np.float64)
    ret = df["ret"].to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(df["date"])

    print(f"Merged GC=F + ^GVZ rows: {len(df)} ({dates[0].date()} .. {dates[-1].date()})")

    vi = compute_volatility_intelligence(o, h, l, c, iv_pct_points=gvz_arr, ann_factor=252.0, rank_window=252, target_ann_vol=0.12)

    # 1. Sosnoff Core Thesis: Mean Reversion of IV (GVZ) vs RV_20 vs Price (GC=F)
    rv20_z = (vi["rv_20"] - pd.Series(vi["rv_20"]).rolling(252, min_periods=63).mean().to_numpy()) / (
        pd.Series(vi["rv_20"]).rolling(252, min_periods=63).std().to_numpy()
    )
    mr_results = [
        _mean_reversion_stats("GVZ (Implied Vol)", vi["iv"], spike_z=vi["iv_z"]),
        _mean_reversion_stats("RV_20 (Realized Vol)", vi["rv_20"], spike_z=rv20_z),
        _mean_reversion_stats("VRP (IV - RV_20)", vi["vrp"], spike_z=vi["vrp_z"]),
        _mean_reversion_stats("GC=F (Gold Price)", c, spike_z=None),
    ]

    # 2. VRP & Expected Move Calibration (strictly forward evaluation, NOT used in trading signals!)
    log_r = np.log(c[1:] / c[:-1])
    fwd_rv20 = np.full(len(c), np.nan)
    for i in range(len(c) - 21):
        fwd_rv20[i] = float(np.std(log_r[i : i + 20], ddof=1) * math.sqrt(252.0))
    valid_vrp = np.isfinite(vi["iv"]) & np.isfinite(fwd_rv20)
    realized_vrp = vi["iv"][valid_vrp] - fwd_rv20[valid_vrp]

    em_1d_inside = []
    for i in range(len(c) - 1):
        em = vi["expected_move_1d"][i]
        if np.isfinite(em) and em > 0:
            em_1d_inside.append(abs(c[i + 1] - c[i]) <= em)

    em_5d_inside = []
    for i in range(len(c) - 5):
        em = vi["expected_move_5d"][i]
        if np.isfinite(em) and em > 0:
            em_5d_inside.append(abs(c[i + 5] - c[i]) <= em)

    calibration = {
        "mean_gvz_iv_pct": round(float(np.nanmean(vi["iv"]) * 100.0), 2),
        "mean_fwd_rv20_pct": round(float(np.nanmean(fwd_rv20[valid_vrp]) * 100.0), 2),
        "mean_realized_vrp_pct": round(float(np.mean(realized_vrp) * 100.0), 2),
        "pct_days_iv_gt_fwd_rv20": round(float(np.mean(realized_vrp > 0.0) * 100.0), 2),
        "em_1d_1sigma_hit_pct": round(float(np.mean(em_1d_inside) * 100.0), 2),
        "em_5d_1sigma_hit_pct": round(float(np.mean(em_5d_inside) * 100.0), 2),
        "normal_theory_1sigma_pct": 68.27,
    }

    # 3. A/B Strategy Comparison with transaction costs
    base_pos = _baseline_trend_breakout(c, fast=20, slow=60)
    vol_target = vi["vol_target_scale"]

    # Crisis damper: halve exposure in CRISIS_EXTREME regime
    crisis_damp = np.where(vi["vol_regime"] == REGIME_CRISIS_EXTREME, 0.5, 1.0)

    sq_raw = generate_vol_squeeze_positions(c, vi, lookback=20, rank_thresh=0.35, hold_bars=10)
    fade_raw = generate_iv_spike_fade_positions(c, vi, spike_z=1.5, ma_window=20, max_hold=10)

    strategies = {
        "A0_baseline_trend": base_pos,
        "A1_vol_targeted_trend": base_pos * vol_target,
        "A2_vrp_crisis_gated_trend": base_pos * vol_target * crisis_damp,
        "B1_vol_squeeze_breakout": sq_raw * vol_target,
        "B2_iv_spike_fade": fade_raw * np.minimum(vol_target, 1.0),
        "C_hybrid_adaptive_vol": (0.60 * (base_pos * crisis_damp) + 0.25 * sq_raw + 0.15 * fade_raw) * vol_target,
    }

    train_mask = dates < pd.Timestamp("2019-01-01")
    oos_mask = dates >= pd.Timestamp("2019-01-01")

    ab_5bps_rt = {}
    ab_15bps_rt = {}
    for name, pos in strategies.items():
        ab_5bps_rt[name] = {
            "full": _eval_strategy(ret, pos, dates, cost_bps_one_way=2.5),
            "train_2008_2018": _eval_strategy(ret, pos, dates, cost_bps_one_way=2.5, mask=train_mask),
            "oos_2019_2026": _eval_strategy(ret, pos, dates, cost_bps_one_way=2.5, mask=oos_mask),
        }
        ab_15bps_rt[name] = {
            "full": _eval_strategy(ret, pos, dates, cost_bps_one_way=7.5),
            "oos_2019_2026": _eval_strategy(ret, pos, dates, cost_bps_one_way=7.5, mask=oos_mask),
        }

    summary = {
        "dataset": {
            "price_symbol": "GC=F",
            "iv_symbol": "^GVZ",
            "rows": int(len(df)),
            "start_date": str(dates[0].date()),
            "end_date": str(dates[-1].date()),
        },
        "sosnoff_mean_reversion_test": mr_results,
        "vrp_and_expected_move_calibration": calibration,
        "ab_backtest_5bps_roundtrip": ab_5bps_rt,
        "ab_backtest_15bps_roundtrip": ab_15bps_rt,
    }

    summary_path = OUT_DIR / "volatility_ab_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot equity curves (5 bps round-trip)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)
    for name, pos in strategies.items():
        eq = _equity_curve(ret, pos, cost_bps_one_way=2.5)
        lw = 2.2 if name.startswith("C_") or name.startswith("A0_") else 1.3
        ax1.plot(dates, eq, label=f"{name} (Sh={ab_5bps_rt[name]['full']['sharpe']:.2f}, OOS={ab_5bps_rt[name]['oos_2019_2026']['sharpe']:.2f})", linewidth=lw)
    ax1.axvline(pd.Timestamp("2019-01-01"), color="gray", linestyle="--", alpha=0.7, label="OOS Split (2019-01-01)")
    ax1.set_title("Adaptive Volatility Intelligence A/B Test on Real Gold (GC=F + ^GVZ, 5 bps RT Cost)")
    ax1.set_ylabel("Cumulative Equity ($1 start)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(dates, vi["iv"] * 100.0, label="GVZ (Implied Vol %)", alpha=0.8, linewidth=1.0)
    ax2.plot(dates, vi["rv_20"] * 100.0, label="RV_20 (Realized Vol %)", alpha=0.75, linewidth=1.0)
    ax2.set_ylabel("Annualized Vol (%)")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plot_path = OUT_DIR / "volatility_ab_equity.png"
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)

    print("\n=== 1. SOSNOFF MEAN REVERSION TEST ===")
    for row in mr_results:
        print(row)
    print("\n=== 2. VRP & EXPECTED MOVE CALIBRATION ===")
    print(json.dumps(calibration, indent=2))
    print("\n=== 3. A/B BACKTEST (5 bps round-trip) ===")
    for name, res in ab_5bps_rt.items():
        print(f"{name:28s} | FULL: {res['full']} | OOS: {res['oos_2019_2026']}")
    print(f"\nSaved: {summary_path}\nSaved: {plot_path}")


if __name__ == "__main__":
    main()
