"""Phase 11 — Adaptive Alpha Discovery, Participant Behavior & Champion-Challenger Meta-Backtest.

Self-contained deterministic validation pipeline running end-to-end across:
  Part 1: 5-Agent Microstructure ABM + 43-Family Discovery + Exact Decimal vs C AVX-512 Parity
          + Double-ML Causal Attribution + Symbolic Causal Formula Evolution
          + Almgren-Chriss Small-Capital Capacity Curve ($25k .. $500M)
  Part 2: Real 23-Year (2004-2026) 79-Sleeve Exact Decimal Champion-Challenger Meta-Backtest
          (`PHASE11_CHAMPION_CHALLENGER_EXP3` vs `PHASE10_WFO_COV_EXP3` vs
           `PHASE11_FROZEN_CHAMPIONS_CONTROL` vs `PHASE11_NAIVE_GREEDY_SWITCHER`)
          + 1.5x Cost Stress + Rolling Prop-Firm Challenges + Adversarial Game-Theory Stress
          + 13 Institutional Metrics + 5 Structural Edges Scorecard + PAPER_ONLY Audit Ledger.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.adaptive.phase11_engine import (
    CADENCE_OPERATING_MODEL,
    ChampionChallengerGovernance,
    run_switching_mechanism_meta_backtest,
)
from xau_factory.adaptive.phase7_wfo_engine import compute_compounding_dd_metrics
from xau_factory.adaptive.probabilistic_regimes import PROB_REGIME_NAMES
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import CostModel
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.timeframes import ALL_TIMEFRAMES
from xau_factory.discovery import (
    adversarial_game_theory_stress_test,
    causal_double_ml_attribution,
    discover_symbolic_causal_formulas,
    estimate_strategy_capacity_and_small_cap_edge,
    simulate_participant_abm,
)
from xau_factory.features.phase11_participant_alphas import (
    PHASE11_ALPHA_NAMES,
    compute_participant_behavior_features,
)
from xau_factory.features.phase3_alphas import PHASE3_ALPHA_NAMES
from xau_factory.features.phase5_alphas import PHASE5_ALPHA_NAMES
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.paper.live_signal_engine import build_live_governance_and_regime_card
from xau_factory.portfolio.prop_portfolio import (
    fit_inv_vol_weights_discovery,
    run_rolling_prop_challenge,
)
from xau_factory.validation.institutional_metrics import (
    compute_five_edges_scorecard,
    compute_institutional_13_metrics,
)
from xau_factory.validation.scientific_suite import block_bootstrap_ci, cpcv_pbo, psr_and_dsr

OUT_DIR = ROOT / "deliverables" / "phase11"
SLEEVES_DIR = ROOT / "deliverables" / "phase8" / "sleeves"
NS_PER_DAY = 86_400_000_000_000


def _split_stats(arr: np.ndarray, dids: np.ndarray) -> dict[str, Any]:
    if len(arr) < 5:
        return {
            "n_days": int(len(arr)), "elapsed_years": 0.0, "obs_per_year": 0.0,
            "sharpe_ddof1": 0.0, "total_return_pct": 0.0, "mean_ann_pct": 0.0,
            "max_dd_pct": 0.0, "max_dd_pct_compounding": 0.0, "worst_day_pct": 0.0,
        }
    elapsed = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 1.0 / 365.25)
    obs = len(arr) / elapsed
    sd = float(np.std(arr, ddof=1))
    sh = float(np.mean(arr) / sd * math.sqrt(obs)) if sd > 1e-12 else 0.0
    eq = np.cumsum(arr)
    pk = np.maximum.accumulate(np.maximum(eq, 0.0))
    tot = float(np.sum(arr) * 100.0)
    cdd = compute_compounding_dd_metrics(arr)
    return {
        "n_days": int(len(arr)),
        "elapsed_years": round(elapsed, 3),
        "obs_per_year": round(obs, 2),
        "sharpe_ddof1": round(sh, 4),
        "total_return_pct": round(tot, 2),
        "mean_ann_pct": round(tot / elapsed, 2),
        "max_dd_pct": round(float(np.max(pk - eq) * 100.0), 2),
        "max_dd_pct_compounding": cdd["max_dd_pct_compounding"],
        "worst_day_pct": round(float(np.min(arr) * 100.0), 2),
    }


def _load_79_exact_decimal_sleeves() -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, str], dict[str, dict[str, Any]], list[float]
]:
    """Reconstruct exact daily 1.0x and 1.5x cost return panels from committed Exact Decimal CSVs."""
    s1_map: dict[str, pd.Series] = {}
    s15_map: dict[str, pd.Series] = {}
    start_days: dict[str, int] = {}
    sleeve_classes: dict[str, str] = {}
    sleeve_meta: dict[str, dict[str, Any]] = {}
    all_trade_r: list[float] = []

    sleeve_dirs = sorted([p for p in SLEEVES_DIR.iterdir() if p.is_dir()])
    for sdir in sleeve_dirs:
        csv_p = sdir / "trades_exact_decimal.csv"
        gen_p = sdir / "genome.json"
        if not csv_p.exists() or not gen_p.exists():
            continue
        sid = sdir.name
        g_raw = json.loads(gen_p.read_text(encoding="utf-8"))
        sym = str(g_raw.get("risk_management", {}).get("symbol", sid.split("_")[0])).upper()
        tf = str(g_raw.get("timeframe", {}).get("entry_tf", "4H"))
        fam = str(g_raw.get("entry_model", {}).get("family", "unknown"))
        ac = ASSET_SPECS[sym].asset_class if sym in ASSET_SPECS else "Other"

        df = pd.read_csv(csv_p)
        if df.empty:
            continue
        exit_dids = (df["exit_ts_ns"].to_numpy(np.int64) // NS_PER_DAY).astype(np.int64)
        entry_dids = (df["entry_ts_ns"].to_numpy(np.int64) // NS_PER_DAY).astype(np.int64)
        r_1x = df["realized_r"].to_numpy(np.float64)
        risk_usd = np.maximum(df["initial_risk_usd"].to_numpy(np.float64), 1e-6)
        cost_r = np.maximum(df["cost_usd"].to_numpy(np.float64), 0.0) / risk_usd
        # Exact 1.5x transaction cost stress (base 1.0x already includes 1.0x cost_usd)
        r_15x = r_1x - 0.5 * cost_r

        # 1% base risk per trade -> realized_r * 0.01 daily fixed-base return
        ser_1x = pd.Series(r_1x * 0.01, index=exit_dids, name=sid).groupby(level=0).sum()
        ser_15x = pd.Series(r_15x * 0.01, index=exit_dids, name=sid).groupby(level=0).sum()
        s1_map[sid] = ser_1x
        s15_map[sid] = ser_15x
        start_days[sid] = int(min(int(entry_dids.min()), int(exit_dids.min())))
        sleeve_classes[sid] = ac
        elapsed_yrs = max((int(exit_dids.max()) - start_days[sid] + 1) / 365.25, 0.25)
        sleeve_meta[sid] = {
            "symbol": sym,
            "asset_class": ac,
            "timeframe": tf,
            "family": fam,
            "n_trades": int(len(df)),
            "net_r_1x": round(float(r_1x.sum()), 3),
            "net_r_15x": round(float(r_15x.sum()), 3),
            "avg_hold_bars": round(float(df["hold_bars"].mean()), 2),
            "elapsed_years": round(elapsed_yrs, 3),
        }
        all_trade_r.extend(r_1x.tolist())

    daily_1x = pd.DataFrame(s1_map).sort_index().fillna(0.0)
    daily_15x = pd.DataFrame(s15_map).reindex(daily_1x.index).fillna(0.0)
    if not daily_1x.empty:
        min_d = int(daily_1x.index.min())
        max_d = int(daily_1x.index.max())
        all_cal = np.arange(min_d, max_d + 1, dtype=np.int64)
        # UTC epoch day 0 = 1970-01-01 (Thursday=3), so dow (Mon=0..Sun=6) = (day + 3) % 7; Saturday=5
        dow = (all_cal + 3) % 7
        crypto_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // NS_PER_DAY)
        active_cal = all_cal[(dow != 5) | (all_cal >= crypto_start)]
        full_idx = np.union1d(active_cal, daily_1x.index.to_numpy(np.int64))
        daily_1x = daily_1x.reindex(full_idx).fillna(0.0)
        daily_15x = daily_15x.reindex(full_idx).fillna(0.0)
    return daily_1x, daily_15x, start_days, sleeve_classes, sleeve_meta, all_trade_r


def _build_wfo_schedule_from_p8(
    daily_df: pd.DataFrame,
    p8_sum: dict[str, Any],
    start_days: dict[str, int],
) -> tuple[list[tuple[int, list[str], dict[str, float]]], list[str], dict[str, float]]:
    """Build exact annual causal WFO schedule from Phase 8 audit metadata (weights strictly <= cutoff)."""
    schedule: list[tuple[int, list[str], dict[str, float]]] = []
    disc_cols: list[str] = []
    disc_w0: dict[str, float] = {}
    avail = set(daily_df.columns)

    for idx_a, aud in enumerate(p8_sum.get("wfo_audits", [])):
        s_day = int(aud["start_day_id"])
        cut_day = int(aud["cutoff_day_id"])
        cols = [c for c in aud["selected"] if c in avail]
        if not cols:
            continue
        # Mask pre-start days to NaN strictly inside <= cutoff for causal inv-vol weights
        sub = daily_df.loc[daily_df.index <= cut_day, cols].copy()
        idx_vals = sub.index.to_numpy(np.int64)
        for c in cols:
            arr = sub[c].to_numpy(np.float64, copy=True)
            arr[idx_vals < start_days.get(c, 0)] = np.nan
            sub[c] = arr
        w0 = fit_inv_vol_weights_discovery(sub, cols)
        schedule.append((s_day, cols, w0))
        if idx_a == 0:
            disc_cols = cols
            disc_w0 = w0

    return schedule, disc_cols, disc_w0


def _run_abm_alpha_discovery_part(
    all_43_count_target: int = 43,
) -> dict[str, Any]:
    """Run Part 1: 5-agent ABM simulation, 43-family sweep, Exact Decimal reconciliation, Double-ML, Symbolic Causal."""
    bars, gt = simulate_participant_abm(n_bars=1800, tf="1H", seed=202612, initial_price=2000.0)
    bank = build_feature_bank(bars, fred_df=None, hmm_train_end_idx=300, fast_intraday=True, min_sl_dist=0.10)
    cm = CostModel(
        base_spread_usd=0.25, rollover_spread_usd=0.50, slippage_per_side_usd=0.10,
        commission_rt_usd=0.05, swap_annual_long=0.0, swap_annual_short=0.0,
        cost_multiplier=1.0, cost_in_bps=0,
    )

    # Full 43-family library enumeration
    base_25 = (
        "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
        "fft_cycle", "hurst_breakout", "fpt_drift", "entropy_breakout",
        "wasserstein_shift", "path_sig_momentum", "stat_arb_real_yield",
        "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
        "donchian_breakout", "bb_reversion", "ichimoku_trend", "psar_trend",
        "stoch_rev", "pivot_bounce", "engulfing_confirm", "rsi_divergence", "zscore_mr",
    )
    all_43_families = list(base_25) + list(PHASE3_ALPHA_NAMES) + list(PHASE5_ALPHA_NAMES) + list(PHASE11_ALPHA_NAMES)
    assert len(all_43_families) == all_43_count_target

    fam_results: list[dict[str, Any]] = []
    p11_recon_diffs: dict[str, float] = {}
    n_evals = 0

    for fam in all_43_families:
        group = (
            "phase11_participant" if fam in PHASE11_ALPHA_NAMES
            else ("phase5_macro_crisis" if fam in PHASE5_ALPHA_NAMES
                  else ("phase3_regime" if fam in PHASE3_ALPHA_NAMES else "base_25"))
        )
        g = StrategyGenome(
            entry_model={"family": fam, "threshold": 0.75},
            math_features={},
            long_conditions={"enabled": True},
            short_conditions={"enabled": True},
            market_regime={"enabled": False},
            timeframe={"entry_tf": "1H", "regime_tf": "4H", "risk_tf": "1H"},
            session_filter={"session": "ALL_NON_ROLLOVER"},
            confirmation_filters=[],
            stop_loss_model={"model": "atr", "param": 1.6, "lookback": 14},
            take_profit_model={"enabled": True, "tp_r": 2.4},
            exit_model={
                "be_enabled": False, "be_trigger_r": 0.0, "be_offset_r": 0.0,
                "trail_enabled": False, "trail_mult": 0.0, "trail_start_r": 0.0,
                "partial_enabled": False, "partial_tp_r": 0.0, "partial_tp_frac": 0.0,
                "be_on_partial": False, "time_enabled": True, "max_hold_bars": 24,
                "use_signal_exit": True, "use_regime_exit": False,
            },
            position_management={"order_type": 0, "order_offset_atr": 0.0, "cooldown_bars": 1},
            risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": 30.0, "min_sl_dist": 0.10},
            adaptation_model={"enabled": False},
        ).finalize()

        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
        cc = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, len(bank.bars), record_trades=False)
        n_evals += 1
        if fam in PHASE11_ALPHA_NAMES:
            dec = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, len(bank.bars), record_trades=False)
            diff = abs(dec.total_net_r - cc.total_net_r)
            assert dec.n_trades == cc.n_trades and diff < 1e-6, f"Reconciliation failed on {fam}: {diff}"
            p11_recon_diffs[fam] = round(float(diff), 10)
            res_use = dec
        else:
            res_use = cc

        dr = res_use.daily_returns_fixed
        sd = float(np.std(dr, ddof=1)) if len(dr) > 5 else 0.0
        sh = float(np.mean(dr) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        fam_results.append({
            "family": fam,
            "group": group,
            "n_trades": int(res_use.n_trades),
            "net_r": round(float(res_use.total_net_r), 3),
            "sharpe": round(sh, 4),
            "max_dd_r": round(float(res_use.max_dd_r), 3),
        })

    # Causal Double-ML Attribution on ABM participant behavior features vs 6-bar forward return
    c = bars.close
    h_fwd = 6
    fwd_ret = np.zeros(len(c), dtype=np.float64)
    fwd_ret[:-h_fwd] = np.log(np.maximum(c[h_fwd:], 1e-9) / np.maximum(c[:-h_fwd], 1e-9))
    valid_sl = slice(120, len(c) - h_fwd)

    # Background confounders: lagged 12-bar return drift & rolling 24-bar realized volatility
    lr1 = np.zeros(len(c), dtype=np.float64)
    lr1[1:] = np.log(np.maximum(c[1:], 1e-9) / np.maximum(c[:-1], 1e-9))
    conf_drift = pd.Series(lr1).rolling(12).mean().fillna(0.0).to_numpy(np.float64)
    conf_vol = pd.Series(lr1).rolling(24).std().fillna(0.0).to_numpy(np.float64)
    conf_mat = np.column_stack([conf_drift[valid_sl], conf_vol[valid_sl]])
    conf_names = ["lagged_12b_drift", "rolling_24b_vol"]

    pb_feats = compute_participant_behavior_features(bars)
    dml_reports: dict[str, dict[str, Any]] = {}
    for fname, arr in pb_feats.items():
        dml_reports[fname] = causal_double_ml_attribution(
            arr[valid_sl], fwd_ret[valid_sl], conf_mat, confounder_names=conf_names, n_folds=5
        )
    # Also test ABM ground-truth forced liquidation flow (validates participant-flow mechanism!)
    dml_reports["abm_gt_forced_liq_flow"] = causal_double_ml_attribution(
        gt["forced_liquidation_flow"][valid_sl], fwd_ret[valid_sl], conf_mat, confounder_names=conf_names, n_folds=5
    )

    # Symbolic Causal Formula Discovery (using participant + core math features on Discovery 120..1200)
    disc_sl = slice(120, 1200)
    sym_pool = {
        k: pb_feats[k][disc_sl] for k in pb_feats
    }
    for extra_k in ("ou_z", "kalman_vel_z", "clv", "wick_asym", "hurst", "ret5_z"):
        if extra_k in bank.feats:
            sym_pool[extra_k] = bank.feats[extra_k][disc_sl]
    sym_conf = np.column_stack([conf_drift[disc_sl], conf_vol[disc_sl]])
    symbolic_discovered = discover_symbolic_causal_formulas(
        sym_pool, fwd_ret[disc_sl], confounders=sym_conf,
        pop_size=40, generations=6, parsimony_coeff=0.012, seed=2026,
    )
    n_evals += 40 * 6

    n_verified_drivers = sum(
        1 for rep in dml_reports.values() if rep["causal_mechanism"] == "GENUINE_STRUCTURAL_DRIVER"
    )
    n_sym_verified = sum(
        1 for r in symbolic_discovered[:5] if r["causal_mechanism"] == "GENUINE_STRUCTURAL_DRIVER"
    )

    return {
        "abm_n_bars": len(bars),
        "abm_forced_liq_events": int(np.sum(np.abs(gt["forced_liquidation_flow"]) > 0.0)),
        "abm_stop_hunt_bars": int(np.sum(gt["stop_hunt_flag"] > 0)),
        "n_families_evaluated": len(all_43_families),
        "abm_discovery_evals": int(n_evals),
        "family_results": sorted(fam_results, key=lambda x: x["sharpe"], reverse=True),
        "phase11_exact_vs_c_max_diff_r": max(p11_recon_diffs.values()) if p11_recon_diffs else 0.0,
        "phase11_reconciliation_diffs": p11_recon_diffs,
        "double_ml_reports": dml_reports,
        "symbolic_causal_top5": symbolic_discovered[:5],
        "n_verified_causal_drivers": int(n_verified_drivers + n_sym_verified),
    }


def _plot_all_phase11_charts(
    out_dir: Path,
    meta_res: dict[str, Any],
    p11_res: dict[str, Any],
    p11_c15: dict[str, Any],
    part1: dict[str, Any],
    capacity_rows: list[dict[str, Any]],
    five_edges: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = meta_res["variants"]
    fl_key = "PHASE11_CHAMPION_CHALLENGER_EXP3"

    # Chart 1: Champion-Challenger Meta-Backtest (Fixed Return + CompDD)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    colors = {
        "PHASE11_CHAMPION_CHALLENGER_EXP3": "#16a34a",
        "PHASE10_WFO_COV_EXP3": "#2563eb",
        "PHASE11_FROZEN_CHAMPIONS_CONTROL": "#6b7280",
        "PHASE11_NAIVE_GREEDY_SWITCHER": "#dc2626",
    }
    for k, rc in variants.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        sh = rc["summary"]["sharpe_ddof1"]
        ann = rc["summary"]["mean_annual_return_fixed_pct"]
        cdd = rc["summary"]["max_dd_pct_compounding"]
        lw = 2.3 if k == fl_key else 1.4
        ax1.plot(
            d_k, (rc["equity_fixed"] / 100_000.0 - 1.0) * 100.0,
            label=f"{k} (Sh={sh:.2f}, {ann:+.1f}R/y, cDD={cdd:.2f}%)",
            linewidth=lw, color=colors.get(k),
        )
        eq_c = np.cumprod(np.maximum(1.0 + rc["daily_returns"], 1e-6))
        pk_c = np.maximum.accumulate(np.maximum(eq_c, 1.0))
        ax2.plot(d_k, -((pk_c - eq_c) / pk_c * 100.0), linewidth=lw * 0.9, color=colors.get(k), label=f"{k} cDD={cdd:.2f}%")

    for ax in (ax1, ax2):
        ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0)
        ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0)
        ax.grid(alpha=0.25)

    ax1.set_title("Phase 11 Switching-Mechanism Meta-Backtest (Real 2004–2026 79 Exact Decimal Sleeves, 4.40B Trials)")
    ax1.set_ylabel("Cumulative Return (% = R)")
    ax1.legend(fontsize=8.0, loc="upper left")
    ax2.axhline(-10.0, color="red", linestyle=":", linewidth=1.2, label="Hard-Truth Prop MaxDD (-10%)")
    ax2.set_ylabel("Compounding Drawdown (%)")
    ax2.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "phase11_champion_challenger_meta_backtest.png", dpi=135)
    plt.close(fig)

    # Chart 2: Probabilistic 5-Regime Simplex & Causal Alpha-Decay Hazard
    d_fl = pd.to_datetime(p11_res["day_ids"] * 86400, unit="s", utc=True)
    probs = np.asarray(p11_res["regime_prob_history"], dtype=np.float64)
    hz_mean = np.asarray(p11_res["decay_hazard_mean_history"], dtype=np.float64)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 0.9]})
    reg_cols = ["#16a34a", "#dc2626", "#64748b", "#f59e0b", "#7c3aed"]
    reg_labels = [PROB_REGIME_NAMES[i] for i in range(5)]
    ax1.stackplot(d_fl, probs.T, labels=reg_labels, colors=reg_cols, alpha=0.80)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel("Regime Probability Simplex")
    ax1.set_title("Phase 11 Causal 5-Regime Probability Simplex (GARCH + BOCPD + Mahalanobis + Online ML) & Decay Hazard")
    ax1.legend(loc="upper left", ncol=5, fontsize=8.0)
    ax1.grid(alpha=0.2)

    ax2.plot(d_fl, hz_mean, color="#0f172a", linewidth=1.2, label="Mean Active Sleeve Decay Hazard")
    ax2.axhline(0.78, color="#dc2626", linestyle="--", linewidth=1.0, label="Demotion Review Threshold (0.78)")
    swap_days = [pd.to_datetime(int(p["day_id"]) * 86400, unit="s", utc=True) for p in p11_res["promotion_proposals"] if p.get("status") == "SHADOW_PROMOTED_PAPER_ONLY"]
    if swap_days:
        ax2.scatter(swap_days, [0.80] * len(swap_days), color="#dc2626", marker="v", s=55, zorder=5, label=f"Challenger Swaps ({len(swap_days)})")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_ylabel("Causal Decay Hazard")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "phase11_probabilistic_regimes_and_decay.png", dpi=135)
    plt.close(fig)

    # Chart 3: Participant Alpha ABM Top Families + Almgren-Chriss Small-Capital Capacity Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    p11_fams = [r for r in part1["family_results"] if r["group"] == "phase11_participant"]
    top_other = [r for r in part1["family_results"] if r["group"] != "phase11_participant"][:6]
    show_rows = sorted(p11_fams + top_other, key=lambda x: x["sharpe"])
    labels = [r["family"][:26] for r in show_rows]
    sh_vals = [r["sharpe"] for r in show_rows]
    bar_cols = ["#7c3aed" if r["group"] == "phase11_participant" else "#64748b" for r in show_rows]
    ax1.barh(labels, sh_vals, color=bar_cols, edgecolor="black", linewidth=0.35)
    ax1.axvline(0.0, color="black", linewidth=0.8)
    ax1.set_title("5-Agent ABM Discovery: Phase 11 Participant (Purple) vs Top Legacy")
    ax1.set_xlabel("ABM Sharpe (Cost-Adjusted)")
    ax1.grid(axis="x", alpha=0.25)

    # Capacity Curve averaged by Asset Class across real 79 sleeves
    cap_df = pd.DataFrame(capacity_rows)
    aum_labels = ["$25k", "$100k", "$1M", "$10M", "$50M", "$500M"]
    imp_cols = ["impact_at_25k_bps", "impact_at_100k_bps", "impact_at_1m_bps", "impact_at_10m_bps", "impact_at_50m_bps", "impact_at_500m_bps"]
    for ac, grp in cap_df.groupby("asset_class"):
        mean_imp = [float(grp[c_i].mean()) for c_i in imp_cols]
        ax2.plot(aum_labels, mean_imp, marker="o", linewidth=1.8, label=f"{ac} (n={len(grp)})")
    ax2.set_title("Almgren-Chriss Market Impact Across AUM (Small-Capital Edge)")
    ax2.set_ylabel("Estimated One-Way Impact (bps)")
    ax2.set_xlabel("Strategy AUM Tier")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase11_participant_alpha_and_capacity.png", dpi=135)
    plt.close(fig)

    # Chart 4: Five Structural Edges Scorecard + Institutional Summary
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    edge_keys = ["information_edge", "analytical_edge", "structural_edge", "capacity_edge", "adaptive_edge"]
    edge_labels = ["Information\nEdge", "Analytical\nEdge", "Structural\nEdge", "Capacity\nEdge", "Adaptive\nEdge"]
    scores = [float(five_edges[k]["score"]) for k in edge_keys]
    e_cols = ["#0ea5e9", "#6366f1", "#10b981", "#f59e0b", "#ec4899"]
    bars = ax.bar(edge_labels, scores, color=e_cols, edgecolor="black", linewidth=0.5, width=0.58)
    for b, sc in zip(bars, scores):
        ax.text(b.get_x() + b.get_width() / 2.0, sc + 2.0, f"{sc:.1f}/100", ha="center", fontweight="bold", fontsize=9.5)
    ax.axhline(float(five_edges["composite_edge_score"]), color="#0f172a", linestyle="--", linewidth=1.2, label=f"Composite Score: {five_edges['composite_edge_score']:.1f}/100")
    ax.set_ylim(0.0, 112.0)
    ax.set_ylabel("Score (0–100)")
    ax.set_title("Phase 11 Five Structural Edges Scorecard (Hedge Fund Blueprint)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "phase11_five_edges_scorecard.png", dpi=135)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p8_sum = json.loads((ROOT / "deliverables" / "phase8" / "phase8_validation_summary.json").read_text(encoding="utf-8"))
    p10_sum = json.loads((ROOT / "deliverables" / "phase10" / "phase10_validation_summary.json").read_text(encoding="utf-8"))
    legacy_trials = int(p10_sum["cumulative_exact_backtests"]["total"])

    print("=== PART 1: 5-AGENT ABM + 43-FAMILY DISCOVERY + DOUBLE-ML + SYMBOLIC CAUSAL ===")
    part1 = _run_abm_alpha_discovery_part(all_43_count_target=43)
    total_trials = legacy_trials + int(part1["abm_discovery_evals"])
    print(
        f"  ABM bars={part1['abm_n_bars']}, forced_liq_events={part1['abm_forced_liq_events']}, "
        f"families={part1['n_families_evaluated']}, Dec-vs-C max|diff|={part1['phase11_exact_vs_c_max_diff_r']:.2e}, "
        f"verified_causal_drivers={part1['n_verified_causal_drivers']}"
    )

    print("\n=== PART 2: REAL 2004-2026 79-SLEEVE CHAMPION-CHALLENGER META-BACKTEST ===")
    daily_1x, daily_15x, start_days, sleeve_classes, sleeve_meta, all_trade_r = _load_79_exact_decimal_sleeves()
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    if not fred_path.exists():
        try:
            import urllib.request
            urllib.request.urlopen("https://fred.stlouisfed.org", timeout=1.5).close()
            from xau_factory.data.ingest_fred import build_fred_causal_parquet
            print("  Attempting fast causal FRED macro fetch...")
            build_fred_causal_parquet(ROOT / "data" / "raw" / "fred", fred_path)
        except Exception as exc:
            print(f"  [FRED] Unavailable offline/blocked ({exc}); continuing with price-only regime simplex.")
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    schedule, disc_cols, disc_w0 = _build_wfo_schedule_from_p8(daily_1x, p8_sum, start_days)

    print(f"  Loaded {daily_1x.shape[1]} Exact Decimal sleeves across {daily_1x.shape[0]} UTC days | FRED cached={fred_df is not None}")

    meta_res = run_switching_mechanism_meta_backtest(
        daily_df=daily_1x,
        roster_schedule=schedule,
        active_start_days=start_days,
        macro_df_causal=fred_df,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_15x,
        frozen_cols=disc_cols,
        frozen_w0=disc_w0,
        enable_intra_year_challenger_swap=True,
        review_step_days=252,
        max_corr=0.28,
        eta=5.0,
        target_ann_vol=0.278,
        max_scale=6.5,
        obs_per_year_est=330.0,
        pause_next_day_thresh=-0.03,
        decay_weight_damp=0.08,
        crisis_throttle_strength=0.15,
    )
    meta_c15 = run_switching_mechanism_meta_backtest(
        daily_df=daily_15x,
        roster_schedule=schedule,
        active_start_days=start_days,
        macro_df_causal=fred_df,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_15x,
        frozen_cols=disc_cols,
        frozen_w0=disc_w0,
        enable_intra_year_challenger_swap=True,
        review_step_days=252,
        max_corr=0.28,
        eta=5.0,
        target_ann_vol=0.278,
        max_scale=6.5,
        obs_per_year_est=330.0,
        pause_next_day_thresh=-0.03,
        decay_weight_damp=0.08,
        crisis_throttle_strength=0.15,
    )

    fl_key = "PHASE11_CHAMPION_CHALLENGER_EXP3"
    p11_res = meta_res["variants"][fl_key]
    p11_c15 = meta_c15["variants"][fl_key]
    fl_ret = p11_res["daily_returns"]
    fl_dids = p11_res["day_ids"]

    # Splits
    disc_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // NS_PER_DAY)
    full_u_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // NS_PER_DAY)
    val_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // NS_PER_DAY)
    dm = fl_dids <= disc_cut
    dum = (fl_dids >= full_u_start) & (fl_dids <= disc_cut)
    vm = (fl_dids > disc_cut) & (fl_dids <= val_end)
    hm = fl_dids > val_end

    splits = {
        "discovery": _split_stats(fl_ret[dm], fl_dids[dm]),
        "discovery_full_universe_2017_2021": _split_stats(fl_ret[dum], fl_dids[dum]),
        "validation_2022_2023_10thgen": _split_stats(fl_ret[vm], fl_dids[vm]),
        "holdout_2024_2026_10thgen": _split_stats(fl_ret[hm], fl_dids[hm]),
    }

    # PBO strictly inside Discovery on initial roster
    long_cut = int(pd.Timestamp("2006-01-01", tz="UTC").value // NS_PER_DAY)
    long_cols = [c for c in disc_cols if start_days.get(c, 10**9) <= long_cut]
    pbo_long = cpcv_pbo(daily_1x.loc[daily_1x.index <= disc_cut, long_cols].to_numpy(np.float64), n_splits=8, purge_days=5) if len(long_cols) >= 2 else {"pbo": 1.0}
    dsr_disc = psr_and_dsr(fl_ret[dm], n_trials=total_trials, periods_per_year=splits["discovery"]["obs_per_year"])
    boot_ci = block_bootstrap_ci(fl_ret, n_draws=2000, block_len=20, seed=2026)

    # Almgren-Chriss capacity across all 79 real sleeves
    capacity_rows = [
        estimate_strategy_capacity_and_small_cap_edge(
            net_r_total=m["net_r_1x"],
            n_trades=m["n_trades"],
            elapsed_years=m["elapsed_years"],
            symbol=m["symbol"],
            asset_class=m["asset_class"],
            avg_hold_bars=m["avg_hold_bars"],
            tf_minutes=int(ALL_TIMEFRAMES.get(m["timeframe"], 60)),
        )
        for m in sleeve_meta.values()
    ]
    cap_df = pd.DataFrame(capacity_rows)
    cap_summary = {
        "max_capacity_usd": round(float(cap_df["max_capacity_usd"].median()), 2),
        "estimated_portfolio_capacity_usd": round(float(cap_df["max_capacity_usd"].median()), 2),
        "small_cap_advantage_score": round(float(cap_df["small_cap_advantage_score"].mean()), 4),
        "mean_edge_retention_100k": round(float(cap_df["edge_retention_at_100k"].mean()), 4),
        "mean_edge_retention_500m": round(float(cap_df["edge_retention_at_500m"].mean()), 4),
    }

    # Institutional 13 metrics
    active_last_cols = [c for c in p11_res["weight_history"].columns if p11_res["weight_history"][c].iloc[-1] > 1e-6]
    if len(active_last_cols) < 2:
        active_last_cols = disc_cols
    metrics_13 = compute_institutional_13_metrics(
        daily_returns=fl_ret,
        day_ids=fl_dids,
        n_trials=total_trials,
        active_sleeve_returns=daily_1x[active_last_cols],
        pbo_val=float(pbo_long["pbo"]),
        capacity_summary=cap_summary,
        trade_r_values=np.asarray(all_trade_r, dtype=np.float64),
    )

    # Adversarial game-theory stress test using exact same-path 1.5x transaction cost drag
    w_mat = p11_res["weight_history"].reindex(columns=daily_1x.columns).fillna(0.0).to_numpy(np.float64)
    diff_mat = np.maximum(0.0, daily_1x.to_numpy(np.float64) - daily_15x.to_numpy(np.float64))
    same_path_cost_delta = np.sum(w_mat * diff_mat, axis=1) * p11_res["scales"]
    aligned_c15_ret = fl_ret - same_path_cost_delta
    adv_stress = adversarial_game_theory_stress_test(
        daily_returns=fl_ret,
        daily_returns_cost15x=aligned_c15_ret,
        n_draws=250,
        seed=2026,
    )

    # Five Structural Edges scorecard
    five_edges = compute_five_edges_scorecard(
        metrics_13=metrics_13,
        n_data_sources=16,
        n_strategy_families=43,
        n_causal_drivers_verified=part1["n_verified_causal_drivers"],
        small_cap_advantage_score=cap_summary["small_cap_advantage_score"],
        meta_uplift_sharpe=float(meta_res["uplift_vs_frozen"]["sharpe_delta"]),
        challenger_win_rate=meta_res["challenger_promotion_win_rate"],
        adversarial_survival_score=float(adv_stress["adversarial_survival_score"]),
        n_uncorrelated_bets=metrics_13["effective_n_uncorrelated_bets"],
    )

    # Governance verification (confirm live mutation is blocked without human token!)
    gov = ChampionChallengerGovernance()
    gov_blocked_check = False
    try:
        gov.request_live_deployment(
            proposal=gov.evaluate_shadow_promotion(
                day_id=int(fl_dids[-1]),
                demoted_champion="DEMO_C",
                promoted_challenger="DEMO_K",
                champion_decay_hazard=0.85,
                champion_t126_sharpe=-0.7,
                challenger_t63_sharpe=0.9,
                challenger_exp_sharpe=0.8,
                challenger_max_corr=0.15,
                challenger_cost15_ok=True,
            ),
            gate_results={
                "dsr_ge_min": True, "pbo_le_max": True, "cost_1_5x_positive": True,
                "cvar_95_within_limit": True, "corr_below_max": True,
                "adversarial_gate_passed": True, "paper_shadow_days_met": True,
            },
            human_approval_token=None,
        )
    except PermissionError:
        gov_blocked_check = True

    live_card = build_live_governance_and_regime_card(daily_1x, macro_df_causal=fred_df, active_sleeves=active_last_cols)

    # Rolling Prop-Firm Challenges
    challenges = {
        "discovery": {"static": run_rolling_prop_challenge(fl_ret[dm], trailing=False), "trailing": run_rolling_prop_challenge(fl_ret[dm], trailing=True)},
        "validation": {"static": run_rolling_prop_challenge(fl_ret[vm], trailing=False), "trailing": run_rolling_prop_challenge(fl_ret[vm], trailing=True)},
        "holdout": {"static": run_rolling_prop_challenge(fl_ret[hm], trailing=False), "trailing": run_rolling_prop_challenge(fl_ret[hm], trailing=True)},
    }

    # Hard-truth gates
    p11_res["summary"]["years_ge_30r"] = int(sum(1 for yr in p11_res["annual_years"] if yr["fixed_return_pct"] >= 30.0))
    checks = {
        "phase11_exact_decimal_reconciled": part1["phase11_exact_vs_c_max_diff_r"] < 1e-6,
        "sharpe_ge_1_5_full": p11_res["summary"]["sharpe_ddof1"] >= 1.5,
        "annual_return_ge_30r_full": p11_res["summary"]["mean_annual_return_fixed_pct"] >= 30.0,
        "max_dd_le_10pct_full": p11_res["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
        "max_dd_compounding_le_10pct_full": p11_res["summary"]["max_dd_pct_compounding"] <= 10.0,
        "worst_day_gt_minus_5pct": p11_res["summary"]["worst_day_pct"] > -5.0,
        "val_2022_2023_positive": splits["validation_2022_2023_10thgen"]["total_return_pct"] > 0.0,
        "holdout_2024_2026_positive": splits["holdout_2024_2026_10thgen"]["total_return_pct"] > 0.0,
        "cost_1_5x_positive": p11_c15["summary"]["total_return_fixed_pct"] > 0.0,
        "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
        "pbo_le_0_30": pbo_long["pbo"] <= 0.30,
        "adversarial_gate_passed": bool(adv_stress["passed_adversarial_gate"]),
        "autonomous_live_mutation_blocked": gov_blocked_check,
    }
    status = "PHASE11_CANDIDATE_FOR_PAPER_FORWARD" if all(checks.values()) else "REJECTED_RESEARCH_ONLY"

    _plot_all_phase11_charts(OUT_DIR, meta_res, p11_res, p11_c15, part1, capacity_rows, five_edges)

    out_summary = {
        "status": status,
        "oos_note": "10th_generation_oos_after_v1_to_v10 (NOT virgin holdout; strictly PAPER_ONLY forward validation required!)",
        "flagship_router": fl_key,
        "data_source_mode": "exact_decimal_79_sleeve_ledgers_plus_fred" if fred_df is not None else "exact_decimal_79_sleeve_ledgers_no_fred_offline",
        "cumulative_exact_backtests": {
            **p10_sum["cumulative_exact_backtests"],
            "phase11_abm_discovery": int(part1["abm_discovery_evals"]),
            "total": int(total_trials),
        },
        "checks": checks,
        "passed_gates": int(sum(checks.values())),
        "total_gates": int(len(checks)),
        "failed_gates": [k for k, v in checks.items() if not v],
        "meta_backtest": {
            "comparison_table": meta_res["comparison_table"],
            "comparison_table_cost_1_5x": meta_c15["comparison_table"],
            "uplift_vs_frozen": meta_res["uplift_vs_frozen"],
            "uplift_vs_naive_switcher": meta_res["uplift_vs_naive_switcher"],
            "uplift_vs_phase10": meta_res["uplift_vs_phase10"],
            "challenger_swaps": int(p11_res["challenger_swaps"]),
            "challenger_promotion_win_rate": meta_res["challenger_promotion_win_rate"],
            "challenger_promotion_wins": meta_res["challenger_promotion_wins"],
            "challenger_promotion_evaluated": meta_res["challenger_promotion_evaluated"],
            "meta_verdict": meta_res["meta_verdict"],
            "promotion_proposals": p11_res["promotion_proposals"],
        },
        "flagship_splits": splits,
        "flagship_cost_1_5x_summary": p11_c15["summary"],
        "institutional_13_metrics": metrics_13,
        "five_edges_scorecard": five_edges,
        "adversarial_game_theory_stress": adv_stress,
        "capacity_summary": cap_summary,
        "capacity_by_class": cap_df.groupby("asset_class")[
            ["impact_at_100k_bps", "impact_at_10m_bps", "impact_at_500m_bps", "max_capacity_usd", "small_cap_advantage_score"]
        ].mean().round(4).to_dict(orient="index"),
        "dsr_discovery": dsr_disc,
        "pool_cpcv_pbo_long": pbo_long,
        "block_bootstrap_ci": boot_ci,
        "prop_challenges": challenges,
        "part1_abm_alpha_discovery": part1,
        "cadence_operating_model": CADENCE_OPERATING_MODEL,
        "live_governance_card": live_card,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (OUT_DIR / "phase11_validation_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.DataFrame(p11_res["annual_years"]).to_csv(OUT_DIR / "phase11_flagship_annual_returns.csv", index=False)

    # Generate concise Turkish + institutional Markdown report
    rep_lines = [
        "# PROJECT XAU — Phase 11: Adaptive Alpha Discovery & Champion–Challenger Raporu",
        "",
        f"- **Durum**: `{status}` (`{out_summary['passed_gates']}/{out_summary['total_gates']}` hard-truth kapı geçti; başarısız: `{out_summary['failed_gates']}`)",
        f"- **Toplam Kümülatif Backtest (N_trials)**: `{total_trials:,}` (4.40B gerçek + `{part1['abm_discovery_evals']}` Phase 11 ABM keşfi)",
        f"- **Veri Modu**: `{out_summary['data_source_mode']}` (`{daily_1x.shape[1]}` Exact Decimal sleeve × `{daily_1x.shape[0]}` UTC gün)",
        f"- **Yönetişim Güvenliği**: `PAPER_ONLY` | Otonom canlı kod değişikliği engelli: `{gov_blocked_check}`",
        "",
        "## 1. Strateji Değiştirme Mekanizması Meta-Backtesti (2004–2026)",
        "| Varyant | Mean R/y | Sharpe | CompDD % | Peak2Trough DD % | Worst Day % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rk, s in meta_res["comparison_table"].items():
        rep_lines.append(
            f"| `{rk}` | {s['mean_annual_return_fixed_pct']:+.2f} | {s['sharpe_ddof1']:+.2f} | "
            f"{s['max_dd_pct_compounding']:.2f}% | {s['max_dd_pct_peak_to_trough']:.2f}% | {s['worst_day_pct']:+.2f}% |"
        )
    rep_lines += [
        "",
        f"- **Meta Verdict**: `{meta_res['meta_verdict']}` | Challenger Swap Sayısı: `{p11_res['challenger_swaps']}` | "
        f"Promotion Win-Rate (126g ileri): `{meta_res['challenger_promotion_win_rate']}` ({meta_res['challenger_promotion_wins']}/{meta_res['challenger_promotion_evaluated']})",
        f"- **Frozen Kontrol'e göre Fark**: Sharpe `{meta_res['uplift_vs_frozen']['sharpe_delta']:+.3f}`, Annual R `{meta_res['uplift_vs_frozen']['mean_annual_return_fixed_pct_delta']:+.2f}%`",
        f"- **Naive Greedy Switcher'a göre Fark**: Sharpe `{meta_res['uplift_vs_naive_switcher']['sharpe_delta']:+.3f}`, Annual R `{meta_res['uplift_vs_naive_switcher']['mean_annual_return_fixed_pct_delta']:+.2f}%`",
        "",
        "## 2. 13 Kurumsal Metrik (`PHASE11_CHAMPION_CHALLENGER_EXP3`)",
        "| Metrik | Değer |",
        "|---|---:|",
    ]
    for mk in (
        "cagr_comp_pct", "mean_annual_return_fixed_pct", "sharpe_ratio", "sortino_ratio",
        "calmar_comp", "max_dd_compounding_pct", "profit_factor", "expectancy_daily_pct",
        "expectancy_trade_r", "cvar_95_daily_pct", "cvar_99_daily_pct",
        "deflated_sharpe_ratio", "pbo", "mean_pairwise_sleeve_corr",
        "effective_n_uncorrelated_bets", "estimated_portfolio_capacity_usd",
        "small_cap_advantage_score", "alpha_half_life_days", "performance_decay_alert",
    ):
        rep_lines.append(f"| `{mk}` | `{metrics_13.get(mk)}` |")

    rep_lines += [
        "",
        "## 3. 5 Yapısal Avantaj (Five Structural Edges) Skorkartı",
        "| Avantaj | Skor (0–100) | Kanıt |",
        "|---|---:|---|",
    ]
    for ek in ("information_edge", "analytical_edge", "structural_edge", "capacity_edge", "adaptive_edge"):
        ev = five_edges[ek]
        rep_lines.append(f"| `{ek}` | **{ev['score']:.1f}** | {ev['evidence']} |")
    rep_lines.append(f"| **`composite_edge_score`** | **{five_edges['composite_edge_score']:.1f}** | Beş yapısal avantaj ortalaması |")

    rep_lines += [
        "",
        "## 4. Adversarial Oyun Teorisi Stres Testi",
        f"- **Nash Equilibrium Sharpe**: `{adv_stress['nash_equilibrium_sharpe']}` | **Survival Score**: `{adv_stress['adversarial_survival_score']}` | **Gate Passed**: `{adv_stress['passed_adversarial_gate']}`",
        "| Senaryo | Sharpe | Total Ret % | CompDD % |",
        "|---|---:|---:|---:|",
    ]
    for sk, sv in adv_stress["scenarios"].items():
        rep_lines.append(f"| `{sk}` | {sv['sharpe']:+.2f} | {sv['total_return_pct']:+.1f}% | {sv['max_dd_compounding_pct']:.2f}% |")

    rep_lines += [
        "",
        "## 5. ABM Katılımcı Davranışı, 43-Aile Parity & Double-ML Nedensellik",
        f"- **ABM Bar**: `{part1['abm_n_bars']}` | Zorunlu Likidasyon Akışı Bar: `{part1['abm_forced_liq_events']}` | Stop-Hunt Bar: `{part1['abm_stop_hunt_bars']}`",
        f"- **Exact Decimal vs C AVX-512 Maks |ΔR| (6 Yeni Aile)**: `{part1['phase11_exact_vs_c_max_diff_r']:.2e}`",
        f"- **Doğrulanan Nedensel Sürücüler (Double-ML + Sembolik)**: `{part1['n_verified_causal_drivers']}`",
        "| Değişken | Raw β | Causal θ | t-stat | Retention | Env Invariance | Mekanizma |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for fn, rp in part1["double_ml_reports"].items():
        rep_lines.append(
            f"| `{fn}` | {rp['raw_beta']:+.5f} | {rp['theta_causal']:+.5f} | {rp['t_stat']:+.2f} | "
            f"{rp['retention_ratio']:.2f} | {rp['env_invariance_score']:.2f} | `{rp['causal_mechanism']}` |"
        )

    rep_lines += [
        "",
        "## 6. Görseller",
        "- `phase11_champion_challenger_meta_backtest.png`",
        "- `phase11_probabilistic_regimes_and_decay.png`",
        "- `phase11_participant_alpha_and_capacity.png`",
        "- `phase11_five_edges_scorecard.png`",
    ]
    (OUT_DIR / "PHASE11_HEDGE_FUND_ARCHITECTURE_REPORT.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 11 COMPLETE in {out_summary['elapsed_sec']}s | VERDICT: {status} ({out_summary['passed_gates']}/{out_summary['total_gates']}) ===")
    for rk, s in meta_res["comparison_table"].items():
        print(
            f"  [{rk:33s}] {s['mean_annual_return_fixed_pct']:+6.2f}R/y Sh={s['sharpe_ddof1']:+5.2f} "
            f"DD_p2t={s['max_dd_pct_peak_to_trough']:5.2f}% CompDD={s['max_dd_pct_compounding']:5.2f}% "
            f"WD={s['worst_day_pct']:+6.2f}%"
        )
    print(f"  Val 2022-23={splits['validation_2022_2023_10thgen']['total_return_pct']:+.2f}% | Hold 2024-26={splits['holdout_2024_2026_10thgen']['total_return_pct']:+.2f}% | c1.5x={p11_c15['summary']['total_return_fixed_pct']:+.1f}%")
    print(f"  DSR_disc={dsr_disc['dsr']:.5f} | PBO={pbo_long['pbo']:.4f} | Adv={adv_stress['adversarial_survival_score']:.3f} (pass={adv_stress['passed_adversarial_gate']})")
    print(f"  5-Edge Composite={five_edges['composite_edge_score']:.1f}/100 | Swaps={p11_res['challenger_swaps']} (win={meta_res['challenger_promotion_win_rate']})")
    print(f"  Failed gates: {out_summary['failed_gates']}")


if __name__ == "__main__":
    main()
