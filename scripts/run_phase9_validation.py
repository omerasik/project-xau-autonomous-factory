"""Phase 9 — Autonomous Market-Reading Brain Validation (4.40B Trials, 11-Gate Hard-Truth Check).

Uses the exact 4.404B-trial Discovery WFO cache (`artifacts/phase8_stage1_cache.pkl`),
reconciles 100% of 76 unique WFO union sleeves via Exact Decimal == C, pre-locks
`PHASE9_AUTONOMOUS_BRAIN` BEFORE OOS evaluation, and runs ALL 4 routers on `1.0x`
and `1.5x` costs under the UNRELAXED 11-GATE HARD-TRUTH SCORECARD.
"""

from __future__ import annotations

import gc
import json
import math
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.adaptive.phase7_wfo_engine import (
    compute_compounding_dd_metrics,
    simulate_causal_wfo_hybrid_ensemble,
)
from xau_factory.adaptive.phase8_wfo_engine import simulate_causal_wfo_soft_bandit_cash_p8
from xau_factory.adaptive.phase9_autonomous_brain import (
    simulate_phase9_autonomous_brain,
    simulate_phase9_frozen_control,
)
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import BacktestResult
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.portfolio.prop_portfolio import (
    align_sleeve_daily_returns,
    get_sleeve_start_days,
    run_rolling_prop_challenge,
)
from xau_factory.validation.scientific_suite import block_bootstrap_ci, cpcv_pbo, psr_and_dsr

OUT_DIR = ROOT / "deliverables" / "phase9"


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


def _compute_comp_dd_series(port_ret: np.ndarray) -> np.ndarray:
    eq_c = np.cumprod(np.maximum(1.0 + np.asarray(port_ret, dtype=np.float64), 1e-6))
    pk_c = np.maximum.accumulate(np.maximum(eq_c, 1.0))
    return (pk_c - eq_c) / pk_c * 100.0


def _plot_phase9_charts(
    out_dir: Path,
    routers: dict[str, dict[str, Any]],
    flagship_key: str,
    challenges_fl: dict[str, dict[str, Any]],
    p7_sum: dict[str, Any] | None,
    p8_sum: dict[str, Any] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fl = routers[flagship_key]

    # 1. Equity comparison
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        sh = rc["summary"]["sharpe_ddof1"]
        ann = rc["summary"]["mean_annual_return_fixed_pct"]
        cdd = rc["summary"]["max_dd_pct_compounding"]
        lw = 2.2 if k == flagship_key else 1.3
        ax.plot(d_k, (rc["equity_fixed"] / 100_000.0 - 1.0) * 100.0, label=f"{k} (Sh={sh:.2f}, {ann:+.1f}R/y, cDD={cdd:.2f}%)", linewidth=lw)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0, label="WFO Start (2022-01-01)")
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0, label="8th-Gen OOS 2024")
    ax.set_title("Phase 9 Autonomous Market-Reading Brain (4.40B Trials) — Fixed-Base Return (% = R)")
    ax.set_ylabel("Cumulative Return (%) / R")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase9_equity_comparison.png", dpi=135)
    plt.close(fig)

    # 2. Compounding DD
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        dd_c = _compute_comp_dd_series(rc["daily_returns"])
        lw = 2.1 if k == flagship_key else 1.2
        ax.plot(d_k, -dd_c, label=f"{k} (Comp MaxDD={float(np.max(dd_c)):.2f}%)", linewidth=lw)
    ax.axhline(-10.0, color="red", linestyle="--", linewidth=1.0, label="Hard-Truth Prop Max DD (-10%)")
    ax.axhline(-5.8, color="orange", linestyle=":", linewidth=0.9, label="Phase 9 Brake Mid (-5.8%)")
    ax.axhline(-2.8, color="gold", linestyle=":", linewidth=0.9, label="Phase 9 Brake Start (-2.8%)")
    ax.set_ylabel("True Compounding Drawdown (%)")
    ax.set_title("Phase 9 Scale-Invariant Multiplicative Compounding Drawdown (2004–2026, Unclipped)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "phase9_compounding_dd_control.png", dpi=135)
    plt.close(fig)

    # 3. Annual R bars
    ay = fl["annual_years"]
    yrs = [r["year"] for r in ay]
    vals = [r["fixed_return_pct"] for r in ay]
    cols = ["#16a34a" if v >= 30.0 else ("#3b82f6" if v > 0 else "#dc2626") for v in vals]
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.bar(yrs, vals, color=cols, edgecolor="black", linewidth=0.35)
    ax.axhline(30.0, color="green", linestyle="--", linewidth=1.1, label="30R / 30% Annual Target")
    ax.axhline(0.0, color="black", linewidth=0.8)
    for x_i, v_i in zip(yrs, vals):
        ax.text(x_i, v_i + (1.4 if v_i >= 0 else -3.0), f"{v_i:+.0f}", ha="center", fontsize=6.5)
    ax.set_title(f"Phase 9 Flagship ({flagship_key}) — Calendar-Year Return (% = R at 1% Base)")
    ax.set_ylabel("Fixed-Base Annual Return (% / R)")
    ax.set_xticks(yrs); ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase9_annual_r_30r_target.png", dpi=135)
    plt.close(fig)

    # 4. Prop Challenge comparison Phase 7 vs 8 vs 9
    splits = ["discovery", "validation", "holdout"]
    x = np.arange(len(splits))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.6, 4.7))
    p7_s = [p7_sum["prop_challenges_all_routers"]["PHASE7_WFO_COV_EXP3"][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p7_sum else [0.0, 0.0, 0.0]
    p8_s = [p8_sum["prop_challenges_all_routers"]["PHASE8_WFO_COV_EXP3"][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p8_sum else [0.0, 0.0, 0.0]
    p9_s = [challenges_fl[s]["static"]["p1_p2_pass_rate_pct"] for s in splits]
    p9_t = [challenges_fl[s]["trailing"]["p1_p2_pass_rate_pct"] for s in splits]
    ax.bar(x - 1.5 * w, p7_s, width=w, label="Phase 7 WFO Static", color="#94a3b8", edgecolor="black", linewidth=0.3)
    ax.bar(x - 0.5 * w, p8_s, width=w, label="Phase 8 WFO Static", color="#60a5fa", edgecolor="black", linewidth=0.3)
    ax.bar(x + 0.5 * w, p9_s, width=w, label="Phase 9 Brain Static", color="#1d4ed8", edgecolor="black", linewidth=0.3)
    ax.bar(x + 1.5 * w, p9_t, width=w, label="Phase 9 Brain Trailing", color="#10b981", edgecolor="black", linewidth=0.3)
    ax.set_xticks(x); ax.set_xticklabels(["Discovery\n(2004–2021)", "8th-Gen OOS\n(2022–2023)", "8th-Gen OOS\n(2024–2026)"])
    ax.set_ylabel("FTMO/FundedNext P1+P2 Pass Rate (%)")
    ax.set_ylim(0, 108)
    for i in range(len(splits)):
        ax.text(x[i] - 1.5 * w, p7_s[i] + 1.5, f"{p7_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] - 0.5 * w, p8_s[i] + 1.5, f"{p8_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] + 0.5 * w, p9_s[i] + 1.5, f"{p9_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] + 1.5 * w, p9_t[i] + 1.5, f"{p9_t[i]:.0f}%", ha="center", fontsize=7.0)
    ax.set_title("Rolling $100k Prop Challenge Pass Rates — Phase 7 vs Phase 8 vs Phase 9")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase9_prop_challenges.png", dpi=135)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None

    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    campaign_ids = (
        "project_xau_v1", "project_xau_multi_v2", "project_xau_phase3_scalp",
        "project_xau_phase3_plateau", "project_xau_phase3_evolution",
        "project_xau_phase4_alphas", "project_xau_phase5_alphas",
        "project_xau_colab_gpu_v4", "project_xau_phase6_fine", "project_xau_colab_gpu_v6",
    )
    counts_by_campaign = {cid: int(ledger.cumulative_counts(cid)["exact_backtests"]) for cid in campaign_ids}
    total_n_trials = max(sum(counts_by_campaign.values()), 1)

    cache_path = ROOT / "artifacts" / "phase8_stage1_cache.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing {cache_path}")
    with open(cache_path, "rb") as fh:
        st1 = pickle.load(fh)
    disc_survivors = st1["disc_survivors"]
    disc_assets = st1["disc_assets"]
    disc_sel = st1["disc_sel"]
    disc_w0 = st1["disc_w0"]
    disc_daily_active = st1["disc_daily_active"]
    roster_schedule = st1["roster_schedule"]
    wfo_audits = st1["wfo_audits"]
    union_sleeves = st1["union_sleeves"]

    ledger.record_window_open("PHASE9_EVAL_2022_2023", "PHASE9_AUTONOMOUS", "8th_generation_oos_after_v1_to_v8", {"n_sleeves": len(union_sleeves)})
    ledger.record_window_open("PHASE9_EVAL_2024_2026", "PHASE9_AUTONOMOUS", "8th_generation_oos_after_v1_to_v8", {"n_sleeves": len(union_sleeves)})

    print(f"=== PHASE 9 AUTONOMOUS BRAIN | TRUE N_trials = {total_n_trials:,} | Reconciling {len(union_sleeves)} sleeves ===")

    full_exact: dict[str, BacktestResult] = {}
    full_c15: dict[str, BacktestResult] = {}
    sleeve_classes: dict[str, str] = {}
    sel_by_sym: dict[str, list[str]] = {}
    for nm in union_sleeves:
        sel_by_sym.setdefault(disc_assets[nm], []).append(nm)

    reconciled_count = 0
    for sym, nms in sel_by_sym.items():
        spec = ASSET_SPECS[sym]
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        b_ts = raw["ts_ns"].to_numpy(np.int64); b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64); b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64); b_v = raw["volume"].to_numpy(np.float64)
        del raw
        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        cm15 = type(spec.cost_model)(**{**asdict(spec.cost_model), "cost_multiplier": 1.5})
        banks_cache = {}
        for nm in nms:
            sv = disc_survivors[nm]
            tf = sv["timeframe"]
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                banks_cache[tf] = build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3), htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist)
            bank = banks_cache[tf]
            g = StrategyGenome.from_dict(sv["genome"]).finalize()
            g.risk_management["leverage"] = spec.leverage
            g.risk_management["min_sl_dist"] = spec.min_sl_dist
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
            sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None
            dec = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            cc = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            c15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            diff = abs(dec.total_net_r - cc.total_net_r)
            if not ((dec.n_trades == cc.n_trades) and (diff < 1e-5)):
                raise RuntimeError(f"RECONCILIATION FAILED {nm}")
            reconciled_count += 1
            full_exact[nm] = dec
            full_c15[nm] = c15
            sleeve_classes[nm] = spec.asset_class
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    full_daily = align_sleeve_daily_returns(full_exact, mask_pre_start=False)
    full_daily_c15 = align_sleeve_daily_returns(full_c15, mask_pre_start=False)
    all_day_ids = full_daily.index.to_numpy(np.int64)
    active_start_days = get_sleeve_start_days(full_exact)

    def _run_all_4(ddf: pd.DataFrame) -> dict[str, dict[str, Any]]:
        r_brain = simulate_phase9_autonomous_brain(
            ddf, roster_schedule, active_start_days, fred_df, sleeve_classes,
            eta=5.0, target_ann_vol=0.275, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
        )
        r_bandit = simulate_causal_wfo_soft_bandit_cash_p8(
            ddf, roster_schedule, active_start_days, fred_df, sleeve_classes,
            target_ann_vol=0.275, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
        )
        r_frozen = simulate_phase9_frozen_control(
            ddf, disc_sel, disc_w0, active_start_days, fred_df, sleeve_classes,
            eta=5.0, target_ann_vol=0.275, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
        )
        r_hybrid = simulate_causal_wfo_hybrid_ensemble(r_brain, r_bandit, w_a=0.75)
        return {
            "PHASE9_AUTONOMOUS_BRAIN": r_brain,
            "PHASE9_SOFT_BANDIT_CASH": r_bandit,
            "PHASE9_FROZEN_CONTROL": r_frozen,
            "PHASE9_HYBRID_ENSEMBLE": r_hybrid,
        }

    routers = _run_all_4(full_daily)
    routers_c15 = _run_all_4(full_daily_c15)

    flagship_key = "PHASE9_AUTONOMOUS_BRAIN"
    fl = routers[flagship_key]
    fl_ret = fl["daily_returns"]
    fl_c15 = routers_c15[flagship_key]

    disc_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // 86_400_000_000_000)
    full_u_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // 86_400_000_000_000)
    val_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // 86_400_000_000_000)
    d_m = all_day_ids <= disc_cut

    long_cut = int(pd.Timestamp("2006-01-01", tz="UTC").value // 86_400_000_000_000)
    long_cols = [nm for nm in disc_sel if active_start_days.get(nm, 10**9) <= long_cut]
    pbo_long = cpcv_pbo(full_daily.iloc[d_m][long_cols].to_numpy(np.float64), n_splits=8, purge_days=5) if len(long_cols) >= 2 else {"pbo": 1.0}
    disc_ov_df = disc_daily_active.loc[disc_daily_active.index >= full_u_start, disc_sel].fillna(0.0)
    pbo_overlap = cpcv_pbo(disc_ov_df.to_numpy(np.float64), n_splits=6, purge_days=5) if len(disc_ov_df) >= 120 else {"pbo": 1.0}

    router_splits: dict[str, dict[str, Any]] = {}
    challenges_all: dict[str, dict[str, Any]] = {}
    router_gate_counts: dict[str, dict[str, Any]] = {}
    router_c15_sums: dict[str, dict[str, Any]] = {}

    for rk, rv in routers.items():
        rr = rv["daily_returns"]
        rd = rv["day_ids"]
        dm_r = rd <= disc_cut; dum_r = (rd >= full_u_start) & (rd <= disc_cut)
        vm_r = (rd > disc_cut) & (rd <= val_end); hm_r = rd > val_end
        rv["summary"]["years_ge_30r"] = int(sum(1 for yr in rv["annual_years"] if yr["fixed_return_pct"] >= 30.0))
        sp = {
            "discovery": _split_stats(rr[dm_r], rd[dm_r]),
            "discovery_full_universe_2017_2021": _split_stats(rr[dum_r], rd[dum_r]),
            "validation_2022_2023_8thgen": _split_stats(rr[vm_r], rd[vm_r]),
            "holdout_2024_2026_8thgen": _split_stats(rr[hm_r], rd[hm_r]),
        }
        router_splits[rk] = sp
        router_c15_sums[rk] = routers_c15[rk]["summary"]
        challenges_all[rk] = {
            "discovery": {"static": run_rolling_prop_challenge(rr[dm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[dm_r], trailing=True)},
            "discovery_full_universe_2017_2021": {"static": run_rolling_prop_challenge(rr[dum_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[dum_r], trailing=True)},
            "validation": {"static": run_rolling_prop_challenge(rr[vm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[vm_r], trailing=True)},
            "holdout": {"static": run_rolling_prop_challenge(rr[hm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[hm_r], trailing=True)},
        }
        dsr_r = psr_and_dsr(rr[dm_r], n_trials=total_n_trials, periods_per_year=sp["discovery"]["obs_per_year"])
        c_r = {
            "all_sleeves_reconciled": reconciled_count == len(union_sleeves),
            "sharpe_ge_1_5_full": rv["summary"]["sharpe_ddof1"] >= 1.5,
            "annual_return_ge_30r_full": rv["summary"]["mean_annual_return_fixed_pct"] >= 30.0,
            "max_dd_le_10pct_full": rv["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
            "max_dd_compounding_le_10pct_full": rv["summary"]["max_dd_pct_compounding"] <= 10.0,
            "worst_day_gt_minus_5pct": rv["summary"]["worst_day_pct"] > -5.0,
            "val_2022_2023_positive": sp["validation_2022_2023_8thgen"]["total_return_pct"] > 0.0,
            "holdout_2024_2026_positive": sp["holdout_2024_2026_8thgen"]["total_return_pct"] > 0.0,
            "cost_1_5x_positive": routers_c15[rk]["summary"]["total_return_fixed_pct"] > 0.0,
            "dsr_disc_ge_0_95": dsr_r["dsr"] >= 0.95,
            "pbo_le_0_30": pbo_long["pbo"] <= 0.30,
        }
        router_gate_counts[rk] = {
            "passed": sum(c_r.values()), "total": len(c_r),
            "failed": [k for k, v in c_r.items() if not v],
            "dsr_disc": round(dsr_r["dsr"], 6),
            "sr_star_ann": dsr_r["sr_star_ann"],
            "cost_1_5x_full_pct": routers_c15[rk]["summary"]["total_return_fixed_pct"],
            "cost_1_5x_comp_dd_pct": routers_c15[rk]["summary"]["max_dd_pct_compounding"],
        }

    dsr_disc = psr_and_dsr(fl_ret[d_m], n_trials=total_n_trials, periods_per_year=router_splits[flagship_key]["discovery"]["obs_per_year"])
    dsr_full = psr_and_dsr(fl_ret, n_trials=total_n_trials, periods_per_year=fl["summary"]["obs_per_year"])
    boot_ci = block_bootstrap_ci(fl_ret, n_draws=5000, block_len=20, seed=2026)

    checks = {
        "all_sleeves_reconciled": reconciled_count == len(union_sleeves),
        "sharpe_ge_1_5_full": fl["summary"]["sharpe_ddof1"] >= 1.5,
        "annual_return_ge_30r_full": fl["summary"]["mean_annual_return_fixed_pct"] >= 30.0,
        "max_dd_le_10pct_full": fl["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
        "max_dd_compounding_le_10pct_full": fl["summary"]["max_dd_pct_compounding"] <= 10.0,
        "worst_day_gt_minus_5pct": fl["summary"]["worst_day_pct"] > -5.0,
        "val_2022_2023_positive": router_splits[flagship_key]["validation_2022_2023_8thgen"]["total_return_pct"] > 0.0,
        "holdout_2024_2026_positive": router_splits[flagship_key]["holdout_2024_2026_8thgen"]["total_return_pct"] > 0.0,
        "cost_1_5x_positive": fl_c15["summary"]["total_return_fixed_pct"] > 0.0,
        "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
        "pbo_le_0_30": pbo_long["pbo"] <= 0.30,
    }
    status = "PHASE9_CANDIDATE_FOR_PAPER_FORWARD" if all(checks.values()) else "REJECTED_RESEARCH_ONLY"

    def _load_json(rel: str) -> dict[str, Any] | None:
        p = ROOT / rel
        return json.loads(p.read_text()) if p.exists() else None

    p7_sum = _load_json("deliverables/phase7/phase7_validation_summary.json")
    p8_sum = _load_json("deliverables/phase8/phase8_validation_summary.json")
    _plot_phase9_charts(OUT_DIR, routers, flagship_key, challenges_all[flagship_key], p7_sum, p8_sum)

    out_summary = {
        "status": status,
        "oos_note": "8th_generation_oos_after_v1_to_v8 (NOT virgin holdout; requires fresh PAPER_ONLY forward test!)",
        "flagship_router": flagship_key,
        "cumulative_exact_backtests": {**counts_by_campaign, "total": total_n_trials},
        "n_union_reconciled_sleeves": reconciled_count,
        "checks": checks,
        "failed_gates": [k for k, v in checks.items() if not v],
        "router_gate_counts": router_gate_counts,
        "routers": {k: {"summary": v["summary"], "annual_years": v["annual_years"], "splits": router_splits[k]} for k, v in routers.items()},
        "routers_cost_1_5x_summaries": router_c15_sums,
        "flagship_cost_1_5x_summary": fl_c15["summary"],
        "prop_challenges_all_routers": challenges_all,
        "dsr_discovery": dsr_disc,
        "dsr_full": dsr_full,
        "pool_cpcv_pbo_long": pbo_long,
        "pool_cpcv_pbo_overlap": pbo_overlap,
        "block_bootstrap_ci": boot_ci,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "phase9_validation_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.DataFrame(fl["annual_years"]).to_csv(OUT_DIR / "phase9_flagship_annual_returns.csv", index=False)

    print(f"\n=== PHASE 9 COMPLETE in {out_summary['elapsed_sec']}s | VERDICT: {status} ===")
    for rk, rv in routers.items():
        s = rv["summary"]
        sp = router_splits[rk]
        gc_r = router_gate_counts[rk]
        print(
            f"  [{rk:26s}] Full={s['mean_annual_return_fixed_pct']:+6.2f}R/y Sh={s['sharpe_ddof1']:+5.2f} "
            f"DD_p2t={s['max_dd_pct_peak_to_trough']:5.2f}% CompDD={s['max_dd_pct_compounding']:5.2f}% "
            f"WD={s['worst_day_pct']:+6.2f}% >=30R:{s['years_ge_30r']}/{s['n_years']} | "
            f"Val={sp['validation_2022_2023_8thgen']['total_return_pct']:+6.2f}% "
            f"Hold={sp['holdout_2024_2026_8thgen']['total_return_pct']:+6.2f}% "
            f"c1.5x={gc_r['cost_1_5x_full_pct']:+6.1f}% | gates={gc_r['passed']}/{gc_r['total']}"
        )
    print(f"  Flagship DSR_disc={dsr_disc['dsr']:.4f} | Failed: {out_summary['failed_gates']}")


if __name__ == "__main__":
    main()
