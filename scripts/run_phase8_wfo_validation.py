"""Phase 8 — 4.40B-Trial Colab v6 + Fine-Sweep Nested Walk-Forward & Compounding-DD Hard-Truth Validation.

Combines ALL 6 Discovery-only candidate pools across 11 real assets:
  - `artifacts/phase3_plateau_checkpoints.sqlite` (25 base families)
  - `artifacts/phase4_alpha_checkpoints.sqlite` (6 Phase 3/4 causal alphas)
  - `artifacts/phase5_alpha_checkpoints.sqlite` (6 Phase 5 macro-crisis & L/S alphas)
  - `artifacts/phase6_gpu_candidates.sqlite` (Colab GPU v4 2D plateaus)
  - `artifacts/phase6_fine_checkpoints.sqlite` (6.43M local AVX-512 fine sweeps)
  - `artifacts/phase8_gpu_v6_candidates.sqlite` (510 Colab GPU v6 class-balanced Round 1-2-3 hits!)

Computes TRUE cumulative `N_trials = 4,403,966,741` (~4.404B) for DSR, pre-locks
`PHASE8_WFO_COV_EXP3` BEFORE OOS evaluation, reconciles 100% of unique WFO union
sleeves Exact Decimal == C, and tests all 4 routers under the UNRELAXED 11-GATE
HARD-TRUTH SCORECARD (`7th_generation_oos_after_v1_v2_v3_v4_v5_v6_v7`).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import pickle
import sqlite3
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
    select_causal_wfo_roster,
    simulate_causal_wfo_hybrid_ensemble,
)
from xau_factory.adaptive.phase8_wfo_engine import (
    simulate_causal_comp_dd_cov_exp3_p8,
    simulate_causal_wfo_cov_exp3_p8,
    simulate_causal_wfo_soft_bandit_cash_p8,
)
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import BacktestResult
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.features.phase3_alphas import PHASE3_ALPHA_NAMES
from xau_factory.features.phase5_alphas import PHASE5_ALPHA_NAMES
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.portfolio.prop_portfolio import (
    align_sleeve_daily_returns,
    fit_inv_vol_weights_discovery,
    get_sleeve_start_days,
    run_rolling_prop_challenge,
)
from xau_factory.search.pbo_optimizer import (
    evaluate_discovery_durability,
    evaluate_long_short_balance_discovery,
    select_balanced_low_pbo_sleeves_discovery,
)
from xau_factory.validation.scientific_suite import block_bootstrap_ci, cpcv_pbo, psr_and_dsr

OUT_DIR = ROOT / "deliverables" / "phase8"
MIN_SWING_TF_MINUTES = 30
GENETIC_THRESHOLDS = (0.9, 1.0, 1.2, 1.5)
WFO_YEARS = (2022, 2023, 2024, 2025, 2026)


def _tf_to_min(tf: str) -> int:
    s = tf.strip().upper()
    if s.endswith("M"):
        return int(s[:-1])
    if s.endswith("H"):
        return int(s[:-1]) * 60
    if s.endswith("D"):
        return int(s[:-1]) * 1440
    return 60


def _load_candidates_from_sqlite(db_path: Path, source_tag: str) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    rows = conn.execute(
        "SELECT genome_id, phase, timeframe, family, score, total_net_r, mean_annual_r, "
        "max_dd_r, n_trades, genome_json, metrics_json FROM candidates ORDER BY score DESC"
    ).fetchall()
    conn.close()
    out: list[dict[str, Any]] = []
    for r in rows:
        gid, phase, tf, fam, score, tot_r, ann_r, mdd_r, n_tr, g_json, m_json = r
        if _tf_to_min(tf) < MIN_SWING_TF_MINUTES:
            continue
        metrics = json.loads(m_json)
        genome = json.loads(g_json)
        sym = str(metrics.get("symbol") or genome.get("risk_management", {}).get("symbol") or gid.split("_")[0])
        if sym not in ASSET_SPECS:
            continue
        if source_tag == "colab_gpu_v6":
            gen_tag = "colab_gpu_v6"
        elif source_tag == "colab_gpu_v4":
            gen_tag = "colab_gpu_v4"
        elif source_tag == "phase6_fine":
            gen_tag = "phase6_fine"
        elif fam in PHASE5_ALPHA_NAMES:
            gen_tag = "phase5_macro6"
        elif fam in PHASE3_ALPHA_NAMES:
            gen_tag = "phase4_alpha6"
        else:
            gen_tag = "phase3_base25"
        out.append({
            "genome_id": gid,
            "symbol": sym,
            "asset_class": ASSET_SPECS[sym].asset_class,
            "source_db": source_tag,
            "alpha_gen": gen_tag,
            "timeframe": tf,
            "family": fam,
            "lookback": genome.get("entry_model", {}).get("lookback"),
            "plateau_score": float(score),
            "genome": genome,
        })
    return out


def _cap_candidate_pool(cands: list[dict[str, Any]], max_per_sym_fam_lb: int = 2, max_per_sym: int = 100) -> list[dict[str, Any]]:
    seen: set[str] = set()
    by_key: dict[tuple[str, str, Any], int] = {}
    by_sym: dict[str, int] = {}
    kept: list[dict[str, Any]] = []

    def _sort_key(c: dict[str, Any]) -> tuple[int, float]:
        prio = 2 if c["source_db"] == "colab_gpu_v6" else (1 if c["source_db"] in ("colab_gpu_v4", "phase6_fine") else 0)
        return (prio, c["plateau_score"])

    for c in sorted(cands, key=_sort_key, reverse=True):
        gid = c["genome_id"]
        if gid in seen:
            continue
        sym, fam, lb = c["symbol"], c["family"], c.get("lookback")
        k = (sym, fam, lb)
        if by_key.get(k, 0) >= max_per_sym_fam_lb or by_sym.get(sym, 0) >= max_per_sym:
            continue
        seen.add(gid)
        by_key[k] = by_key.get(k, 0) + 1
        by_sym[sym] = by_sym.get(sym, 0) + 1
        kept.append(c)
    return kept


def _sharpe_from_res(res: BacktestResult) -> tuple[float, float]:
    dr = res.daily_returns_fixed
    dids = res.daily_day_ids
    if len(dr) < 10:
        return 0.0, 0.25
    sd = float(np.std(dr, ddof=1))
    yrs = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 0.25) if len(dids) > 1 else 0.25
    obs = len(dr) / yrs
    sh = float(np.mean(dr) / sd * math.sqrt(obs)) if sd > 1e-12 else 0.0
    return sh, yrs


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


def _plot_phase8_charts(
    out_dir: Path,
    routers: dict[str, dict[str, Any]],
    flagship_key: str,
    wfo_audits: list[dict[str, Any]],
    pbo_comp_table: dict[str, Any],
    challenges_fl: dict[str, dict[str, Any]],
    p6_sum: dict[str, Any] | None,
    p7_sum: dict[str, Any] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fl = routers[flagship_key]

    # 1. Equity comparison
    fig, ax = plt.subplots(figsize=(12.8, 5.3))
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        sh = rc["summary"]["sharpe_ddof1"]
        ann = rc["summary"]["mean_annual_return_fixed_pct"]
        cdd = rc["summary"]["max_dd_pct_compounding"]
        lw = 2.2 if k == flagship_key else 1.3
        ax.plot(d_k, (rc["equity_fixed"] / 100_000.0 - 1.0) * 100.0, label=f"{k} (Sh={sh:.2f}, {ann:+.1f}R/y, cDD={cdd:.1f}%)", linewidth=lw)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0, label="WFO Start (2022-01-01)")
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0, label="7th-Gen OOS 2024")
    ax.set_title("Phase 8 (4.40B GPU v6 + Nested WFO + Recovery CompDD) — Fixed-Base Return (% = R)")
    ax.set_ylabel("Cumulative Return (%) / R")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6)
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_equity_comparison.png", dpi=135)
    plt.close(fig)

    # 2. Compounding Drawdown
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        dd_c = _compute_comp_dd_series(rc["daily_returns"])
        lw = 2.1 if k == flagship_key else 1.2
        ax.plot(d_k, -dd_c, label=f"{k} (Comp MaxDD={float(np.max(dd_c)):.2f}%)", linewidth=lw)
    ax.axhline(-10.0, color="red", linestyle="--", linewidth=1.0, label="Hard-Truth Prop Max DD (-10%)")
    ax.axhline(-6.0, color="orange", linestyle=":", linewidth=0.9, label="Recovery Brake Mid (-6.0%)")
    ax.axhline(-3.0, color="gold", linestyle=":", linewidth=0.9, label="Recovery Brake Start (-3.0%)")
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel("True Compounding Drawdown (%)")
    ax.set_title("Phase 8 Scale-Invariant Multiplicative Compounding Drawdown (2004–2026, Unclipped)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_compounding_dd_control.png", dpi=135)
    plt.close(fig)

    # 3. Annual R / % bars vs 30R target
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
    ax.set_title(f"Phase 8 Flagship ({flagship_key}) — Calendar-Year Return (% = R at 1% Base)")
    ax.set_ylabel("Fixed-Base Annual Return (% / R)")
    ax.set_xticks(yrs); ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_annual_r_30r_target.png", dpi=135)
    plt.close(fig)

    # 4. WFO annual roster composition & turnover
    cls_names = ["Metals", "FX_Major", "FX_Carry", "US_Index", "Energy", "Crypto"]
    lbls = [str(a["label"]) for a in wfo_audits]
    x = np.arange(len(lbls))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    bottom = np.zeros(len(lbls))
    for cl in cls_names:
        vals_c = np.array([a["class_distribution"].get(cl, 0) for a in wfo_audits], dtype=np.float64)
        ax1.bar(x, vals_c, bottom=bottom, label=cl, edgecolor="black", linewidth=0.3)
        bottom += vals_c
    ax1.set_ylabel("# Selected Sleeves")
    ax1.set_title("Phase 8 Nested WFO Roster Composition & Turnover (Colab v6 4.40B Pool)")
    ax1.legend(ncol=3, fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    turn = [a.get("turnover_pct", 0.0) for a in wfo_audits]
    ax2.bar(x, turn, color="#6366f1", edgecolor="black", linewidth=0.35)
    for i, tv in enumerate(turn):
        ax2.text(i, tv + 1.5, f"{tv:.0f}%", ha="center", fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Turnover (%)")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_wfo_roster_turnover.png", dpi=135)
    plt.close(fig)

    # 5. PBO progression Phase 2 -> 8
    labels = ["P2\nArgmax", "P3\nPlateau", "P4\nLOO", "P5\nBal", "P6\nFine", "P7\nWFO", "P8\nGPUv6"]
    p_vals = [
        float(pbo_comp_table.get("phase2_argmax_long") or 0.9286),
        float(pbo_comp_table.get("phase3_plateau_long") or 0.5857),
        float(pbo_comp_table.get("phase4_final_long") or 0.1714),
        float(pbo_comp_table.get("phase5_final_long") or 0.2429),
        float(pbo_comp_table.get("phase6_final_long") or 0.2429),
        float(pbo_comp_table.get("phase7_disc_long") or 0.1429),
        float(pbo_comp_table.get("phase8_disc_long") or 0.1571),
    ]
    p_cols = ["#dc2626" if v > 0.50 else ("#f59e0b" if v > 0.30 else "#16a34a") for v in p_vals]
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    xs = np.arange(len(labels))
    ax.bar(xs, p_vals, color=p_cols, edgecolor="black", linewidth=0.4)
    ax.axhline(0.30, color="green", linestyle="--", linewidth=1.1, label="Overfitting Gate (PBO ≤ 0.30)")
    ax.axhline(0.25, color="#0d9488", linestyle=":", linewidth=1.0, label="Target (0.25)")
    for i, v in enumerate(p_vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("CPCV PBO (Lower = Better)")
    ax.set_title("CPCV PBO Progression Across Phase 2 → 3 → 4 → 5 → 6 → 7 → 8")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_pbo_progression.png", dpi=135)
    plt.close(fig)

    # 6. Rolling $100k Prop Challenge pass rates
    splits = ["discovery", "validation", "holdout"]
    x = np.arange(len(splits))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.6, 4.7))
    p6_s = [p6_sum["prop_challenges_all_routers"]["PHASE6_COV_VOLTARGET_EXP3"][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p6_sum else [0.0, 0.0, 0.0]
    p7_s = [p7_sum["prop_challenges_all_routers"]["PHASE7_WFO_COV_EXP3"][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p7_sum else [0.0, 0.0, 0.0]
    p8_s = [challenges_fl[s]["static"]["p1_p2_pass_rate_pct"] for s in splits]
    p8_t = [challenges_fl[s]["trailing"]["p1_p2_pass_rate_pct"] for s in splits]
    ax.bar(x - 1.5 * w, p6_s, width=w, label="Phase 6 Cov-EXP3 Static", color="#94a3b8", edgecolor="black", linewidth=0.3)
    ax.bar(x - 0.5 * w, p7_s, width=w, label="Phase 7 WFO Static", color="#60a5fa", edgecolor="black", linewidth=0.3)
    ax.bar(x + 0.5 * w, p8_s, width=w, label="Phase 8 WFO Flagship Static", color="#1d4ed8", edgecolor="black", linewidth=0.3)
    ax.bar(x + 1.5 * w, p8_t, width=w, label="Phase 8 WFO Flagship Trailing", color="#10b981", edgecolor="black", linewidth=0.3)
    ax.set_xticks(x); ax.set_xticklabels(["Discovery\n(2004–2021)", "7th-Gen OOS\n(2022–2023)", "7th-Gen OOS\n(2024–2026)"])
    ax.set_ylabel("FTMO/FundedNext P1+P2 Pass Rate (%)")
    ax.set_ylim(0, 108)
    for i in range(len(splits)):
        ax.text(x[i] - 1.5 * w, p6_s[i] + 1.5, f"{p6_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] - 0.5 * w, p7_s[i] + 1.5, f"{p7_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] + 0.5 * w, p8_s[i] + 1.5, f"{p8_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] + 1.5 * w, p8_t[i] + 1.5, f"{p8_t[i]:.0f}%", ha="center", fontsize=7.0)
    ax.set_title("Rolling $100k Prop Challenge Pass Rates — Phase 6 vs Phase 7 vs Phase 8")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_prop_challenges.png", dpi=135)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None

    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    campaign_ids = (
        "project_xau_v1",
        "project_xau_multi_v2",
        "project_xau_phase3_scalp",
        "project_xau_phase3_plateau",
        "project_xau_phase3_evolution",
        "project_xau_phase4_alphas",
        "project_xau_phase5_alphas",
        "project_xau_colab_gpu_v4",
        "project_xau_phase6_fine",
        "project_xau_colab_gpu_v6",
    )
    counts_by_campaign = {cid: int(ledger.cumulative_counts(cid)["exact_backtests"]) for cid in campaign_ids}
    total_n_trials = max(sum(counts_by_campaign.values()), 1)
    print(f"=== PHASE 8 (4.40B GPU v6 + WFO + COMP-DD) | TRUE N_trials = {total_n_trials:,} ===")

    cache_path = ROOT / "artifacts" / "phase8_stage1_cache.pkl"
    from_cache = "--from-cache" in sys.argv
    stage1_only = "--stage1-only" in sys.argv

    if from_cache and cache_path.exists():
        print(f"[CACHE] Loading Stage 1 WFO cache from {cache_path}...")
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
        gen_counts = st1["gen_counts"]
    else:
        p3_c = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase3_plateau_checkpoints.sqlite", "phase3_base25")
        p4_c = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase4_alpha_checkpoints.sqlite", "phase4_alpha6")
        p5_c = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase5_alpha_checkpoints.sqlite", "phase5_macro6")
        gpu_c = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase6_gpu_candidates.sqlite", "colab_gpu_v4")
        fine_c = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase6_fine_checkpoints.sqlite", "phase6_fine")
        v6_c = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase8_gpu_v6_candidates.sqlite", "colab_gpu_v6")
        raw_pool = _cap_candidate_pool(v6_c + gpu_c + fine_c + p3_c + p4_c + p5_c, max_per_sym_fam_lb=2, max_per_sym=100)
        fams_seen = sorted({c["family"] for c in raw_pool})
        print(f"[POOL] GPU_v6={len(v6_c)} | Capped={len(raw_pool)} | Families={len(fams_seen)}")

        by_sym: dict[str, list[dict[str, Any]]] = {}
        for c in raw_pool:
            by_sym.setdefault(c["symbol"], []).append(c)

        disc_res_map: dict[str, BacktestResult] = {}
        disc_scores: dict[str, float] = {}
        disc_assets: dict[str, str] = {}
        disc_classes: dict[str, str] = {}
        disc_survivors: dict[str, dict[str, Any]] = {}

        full_c_1x_daily: dict[str, BacktestResult] = {}
        sleeve_trades_1x: dict[str, list[tuple[int, int, int, float]]] = {}
        sleeve_trades_c15: dict[str, list[tuple[int, float]]] = {}

        for sym in ALL_SYMBOLS:
            c_list = by_sym.get(sym, [])
            if not c_list:
                continue
            spec = ASSET_SPECS[sym]
            if not spec.data_path.exists():
                continue
            is_crypto = sym in ("BTCUSDT", "ETHUSDT")
            raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
            b_ts = raw["ts_ns"].to_numpy(np.int64)
            b_o = raw["open"].to_numpy(np.float64)
            b_h = raw["high"].to_numpy(np.float64)
            b_l = raw["low"].to_numpy(np.float64)
            b_c = raw["close"].to_numpy(np.float64)
            b_v = raw["volume"].to_numpy(np.float64)
            del raw

            htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
            disc_years = max(1, 2021 - int(htf_ref["1D"].year[0]) + 1)
            cm15 = type(spec.cost_model)(**{**asdict(spec.cost_model), "cost_multiplier": 1.5})
            banks_cache: dict[str, Any] = {}
            sym_kept = 0

            for cand in c_list:
                tf = cand["timeframe"]
                if tf not in banks_cache:
                    bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                    d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                    banks_cache[tf] = (
                        build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3), htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist),
                        d_e,
                    )
                bank, d_e = banks_cache[tf]
                sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
                sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None

                g0 = StrategyGenome.from_dict(cand["genome"]).finalize()
                g0.risk_management["leverage"] = spec.leverage
                g0.risk_management["min_sl_dist"] = spec.min_sl_dist
                sig, sl, ex_l, ex_s, reg, params = compile_genome(g0, bank)
                rd = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, d_e, record_trades=True)
                if rd.n_trades < 20:
                    continue
                dur = evaluate_discovery_durability(rd.trades, disc_end_year=2021)
                req_eras = 2 if (is_crypto or disc_years < 10) else 3
                if dur["era_pos_count"] < req_eras or rd.max_dd_r > 25.0 or dur["worst_disc_year_r"] <= -12.0:
                    continue
                rc15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, d_e, record_trades=False)
                if rc15.total_net_r <= 0.0:
                    continue

                ls0 = evaluate_long_short_balance_discovery(rd.trades, disc_end_year=2021)
                sh0, yrs0 = _sharpe_from_res(rd)
                ann0 = rd.total_net_r / max(yrs0, 0.25)
                score0 = (
                    sh0 * 0.48
                    + dur["era_stability"] * 0.30
                    + min(max(ann0, 0.0), 35.0) / 35.0 * 0.22
                    + (0.10 if dur["stress_era_r"] > 0 else 0.0)
                    + 0.14 * ls0["ls_balance_score"]
                )
                best_g, best_rd, best_dur, best_ls, best_sh, best_ann, best_score, best_c15 = g0, rd, dur, ls0, sh0, ann0, score0, rc15.total_net_r
                best_sig, best_sl, best_exl, best_exs, best_reg, best_p = sig, sl, ex_l, ex_s, reg, params
                best_th = float(g0.entry_model.get("threshold", 1.0))

                if cand["source_db"] not in ("colab_gpu_v6", "colab_gpu_v4", "phase6_fine") and cand["family"] != "zscore_mr" and cand.get("lookback") is None:
                    for th in GENETIC_THRESHOLDS:
                        if abs(th - float(g0.entry_model.get("threshold", 1.0))) < 1e-6:
                            continue
                        gd = copy.deepcopy(g0.canonical_dict())
                        gd["entry_model"]["threshold"] = th
                        gm = StrategyGenome.from_dict(gd).finalize()
                        sm, slm, elm, esm, regm, pm = compile_genome(gm, bank)
                        rm = run_c_single(bank.bars, sm, slm, elm, esm, bank.atr14, regm, spec.cost_model, pm, sub_h, sub_l, 0, d_e, record_trades=True)
                        if rm.n_trades < 25 or rm.max_dd_r > 25.0:
                            continue
                        dm = evaluate_discovery_durability(rm.trades, disc_end_year=2021)
                        if dm["era_pos_count"] < req_eras or dm["worst_disc_year_r"] <= -12.0:
                            continue
                        rm15 = run_c_single(bank.bars, sm, slm, elm, esm, bank.atr14, regm, cm15, pm, sub_h, sub_l, 0, d_e, record_trades=False)
                        if rm15.total_net_r <= 0.0:
                            continue
                        lsm = evaluate_long_short_balance_discovery(rm.trades, disc_end_year=2021)
                        shm, yrsm = _sharpe_from_res(rm)
                        annm = rm.total_net_r / max(yrsm, 0.25)
                        scm = (
                            shm * 0.48
                            + dm["era_stability"] * 0.30
                            + min(max(annm, 0.0), 35.0) / 35.0 * 0.22
                            + (0.10 if dm["stress_era_r"] > 0 else 0.0)
                            + 0.14 * lsm["ls_balance_score"]
                        )
                        if scm > best_score + 0.03:
                            best_g, best_rd, best_dur, best_ls, best_sh, best_ann, best_score, best_c15, best_th = gm, rm, dm, lsm, shm, annm, scm, rm15.total_net_r, th
                            best_sig, best_sl, best_exl, best_exs, best_reg, best_p = sm, slm, elm, esm, regm, pm

                sid = f"{sym}_{best_g.genome_id}"
                if sid in disc_survivors and disc_scores[sid] >= best_score:
                    continue

                r_full_1x = run_c_single(bank.bars, best_sig, best_sl, best_exl, best_exs, bank.atr14, best_reg, spec.cost_model, best_p, sub_h, sub_l, 0, len(bank.bars), record_trades=True)
                r_full_15 = run_c_single(bank.bars, best_sig, best_sl, best_exl, best_exs, bank.atr14, best_reg, cm15, best_p, sub_h, sub_l, 0, len(bank.bars), record_trades=True)

                disc_res_map[sid] = best_rd
                disc_scores[sid] = float(best_score)
                disc_assets[sid] = sym
                disc_classes[sid] = spec.asset_class
                sleeve_trades_1x[sid] = [(int(t.exit_ts_ns), int(t.exit_year), int(t.direction), float(t.realized_r)) for t in r_full_1x.trades]
                sleeve_trades_c15[sid] = [(int(t.exit_ts_ns), float(t.realized_r)) for t in r_full_15.trades]
                r_full_1x.trades = []
                full_c_1x_daily[sid] = r_full_1x
                disc_survivors[sid] = {
                    "sleeve_id": sid,
                    "symbol": sym,
                    "asset_class": spec.asset_class,
                    "timeframe": tf,
                    "family": cand["family"],
                    "lookback": cand.get("lookback"),
                    "alpha_gen": cand["alpha_gen"],
                    "threshold": best_th,
                    "disc_score": round(float(best_score), 4),
                    "disc_sharpe": round(float(best_sh), 4),
                    "disc_ann_r": round(float(best_ann), 3),
                    "disc_net_r": round(float(best_rd.total_net_r), 3),
                    "disc_max_dd_r": round(float(best_rd.max_dd_r), 3),
                    "disc_cost_1_5x_r": round(float(best_c15), 3),
                    "durability": best_dur,
                    "ls_balance": best_ls,
                    "genome": best_g.canonical_dict(),
                }
                sym_kept += 1

            print(f"  [SURV:{sym:7s}] durable_survivors={sym_kept:2d}")
            del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
            gc.collect()

        gen_counts: dict[str, int] = {}
        for v in disc_survivors.values():
            gen_counts[v["alpha_gen"]] = gen_counts.get(v["alpha_gen"], 0) + 1
        print(f"[DURABILITY] Survivors={len(disc_survivors)} | ByGen={gen_counts}")

        ledger.record_window_open("PHASE8_WFO_EVAL_2022_2023", "PHASE8_WFO", "7th_generation_oos_after_v1_v2_v3_v4_v5_v6_v7", {"n_survivors": len(disc_survivors)})
        ledger.record_window_open("PHASE8_WFO_EVAL_2024_2026", "PHASE8_WFO", "7th_generation_oos_after_v1_v2_v3_v4_v5_v6_v7", {"n_survivors": len(disc_survivors)})

        disc_daily_active = align_sleeve_daily_returns(disc_res_map, mask_pre_start=True)
        active_start_disc = get_sleeve_start_days(disc_res_map)
        full_daily_active_c = align_sleeve_daily_returns(full_c_1x_daily, mask_pre_start=True)
        active_start_all = get_sleeve_start_days(full_c_1x_daily)

        disc_sel, disc_pbo_audit = select_balanced_low_pbo_sleeves_discovery(
            disc_daily_active, disc_scores, disc_assets, disc_classes, active_start_disc,
            max_corr=0.26, max_sleeves=18, max_per_asset=2, target_pbo=0.25,
        )
        disc_w0 = fit_inv_vol_weights_discovery(disc_daily_active, disc_sel)

        roster_schedule: list[tuple[int, list[str], dict[str, float]]] = [
            (int(full_daily_active_c.index[0]), list(disc_sel), dict(disc_w0))
        ]
        wfo_audits: list[dict[str, Any]] = [{
            "label": "Disc\n(≤2021)",
            "year": 2021,
            "start_day_id": int(full_daily_active_c.index[0]),
            "cutoff_day_id": int(pd.Timestamp("2021-12-31", tz="UTC").value // 86_400_000_000_000),
            "n_eligible": len(disc_survivors),
            "n_selected": len(disc_sel),
            "pbo_long": disc_pbo_audit["final_pbo_long"],
            "pbo_overlap": disc_pbo_audit["final_pbo_overlap"],
            "class_distribution": disc_pbo_audit["class_distribution"],
            "selected": list(disc_sel),
            "added": list(disc_sel),
            "dropped": [],
            "turnover_pct": 0.0,
        }]

        prev_set = set(disc_sel)
        for yr in WFO_YEARS:
            start_d = int(pd.Timestamp(f"{yr}-01-01", tz="UTC").value // 86_400_000_000_000)
            cutoff_d = int(pd.Timestamp(f"{yr - 1}-12-26", tz="UTC").value // 86_400_000_000_000)
            cutoff_ts = int(pd.Timestamp(f"{yr - 1}-12-26T23:59:59Z").value)
            sel_y, w0_y, aud_y = select_causal_wfo_roster(
                full_daily_active_c, sleeve_trades_1x, sleeve_trades_c15,
                disc_assets, disc_classes, active_start_all,
                cutoff_day_id=cutoff_d, cutoff_ts_ns=cutoff_ts,
                max_corr=0.26, max_sleeves=18, max_per_asset=2, target_pbo=0.25,
            )
            cur_set = set(sel_y)
            added = sorted(cur_set - prev_set)
            dropped = sorted(prev_set - cur_set)
            turnover = round(len(added) / max(len(cur_set), 1) * 100.0, 1)
            roster_schedule.append((start_d, list(sel_y), dict(w0_y)))
            wfo_audits.append({
                "label": f"WFO\n{yr}",
                "year": yr,
                "start_day_id": start_d,
                "cutoff_day_id": cutoff_d,
                "n_eligible": aud_y["n_eligible"],
                "n_selected": aud_y["n_selected"],
                "pbo_long": aud_y["pbo_long"],
                "pbo_overlap": aud_y["pbo_overlap"],
                "class_distribution": aud_y["class_distribution"],
                "selected": list(sel_y),
                "added": added,
                "dropped": dropped,
                "turnover_pct": turnover,
            })
            print(f"  [WFO {yr} | cutoff {yr-1}-12-26] elig={aud_y['n_eligible']:3d} sel={len(sel_y):2d} PBO_L={aud_y['pbo_long']:.4f} turnover={turnover:4.1f}% (+{len(added)}/-{len(dropped)})")
            prev_set = cur_set

        union_sleeves = sorted({sid for _, r_cols, _ in roster_schedule for sid in r_cols})
        with open(cache_path, "wb") as fh:
            pickle.dump({
                "disc_survivors": disc_survivors,
                "disc_assets": disc_assets,
                "disc_sel": disc_sel,
                "disc_w0": disc_w0,
                "disc_daily_active": disc_daily_active,
                "roster_schedule": roster_schedule,
                "wfo_audits": wfo_audits,
                "union_sleeves": union_sleeves,
                "gen_counts": gen_counts,
            }, fh)
        print(f"[CACHE] Saved Stage 1 WFO cache to {cache_path} ({len(union_sleeves)} union sleeves)")
        if stage1_only:
            print(f"[STAGE1_ONLY] Finished in {time.perf_counter()-t0:.1f}s")
            return
    print(f"[RECONCILE] Reconciling {len(union_sleeves)} unique WFO union sleeves via Exact Decimal == C...")

    full_exact: dict[str, BacktestResult] = {}
    full_c15: dict[str, BacktestResult] = {}
    sleeve_classes: dict[str, str] = {}
    sleeve_reports: list[dict[str, Any]] = []
    sel_by_sym: dict[str, list[str]] = {}
    for nm in union_sleeves:
        sel_by_sym.setdefault(disc_assets[nm], []).append(nm)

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
                banks_cache[tf] = (
                    build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3), htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist),
                    d_e,
                )
            bank, d_e = banks_cache[tf]
            g = StrategyGenome.from_dict(sv["genome"]).finalize()
            g.risk_management["leverage"] = spec.leverage
            g.risk_management["min_sl_dist"] = spec.min_sl_dist
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
            sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None

            dec = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=True)
            cc = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            c15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            diff = abs(dec.total_net_r - cc.total_net_r)
            ok = (dec.n_trades == cc.n_trades) and (diff < 1e-5)
            if not ok:
                raise RuntimeError(f"RECONCILIATION FAILED {nm}: dec={dec.n_trades}/{dec.total_net_r} vs c={cc.n_trades}/{cc.total_net_r}")

            full_exact[nm] = dec
            full_c15[nm] = c15
            sleeve_classes[nm] = spec.asset_class

            disc_r = sum(t.realized_r for t in dec.trades if t.exit_year <= 2021)
            val_r = sum(t.realized_r for t in dec.trades if 2022 <= t.exit_year <= 2023)
            hold_r = sum(t.realized_r for t in dec.trades if t.exit_year >= 2024)

            sdir = OUT_DIR / "sleeves" / nm
            sdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([asdict(t) for t in dec.trades]).to_csv(sdir / "trades_exact_decimal.csv", index=False)
            (sdir / f"{nm}.pine").write_text(export_to_pinescript_v5(g, status_label="PHASE8_WFO_RESEARCH"), encoding="utf-8")
            (sdir / "genome.json").write_text(g.to_json(), encoding="utf-8")

            active_yrs = [a["year"] for a in wfo_audits if nm in a["selected"]]
            sleeve_reports.append({
                "sleeve_id": nm,
                "symbol": sym,
                "asset_class": spec.asset_class,
                "timeframe": tf,
                "family": sv["family"],
                "lookback": sv["lookback"],
                "alpha_gen": sv["alpha_gen"],
                "threshold": sv["threshold"],
                "active_wfo_years": active_yrs,
                "reconciled": ok,
                "abs_diff_r": round(diff, 12),
                "n_trades": dec.n_trades,
                "full_net_r": round(dec.total_net_r, 2),
                "disc_net_r": round(disc_r, 2),
                "val_22_23_r": round(val_r, 2),
                "hold_24_26_r": round(hold_r, 2),
                "max_dd_r": round(dec.max_dd_r, 2),
                "cost_1_5x_full_r": round(c15.total_net_r, 2),
                "disc_sharpe": sv["disc_sharpe"],
            })
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    full_daily = align_sleeve_daily_returns(full_exact, mask_pre_start=False)
    full_daily_c15 = align_sleeve_daily_returns(full_c15, mask_pre_start=False)
    all_day_ids = full_daily.index.to_numpy(np.int64)
    active_start_days = get_sleeve_start_days(full_exact)

    def _run_all_4(ddf: pd.DataFrame) -> dict[str, dict[str, Any]]:
        r_wfo_exp3 = simulate_causal_wfo_cov_exp3_p8(
            ddf, roster_schedule, active_start_days, fred_df, sleeve_classes,
            eta=5.0, target_ann_vol=0.285, max_scale=6.8, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
        )
        r_wfo_bandit = simulate_causal_wfo_soft_bandit_cash_p8(
            ddf, roster_schedule, active_start_days, fred_df, sleeve_classes,
            target_ann_vol=0.285, max_scale=6.8, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
        )
        r_frozen_ctrl = simulate_causal_comp_dd_cov_exp3_p8(
            ddf, disc_sel, disc_w0, active_start_days, fred_df, sleeve_classes,
            eta=5.0, target_ann_vol=0.285, max_scale=6.8, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
        )
        r_hybrid = simulate_causal_wfo_hybrid_ensemble(r_wfo_exp3, r_wfo_bandit, w_a=0.70)
        return {
            "PHASE8_WFO_COV_EXP3": r_wfo_exp3,
            "PHASE8_WFO_SOFT_BANDIT_CASH": r_wfo_bandit,
            "PHASE8_FROZEN_COMP_DD_EXP3": r_frozen_ctrl,
            "PHASE8_WFO_HYBRID_ENSEMBLE": r_hybrid,
        }

    routers = _run_all_4(full_daily)
    routers_c15 = _run_all_4(full_daily_c15)

    flagship_key = "PHASE8_WFO_COV_EXP3"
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
        dm_r = rd <= disc_cut
        dum_r = (rd >= full_u_start) & (rd <= disc_cut)
        vm_r = (rd > disc_cut) & (rd <= val_end)
        hm_r = rd > val_end
        rv["summary"]["years_ge_30r"] = int(sum(1 for yr in rv["annual_years"] if yr["fixed_return_pct"] >= 30.0))
        sp = {
            "discovery": _split_stats(rr[dm_r], rd[dm_r]),
            "discovery_full_universe_2017_2021": _split_stats(rr[dum_r], rd[dum_r]),
            "validation_2022_2023_7thgen": _split_stats(rr[vm_r], rd[vm_r]),
            "holdout_2024_2026_7thgen": _split_stats(rr[hm_r], rd[hm_r]),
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
            "all_sleeves_reconciled": all(s["reconciled"] for s in sleeve_reports),
            "sharpe_ge_1_5_full": rv["summary"]["sharpe_ddof1"] >= 1.5,
            "annual_return_ge_30r_full": rv["summary"]["mean_annual_return_fixed_pct"] >= 30.0,
            "max_dd_le_10pct_full": rv["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
            "max_dd_compounding_le_10pct_full": rv["summary"]["max_dd_pct_compounding"] <= 10.0,
            "worst_day_gt_minus_5pct": rv["summary"]["worst_day_pct"] > -5.0,
            "val_2022_2023_positive": sp["validation_2022_2023_7thgen"]["total_return_pct"] > 0.0,
            "holdout_2024_2026_positive": sp["holdout_2024_2026_7thgen"]["total_return_pct"] > 0.0,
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
        "all_sleeves_reconciled": all(s["reconciled"] for s in sleeve_reports),
        "sharpe_ge_1_5_full": fl["summary"]["sharpe_ddof1"] >= 1.5,
        "annual_return_ge_30r_full": fl["summary"]["mean_annual_return_fixed_pct"] >= 30.0,
        "max_dd_le_10pct_full": fl["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
        "max_dd_compounding_le_10pct_full": fl["summary"]["max_dd_pct_compounding"] <= 10.0,
        "worst_day_gt_minus_5pct": fl["summary"]["worst_day_pct"] > -5.0,
        "val_2022_2023_positive": router_splits[flagship_key]["validation_2022_2023_7thgen"]["total_return_pct"] > 0.0,
        "holdout_2024_2026_positive": router_splits[flagship_key]["holdout_2024_2026_7thgen"]["total_return_pct"] > 0.0,
        "cost_1_5x_positive": fl_c15["summary"]["total_return_fixed_pct"] > 0.0,
        "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
        "pbo_le_0_30": pbo_long["pbo"] <= 0.30,
    }
    status = "PHASE8_CANDIDATE_FOR_PAPER_FORWARD" if all(checks.values()) else "REJECTED_RESEARCH_ONLY"

    def _load_json(rel: str) -> dict[str, Any] | None:
        p = ROOT / rel
        return json.loads(p.read_text()) if p.exists() else None

    p2_sum = _load_json("deliverables/multi_asset/multi_asset_validation_summary.json")
    p3_sum = _load_json("deliverables/phase3/phase3_validation_summary.json")
    p4_sum = _load_json("deliverables/phase4/phase4_validation_summary.json")
    p5_sum = _load_json("deliverables/phase5/phase5_validation_summary.json")
    p6_sum = _load_json("deliverables/phase6/phase6_validation_summary.json")
    p7_sum = _load_json("deliverables/phase7/phase7_validation_summary.json")

    pbo_comp_table = {
        "phase2_argmax_long": p2_sum["pool_cpcv_pbo_long_2004_2021"]["pbo"] if p2_sum else None,
        "phase3_plateau_long": p3_sum["pool_cpcv_pbo_long"]["pbo"] if p3_sum else None,
        "phase4_final_long": p4_sum["pool_cpcv_pbo_long"]["pbo"] if p4_sum else None,
        "phase5_final_long": p5_sum["pool_cpcv_pbo_long"]["pbo"] if p5_sum else None,
        "phase6_final_long": p6_sum["pool_cpcv_pbo_long"]["pbo"] if p6_sum else None,
        "phase7_disc_long": p7_sum["pool_cpcv_pbo_long"]["pbo"] if p7_sum else None,
        "phase8_disc_long": pbo_long["pbo"],
        "phase8_disc_overlap": pbo_overlap["pbo"],
    }

    _plot_phase8_charts(OUT_DIR, routers, flagship_key, wfo_audits, pbo_comp_table, challenges_all[flagship_key], p6_sum, p7_sum)

    journal_lines = [
        "# PROJECT XAU — Phase 8 (4.40B GPU v6 + Nested WFO + Recovery CompDD) Journal",
        "",
        f"- **TRUE Cumulative Backtests (`N_trials`)**: `{total_n_trials:,}`",
        f"- **Survivors**: `{len(disc_survivors)}` | **ByGen**: `{json.dumps(gen_counts)}`",
        f"- **Union Reconciled Sleeves**: `{len(union_sleeves)}` (`100%` Exact Decimal == C)",
        f"- **OOS Labeling**: `7th_generation_oos_after_v1_v2_v3_v4_v5_v6_v7` (NOT virgin holdout)",
        "",
        "| Refit | Eligible | Selected | PBO Long | PBO Overlap | Turnover | Added | Dropped |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in wfo_audits:
        lbl = a["label"].replace("\n", " ")
        journal_lines.append(
            f"| {lbl} | {a['n_eligible']} | {a['n_selected']} | {a['pbo_long']:.4f} | {a['pbo_overlap']:.4f} | {a['turnover_pct']:.1f}% | {len(a['added'])} | {len(a['dropped'])} |"
        )
    (OUT_DIR / "PHASE8_WFO_JOURNAL.md").write_text("\n".join(journal_lines) + "\n", encoding="utf-8")

    out_summary = {
        "status": status,
        "oos_note": "7th_generation_oos_after_v1_v2_v3_v4_v5_v6_v7 (NOT virgin holdout; requires fresh paper forward test!)",
        "flagship_router": flagship_key,
        "cumulative_exact_backtests": {**counts_by_campaign, "total": total_n_trials},
        "n_durable_survivors": len(disc_survivors),
        "survivors_by_gen": gen_counts,
        "n_union_reconciled_sleeves": len(union_sleeves),
        "wfo_audits": wfo_audits,
        "checks": checks,
        "failed_gates": [k for k, v in checks.items() if not v],
        "router_gate_counts": router_gate_counts,
        "pbo_comparison": pbo_comp_table,
        "sleeves": sleeve_reports,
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
    (OUT_DIR / "phase8_validation_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.DataFrame(fl["annual_years"]).to_csv(OUT_DIR / "phase8_flagship_annual_returns.csv", index=False)

    print(f"\n=== PHASE 8 COMPLETE in {out_summary['elapsed_sec']}s | VERDICT: {status} ===")
    print(f"  TRUE N_trials={total_n_trials:,} | Disc PBO(long)={pbo_long['pbo']} | Union Reconciled={len(union_sleeves)}")
    for rk, rv in routers.items():
        s = rv["summary"]
        sp = router_splits[rk]
        gc_r = router_gate_counts[rk]
        print(
            f"  [{rk:28s}] Full={s['mean_annual_return_fixed_pct']:+6.2f}R/y Sh={s['sharpe_ddof1']:+5.2f} "
            f"DD_p2t={s['max_dd_pct_peak_to_trough']:5.2f}% CompDD={s['max_dd_pct_compounding']:5.2f}% "
            f"WD={s['worst_day_pct']:+6.2f}% >=30R:{s['years_ge_30r']}/{s['n_years']} | "
            f"Val={sp['validation_2022_2023_7thgen']['total_return_pct']:+6.2f}% "
            f"Hold={sp['holdout_2024_2026_7thgen']['total_return_pct']:+6.2f}% "
            f"c1.5x={gc_r['cost_1_5x_full_pct']:+6.1f}% | gates={gc_r['passed']}/{gc_r['total']}"
        )
    print(f"  Flagship DSR_disc={dsr_disc['dsr']:.4f} (SR*={dsr_disc['sr_star_ann']:.3f}) | Failed: {out_summary['failed_gates']}")


if __name__ == "__main__":
    main()
