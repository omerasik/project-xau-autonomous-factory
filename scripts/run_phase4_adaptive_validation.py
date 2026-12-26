"""Phase 4 — 31-Family Self-Training Durability Filter, Low-PBO Selector & Macro-Regime 30R Validation.

Strictly transparent scientific protocol:
  - Combines ALL 31 strategy families across 11 real assets from:
      * `artifacts/phase3_plateau_checkpoints.sqlite` (25 base families, swing)
      * `artifacts/phase4_alpha_checkpoints.sqlite` (6 new causal alphas, swing)
  - Performs Discovery-only (`<= 2021-12-31 UTC`) durability auditing, regime-bleed forensics,
    genetic threshold refinement, and iterative leave-one-out CPCV PBO minimization.
  - Explicitly records `PHASE4_EVAL_2022_2023` and `PHASE4_EVAL_2024_2026` as
    `3rd_generation_oos_after_v1_v2_v3` (NEVER falsely claimed as virgin holdout!).
  - Reconciles EVERY selected sleeve Exact Decimal == C (`abs_diff_r < 1e-5`).
  - Evaluates ALL 4 strictly causal Phase 4 routers head-to-head against the unrelaxed
    >=30R/yr & Sharpe >= 1.5 gates (zero daily loss clipping, zero gate relaxation).
"""

from __future__ import annotations

import copy
import gc
import json
import math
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

from xau_factory.adaptive.phase3_router import (
    causal_online_expectancy_gate,
    diagnose_regime_and_transitions_discovery,
    filter_trades_by_causal_regime_mask,
)
from xau_factory.adaptive.phase4_engine import (
    simulate_causal_dd_throttled_moe,
    simulate_causal_exp3_30r_throttle,
    simulate_causal_macro_regime_ensemble,
)
from xau_factory.adaptive.regimes import REGIME_NAMES
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import BacktestResult
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.features.phase3_alphas import PHASE3_ALPHA_NAMES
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
    select_low_pbo_sleeves_discovery,
)
from xau_factory.validation.scientific_suite import block_bootstrap_ci, cpcv_pbo, psr_and_dsr

OUT_DIR = ROOT / "deliverables" / "phase4"
MIN_SWING_TF_MINUTES = 30
GENETIC_THRESHOLDS = (0.9, 1.0, 1.2, 1.5)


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
        out.append({
            "genome_id": gid,
            "symbol": sym,
            "asset_class": ASSET_SPECS[sym].asset_class,
            "source_db": source_tag,
            "is_new_alpha": bool(fam in PHASE3_ALPHA_NAMES or metrics.get("is_new_alpha", False)),
            "timeframe": tf,
            "family": fam,
            "plateau_score": float(score),
            "plateau_ann_r": float(ann_r),
            "plateau_total_r": float(tot_r),
            "plateau_max_dd_r": float(mdd_r),
            "plateau_trades": int(n_tr),
            "genome": genome,
            "plateau_meta": metrics,
        })
    return out


def _cap_candidate_pool(cands: list[dict[str, Any]], max_per_sym_fam: int = 2, max_per_sym: int = 90) -> list[dict[str, Any]]:
    """Keep diverse best candidates across all 31 families and 11 assets without duplicating near-clones."""
    seen: set[str] = set()
    by_sym_fam: dict[tuple[str, str], int] = {}
    by_sym: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    for c in sorted(cands, key=lambda x: x["plateau_score"], reverse=True):
        gid = c["genome_id"]
        if gid in seen:
            continue
        sym = c["symbol"]
        fam = c["family"]
        sf = (sym, fam)
        if by_sym_fam.get(sf, 0) >= max_per_sym_fam:
            continue
        if by_sym.get(sym, 0) >= max_per_sym:
            continue
        seen.add(gid)
        by_sym_fam[sf] = by_sym_fam.get(sf, 0) + 1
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


def _trades_to_daily_series(trades: list[Any], all_day_ids: np.ndarray, risk_per_trade: float = 0.01) -> np.ndarray:
    day_idx = np.sort(all_day_ids.astype(np.int64))
    out = np.zeros(len(day_idx), dtype=np.float64)
    pos_map = {int(d): i for i, d in enumerate(day_idx)}
    for t in trades:
        d_ex = int(t.exit_ts_ns // 86_400_000_000_000)
        idx = pos_map.get(d_ex)
        if idx is None:
            idx = min(int(np.searchsorted(day_idx, d_ex, side="left")), len(day_idx) - 1)
        out[idx] += float(t.realized_r) * risk_per_trade
    return out


def _split_stats(arr: np.ndarray, dids: np.ndarray) -> dict[str, Any]:
    if len(arr) < 5:
        return {"n_days": int(len(arr)), "elapsed_years": 0.0, "obs_per_year": 0.0, "sharpe_ddof1": 0.0, "total_return_pct": 0.0, "mean_ann_pct": 0.0, "max_dd_pct": 0.0, "worst_day_pct": 0.0}
    elapsed = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 1.0 / 365.25)
    obs = len(arr) / elapsed
    sd = float(np.std(arr, ddof=1))
    sh = float(np.mean(arr) / sd * math.sqrt(obs)) if sd > 1e-12 else 0.0
    eq = np.cumsum(arr)
    pk = np.maximum.accumulate(np.maximum(eq, 0.0))
    tot = float(np.sum(arr) * 100.0)
    return {
        "n_days": int(len(arr)),
        "elapsed_years": round(elapsed, 3),
        "obs_per_year": round(obs, 2),
        "sharpe_ddof1": round(sh, 4),
        "total_return_pct": round(tot, 2),
        "mean_ann_pct": round(tot / elapsed, 2),
        "max_dd_pct": round(float(np.max(pk - eq) * 100.0), 2),
        "worst_day_pct": round(float(np.min(arr) * 100.0), 2),
    }


def _compute_dd_series(equity_fixed: np.ndarray, initial_cap: float = 100_000.0) -> np.ndarray:
    pk = np.maximum.accumulate(np.maximum(equity_fixed, initial_cap))
    return (pk - equity_fixed) / pk * 100.0


def _plot_phase4_charts(
    out_dir: Path,
    routers: dict[str, dict[str, Any]],
    flagship_key: str,
    pbo_prog: dict[str, Any],
    p2_summary: dict[str, Any] | None,
    p3_summary: dict[str, Any] | None,
    challenges_fl: dict[str, dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fl = routers[flagship_key]

    # 1. Equity comparison (all 4 Phase 4 causal routers)
    fig, ax = plt.subplots(figsize=(12.4, 5.2))
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        sh = rc["summary"]["sharpe_ddof1"]
        ann = rc["summary"]["mean_annual_return_fixed_pct"]
        lw = 2.0 if k == flagship_key else 1.3
        ax.plot(d_k, (rc["equity_fixed"] / 100_000.0 - 1.0) * 100.0, label=f"{k} (Sh={sh:.2f}, {ann:+.1f}R/yr)", linewidth=lw)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0, label="3rd-Gen OOS 2022")
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0, label="3rd-Gen OOS 2024")
    ax.set_title("Phase 4 Causal 31-Family Adaptive Routers — Fixed-Base Cumulative Return (%=R at 1% Base)")
    ax.set_ylabel("Cumulative Return (%) / R")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase4_equity_comparison.png", dpi=135)
    plt.close(fig)

    # 2. Drawdown & causal DD throttle comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        dd = _compute_dd_series(rc["equity_fixed"])
        lw = 1.9 if k == flagship_key else 1.15
        ax1.plot(d_k, -dd, label=f"{k} (MaxDD={float(np.max(dd)):.2f}%)", linewidth=lw)
    ax1.axhline(-10.0, color="red", linestyle="--", linewidth=0.9, label="Prop Max DD (-10%)")
    ax1.axhline(-6.5, color="orange", linestyle=":", linewidth=0.8, label="Throttle Tier 2 (-6.5%)")
    ax1.axhline(-3.5, color="gold", linestyle=":", linewidth=0.8, label="Throttle Tier 1 (-3.5%)")
    ax1.set_ylabel("Drawdown (%)")
    ax1.set_title("Phase 4 Drawdown Control — Unclipped Causal Closed-Equity DD Throttling")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.6, loc="lower left")

    d_fl = pd.to_datetime(fl["day_ids"] * 86400, unit="s", utc=True)
    if "scales" in fl:
        ax2.plot(d_fl, fl["scales"], color="#0f766e", linewidth=0.9, label=f"{flagship_key} Effective Vol+Macro+DD Scale")
        ax2.axhline(1.0, color="gray", linestyle="--", linewidth=0.7)
        ax2.set_ylabel("Scale Mult")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "phase4_drawdown_throttle.png", dpi=135)
    plt.close(fig)

    # 3. Annual R / % bar chart vs 30R/yr target
    ay = fl["annual_years"]
    yrs = [r["year"] for r in ay]
    vals = [r["fixed_return_pct"] for r in ay]
    cols = ["#16a34a" if v >= 30.0 else ("#3b82f6" if v > 0 else "#dc2626") for v in vals]
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.bar(yrs, vals, color=cols, edgecolor="black", linewidth=0.35)
    ax.axhline(30.0, color="green", linestyle="--", linewidth=1.1, label="30R / 30% Annual Target")
    ax.axhline(0.0, color="black", linewidth=0.8)
    for x_i, v_i in zip(yrs, vals):
        ax.text(x_i, v_i + (1.2 if v_i >= 0 else -2.8), f"{v_i:+.0f}", ha="center", fontsize=6.6)
    ax.set_title(f"Phase 4 Flagship ({flagship_key}) — Calendar-Year Return (% = R at 1% Base Risk)")
    ax.set_ylabel("Fixed-Base Annual Return (% / R)")
    ax.set_xticks(yrs); ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase4_annual_r_30r_target.png", dpi=135)
    plt.close(fig)

    # 4. Macro regime timeline + dynamic monthly weights
    if "weight_history" in fl:
        wh: pd.DataFrame = fl["weight_history"].copy()
        wh.index = pd.to_datetime(wh.index * 86400, unit="s", utc=True)
        wh_m = wh.resample("ME").mean().fillna(0.0)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.4, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
        ax1.stackplot(wh_m.index, wh_m.to_numpy().T, labels=[c[:18] for c in wh_m.columns], alpha=0.85)
        ax1.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", linewidth=1.0)
        ax1.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0)
        ax1.set_ylim(0, 1.0)
        ax1.set_title(f"Phase 4 {flagship_key} — Monthly Dynamic Weights & Causal FRED Macro Regimes")
        ax1.set_ylabel("Portfolio Share")
        ax1.legend(loc="upper left", ncol=4, fontsize=6.5, framealpha=0.86)

        st_map = {"NEUTRAL": 0, "RISK_ON_EXPANSION": 1, "RATE_HIKE_DOLLAR_SURGE": 2, "HIGH_VIX_STRESS": 3}
        st_lbls = ["NEUTRAL", "RISK_ON", "RATE/DXY", "HIGH_VIX"]
        ms = np.array([st_map.get(s, 0) for s in fl.get("macro_regime_history", [])], dtype=np.int8)
        if len(ms) == len(d_fl):
            ax2.fill_between(d_fl, 0, ms, step="post", color="#6366f1", alpha=0.45)
            ax2.set_yticks([0, 1, 2, 3]); ax2.set_yticklabels(st_lbls, fontsize=8)
            ax2.set_ylabel("Macro State")
            ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "phase4_macro_regime_weights.png", dpi=135)
        plt.close(fig)

    # 5. PBO progression across Phase 2 -> Phase 3 -> Phase 4 init -> Phase 4 LOO-pruned
    p2_pbo = float(p2_summary["pool_cpcv_pbo_long_2004_2021"]["pbo"]) if p2_summary else 0.9286
    p3_pbo = float(p3_summary["pool_cpcv_pbo_long"]["pbo"]) if p3_summary else 0.5857
    p4_init = float(pbo_prog["initial_pbo_long"])
    p4_fin = float(pbo_prog["final_pbo_long"])
    p4_ov = float(pbo_prog["final_pbo_overlap"])
    labels = ["Phase 2\nArgmax (Long)", "Phase 3\n2D Plateau (Long)", "Phase 4\nInit Durable (Long)", "Phase 4\nLOO-CPCV (Long)", "Phase 4\nOverlap (2017–21)"]
    p_vals = [p2_pbo, p3_pbo, p4_init, p4_fin, p4_ov]
    p_cols = ["#dc2626" if v > 0.50 else ("#f59e0b" if v > 0.30 else "#16a34a") for v in p_vals]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    xs = np.arange(len(labels))
    ax.bar(xs, p_vals, color=p_cols, edgecolor="black", linewidth=0.4)
    ax.axhline(0.30, color="green", linestyle="--", linewidth=1.1, label="Overfitting Gate (PBO ≤ 0.30)")
    ax.axhline(0.50, color="orange", linestyle=":", linewidth=1.0, label="Coin-Flip Reference (0.50)")
    for i, v in enumerate(p_vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Discovery CPCV PBO (Lower = Better)")
    ax.set_title("CPCV Probability of Backtest Overfitting Progression (Discovery Only ≤ 2021)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase4_pbo_progression.png", dpi=135)
    plt.close(fig)

    # 6. Rolling $100k Prop Challenge pass rates: Phase 2 vs Phase 3 vs Phase 4
    splits = ["discovery", "validation", "holdout"]
    x = np.arange(len(splits))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.2, 4.7))
    p2_s = [p2_summary["prop_challenges"][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p2_summary else [0.0, 0.0, 0.0]
    p3_s = [p3_summary["prop_challenges_all_routers"][p3_summary["flagship_router"]][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p3_summary else [0.0, 0.0, 0.0]
    p4_s = [challenges_fl[s]["static"]["p1_p2_pass_rate_pct"] for s in splits]
    p4_t = [challenges_fl[s]["trailing"]["p1_p2_pass_rate_pct"] for s in splits]
    ax.bar(x - 1.5 * w, p2_s, width=w, label="Phase 2 Static", color="#94a3b8", edgecolor="black", linewidth=0.3)
    ax.bar(x - 0.5 * w, p3_s, width=w, label="Phase 3 Flagship Static", color="#60a5fa", edgecolor="black", linewidth=0.3)
    ax.bar(x + 0.5 * w, p4_s, width=w, label="Phase 4 Flagship Static", color="#1d4ed8", edgecolor="black", linewidth=0.3)
    ax.bar(x + 1.5 * w, p4_t, width=w, label="Phase 4 Flagship Trailing", color="#10b981", edgecolor="black", linewidth=0.3)
    ax.set_xticks(x); ax.set_xticklabels(["Discovery\n(2004–2021)", "3rd-Gen OOS\n(2022–2023)", "3rd-Gen OOS\n(2024–2026)"])
    ax.set_ylabel("FTMO/FundedNext P1+P2 Pass Rate (%)")
    ax.set_ylim(0, 108)
    for i in range(len(splits)):
        ax.text(x[i] - 1.5 * w, p2_s[i] + 1.5, f"{p2_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] - 0.5 * w, p3_s[i] + 1.5, f"{p3_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] + 0.5 * w, p4_s[i] + 1.5, f"{p4_s[i]:.0f}%", ha="center", fontsize=7.0)
        ax.text(x[i] + 1.5 * w, p4_t[i] + 1.5, f"{p4_t[i]:.0f}%", ha="center", fontsize=7.0)
    ax.set_title("Rolling $100k Prop Challenge Pass Rates — Phase 2 vs Phase 3 vs Phase 4")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase4_prop_challenges.png", dpi=135)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    if fred_df is not None:
        print(f"[MACRO] Loaded FRED causal macro table: {fred_df.shape} cols={list(fred_df.columns)}")
    else:
        print("[WARN] fred_macro_causal.parquet missing — macro regime tilts will stay NEUTRAL!")

    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    c_xau = ledger.cumulative_counts("project_xau_v1")["exact_backtests"]
    c_mul = ledger.cumulative_counts("project_xau_multi_v2")["exact_backtests"]
    c_sc = ledger.cumulative_counts("project_xau_phase3_scalp")["exact_backtests"]
    c_pl = ledger.cumulative_counts("project_xau_phase3_plateau")["exact_backtests"]
    c_ev = ledger.cumulative_counts("project_xau_phase3_evolution")["exact_backtests"]
    c_p4a = ledger.cumulative_counts("project_xau_phase4_alphas")["exact_backtests"]
    total_n_trials = max(c_xau + c_mul + c_sc + c_pl + c_ev + c_p4a, 1)
    print(f"=== PHASE 4 VALIDATION | TRUE Cumulative N_trials = {total_n_trials:,} (P4_alphas={c_p4a:,}) ===")

    # Combine ALL 31 strategy families (25 base Phase 3 + 6 new Phase 4 causal alphas)
    p3_cands = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase3_plateau_checkpoints.sqlite", "phase3_base25")
    p4_cands = _load_candidates_from_sqlite(ROOT / "artifacts" / "phase4_alpha_checkpoints.sqlite", "phase4_alpha6")
    raw_pool = _cap_candidate_pool(p3_cands + p4_cands, max_per_sym_fam=2, max_per_sym=90)
    fams_seen = sorted({c["family"] for c in raw_pool})
    print(f"[POOL] Base25={len(p3_cands)} | Alpha6={len(p4_cands)} | Diverse capped={len(raw_pool)} | Unique families={len(fams_seen)}")

    # Stage 1: Discovery-only durability audit + regime-bleed forensics + genetic threshold refinement
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for c in raw_pool:
        by_sym.setdefault(c["symbol"], []).append(c)

    disc_res_map: dict[str, BacktestResult] = {}
    disc_scores: dict[str, float] = {}
    disc_assets: dict[str, str] = {}
    disc_survivors: dict[str, dict[str, Any]] = {}
    fam_reg_accum: dict[str, dict[str, list[float]]] = {}
    dur_rejects = {"cost_stress": 0, "era_consistency": 0, "dd_or_worst_yr": 0, "too_few_trades": 0}
    total_genetic_evals = 0

    for sym in ALL_SYMBOLS:
        c_list = by_sym.get(sym, [])
        if not c_list:
            continue
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            continue
        is_crypto = sym in ("BTCUSDT", "ETHUSDT")
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        d_cut = DISCOVERY_END_NS + 86_400_000_000_000
        ts_all = raw["ts_ns"].to_numpy(np.int64)
        m_end = int(np.searchsorted(ts_all, d_cut, side="right"))
        b_ts = ts_all[:m_end]; b_o = raw["open"].to_numpy(np.float64)[:m_end]
        b_h = raw["high"].to_numpy(np.float64)[:m_end]; b_l = raw["low"].to_numpy(np.float64)[:m_end]
        b_c = raw["close"].to_numpy(np.float64)[:m_end]; b_v = raw["volume"].to_numpy(np.float64)[:m_end]
        del raw, ts_all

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
                dur_rejects["too_few_trades"] += 1
                continue

            # Track family x causal regime stats strictly in Discovery
            fam_bucket = fam_reg_accum.setdefault(cand["family"], {})
            for tr in rd.trades:
                rn = REGIME_NAMES.get(int(tr.entry_regime), f"R{int(tr.entry_regime)}")
                fam_bucket.setdefault(rn, []).append(float(tr.realized_r))

            dur = evaluate_discovery_durability(rd.trades, disc_end_year=2021)
            req_eras = 2 if (is_crypto or disc_years < 10) else 3
            if dur["era_pos_count"] < req_eras:
                dur_rejects["era_consistency"] += 1
                continue
            if rd.max_dd_r > 25.0 or dur["worst_disc_year_r"] <= -12.0:
                dur_rejects["dd_or_worst_yr"] += 1
                continue
            rc15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, d_e, record_trades=False)
            if rc15.total_net_r <= 0.0:
                dur_rejects["cost_stress"] += 1
                continue

            sh0, yrs0 = _sharpe_from_res(rd)
            ann0 = rd.total_net_r / max(yrs0, 0.25)
            score0 = sh0 * 0.50 + dur["era_stability"] * 0.35 + min(max(ann0, 0.0), 30.0) / 30.0 * 0.25 + (0.10 if dur["stress_era_r"] > 0 else 0.0)
            best_g, best_rd, best_dur, best_sh, best_ann, best_score, best_c15 = g0, rd, dur, sh0, ann0, score0, rc15.total_net_r
            best_th = float(g0.entry_model.get("threshold", 1.0))

            # Discovery-only genetic threshold refinement (strictly keep only durable improvements)
            for th in GENETIC_THRESHOLDS:
                if abs(th - float(g0.entry_model.get("threshold", 1.0))) < 1e-6:
                    continue
                total_genetic_evals += 1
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
                shm, yrsm = _sharpe_from_res(rm)
                annm = rm.total_net_r / max(yrsm, 0.25)
                scm = shm * 0.50 + dm["era_stability"] * 0.35 + min(max(annm, 0.0), 30.0) / 30.0 * 0.25 + (0.10 if dm["stress_era_r"] > 0 else 0.0)
                if scm > best_score + 0.03:
                    best_g, best_rd, best_dur, best_sh, best_ann, best_score, best_c15, best_th = gm, rm, dm, shm, annm, scm, rm15.total_net_r, th

            diag = diagnose_regime_and_transitions_discovery(best_rd.trades, disc_end_year=2021, min_obs_bleed=10, bleed_mean_r=-0.05)
            sid = f"{sym}_{best_g.genome_id}"
            if sid in disc_survivors and disc_scores[sid] >= best_score:
                continue
            disc_res_map[sid] = best_rd
            disc_scores[sid] = float(best_score)
            disc_assets[sid] = sym
            disc_survivors[sid] = {
                "sleeve_id": sid,
                "symbol": sym,
                "asset_class": spec.asset_class,
                "timeframe": tf,
                "family": cand["family"],
                "is_new_alpha": cand["is_new_alpha"],
                "source_db": cand["source_db"],
                "threshold": best_th,
                "disc_score": round(float(best_score), 4),
                "disc_sharpe": round(float(best_sh), 4),
                "disc_ann_r": round(float(best_ann), 3),
                "disc_net_r": round(float(best_rd.total_net_r), 3),
                "disc_max_dd_r": round(float(best_rd.max_dd_r), 3),
                "disc_cost_1_5x_r": round(float(best_c15), 3),
                "durability": best_dur,
                "disabled_regimes": diag["disabled_regimes"],
                "post_event_forensics": diag["post_event"],
                "plateau_meta": cand["plateau_meta"],
                "genome": best_g.canonical_dict(),
            }
            sym_kept += 1

        print(f"  [DISC:{sym:7s}] tested={len(c_list):3d} -> durable_survivors={sym_kept:2d}")
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    if total_genetic_evals > 0:
        ledger.record_trial_batch(
            "project_xau_phase4_alphas", "genetic_threshold_refinement", "swing", 0,
            len(disc_survivors), total_genetic_evals, 0.0, {"durability_rejects": dur_rejects},
        )
        total_n_trials += total_genetic_evals

    print(f"[DURABILITY] Survivors={len(disc_survivors)} (new_alpha={sum(1 for v in disc_survivors.values() if v['is_new_alpha'])}) | Rejects={dur_rejects}")
    if len(disc_survivors) < 4:
        raise RuntimeError(f"Only {len(disc_survivors)} durable Discovery survivors passed (< 4)! Rejects={dur_rejects}")

    # Discovery-only low-PBO iterative leave-one-out CPCV selection!
    disc_daily_active = align_sleeve_daily_returns(disc_res_map, mask_pre_start=True)
    active_start_disc = get_sleeve_start_days(disc_res_map)
    selected_names, pbo_audit = select_low_pbo_sleeves_discovery(
        disc_daily_active, disc_scores, disc_assets, active_start_disc,
        max_corr=0.30, max_sleeves=14, max_per_asset=2, target_pbo=0.30,
    )
    if len(selected_names) < 2:
        raise RuntimeError(f"Insufficient Phase 4 uncorrelated low-PBO sleeves: {len(selected_names)}")
    init_weights = fit_inv_vol_weights_discovery(disc_daily_active, selected_names)
    print(f"[PBO-OPT] Selected {len(selected_names)} sleeves | PBO_long: {pbo_audit['initial_pbo_long']} -> {pbo_audit['final_pbo_long']} | PBO_ov={pbo_audit['final_pbo_overlap']}")
    for st in pbo_audit["steps"]:
        print(f"   step {st['step']:2d}: {st['action']:42s} pbo_L={st['pbo_long']:.4f} pbo_OV={st['pbo_overlap']:.4f} sr_L={st['mean_oos_sr_long']:.4f}")

    # Record 3rd-generation OOS evaluation honestly!
    ledger.record_window_open("PHASE4_EVAL_2022_2023", "PHASE4_ADAPTIVE", "3rd_generation_oos_after_v1_v2_v3", {"n_sleeves": len(selected_names)})
    ledger.record_window_open("PHASE4_EVAL_2024_2026", "PHASE4_ADAPTIVE", "3rd_generation_oos_after_v1_v2_v3", {"n_sleeves": len(selected_names)})

    # Stage 2: Exact Decimal == C reconciliation on FULL history for EVERY selected sleeve
    full_exact: dict[str, BacktestResult] = {}
    full_c15: dict[str, BacktestResult] = {}
    full_hybrid_trades: dict[str, list[Any]] = {}
    sleeve_classes: dict[str, str] = {}
    sleeve_disc_vols: dict[str, float] = {}
    sleeve_reports: list[dict[str, Any]] = []
    sel_by_sym: dict[str, list[str]] = {}
    for nm in selected_names:
        sel_by_sym.setdefault(disc_assets[nm], []).append(nm)
        dv = disc_daily_active[nm].dropna().to_numpy(np.float64)
        sleeve_disc_vols[nm] = float(np.std(dv, ddof=1) * math.sqrt(252.0)) if len(dv) > 20 else 0.14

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

            m_tr = filter_trades_by_causal_regime_mask(dec.trades, sv["disabled_regimes"])
            h_tr, h_info = causal_online_expectancy_gate(m_tr, lookback_trades=25, pause_thresh=-0.05, resume_thresh=0.05)
            full_hybrid_trades[nm] = h_tr

            disc_r = sum(t.realized_r for t in dec.trades if t.exit_year <= 2021)
            val_r = sum(t.realized_r for t in dec.trades if 2022 <= t.exit_year <= 2023)
            hold_r = sum(t.realized_r for t in dec.trades if t.exit_year >= 2024)
            hyb_oos_r = sum(t.realized_r for t in h_tr if t.exit_year >= 2022)

            sdir = OUT_DIR / "sleeves" / nm
            sdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([asdict(t) for t in dec.trades]).to_csv(sdir / "trades_exact_decimal.csv", index=False)
            (sdir / f"{nm}.pine").write_text(export_to_pinescript_v5(g, status_label="PHASE4_ADAPTIVE_RESEARCH"), encoding="utf-8")
            (sdir / "genome.json").write_text(g.to_json(), encoding="utf-8")

            sleeve_reports.append({
                "sleeve_id": nm,
                "symbol": sym,
                "asset_class": spec.asset_class,
                "timeframe": tf,
                "family": sv["family"],
                "is_new_alpha": sv["is_new_alpha"],
                "threshold": sv["threshold"],
                "weight_inv_vol": round(init_weights[nm], 4),
                "disc_ann_vol": round(sleeve_disc_vols[nm], 4),
                "era_pos_count": sv["durability"]["era_pos_count"],
                "era_stability": sv["durability"]["era_stability"],
                "stress_era_r": sv["durability"]["stress_era_r"],
                "worst_disc_year_r": sv["durability"]["worst_disc_year_r"],
                "disabled_regimes": [REGIME_NAMES[i] for i in sv["disabled_regimes"]],
                "reconciled": ok,
                "abs_diff_r": round(diff, 10),
                "n_trades": dec.n_trades,
                "full_net_r": round(dec.total_net_r, 2),
                "disc_net_r": round(disc_r, 2),
                "val_22_23_r": round(val_r, 2),
                "hold_24_26_r": round(hold_r, 2),
                "hybrid_oos_22_26_r": round(hyb_oos_r, 2),
                "shadow_paused_trades": h_info["n_paused_shadow"],
                "max_dd_r": round(dec.max_dd_r, 2),
                "cost_1_5x_full_r": round(c15.total_net_r, 2),
                "disc_sharpe": sv["disc_sharpe"],
            })
            tag = "NEW" if sv["is_new_alpha"] else "B25"
            print(f"  [VERIFIED:{tag}] {nm:26s} | {tf:3s} {sv['family']:24s} | Full={dec.total_net_r:+6.1f}R (Val={val_r:+5.1f} Hold={hold_r:+5.1f}) | c1.5x={c15.total_net_r:+6.1f}R | diff={diff:.1e}")
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    # Stage 3: Align daily returns & run ALL 4 strictly causal Phase 4 routers head-to-head
    full_daily = align_sleeve_daily_returns(full_exact, mask_pre_start=False)
    full_daily_c15 = align_sleeve_daily_returns(full_c15, mask_pre_start=False)
    all_day_ids = full_daily.index.to_numpy(np.int64)
    active_start_days = get_sleeve_start_days(full_exact)
    hyb_daily = pd.DataFrame(
        {nm: _trades_to_daily_series(full_hybrid_trades[nm], all_day_ids, risk_per_trade=0.01) for nm in selected_names},
        index=all_day_ids,
    )

    routers = {
        "PHASE4_MOE_VOLPARITY_1PCT": simulate_causal_dd_throttled_moe(
            {nm: full_exact[nm].trades for nm in selected_names}, all_day_ids, sleeve_disc_vols,
            target_sleeve_ann_vol=0.14, base_risk=0.01, max_concurrent_risk=0.045,
            decay=0.94, min_obs=6, dd_tier1=0.03, dd_tier2=0.06,
        ),
        "PHASE4_EXP3_30R_TARGET": simulate_causal_exp3_30r_throttle(
            full_daily, selected_names, active_start_days, init_weights,
            eta=4.5, vol_window=60, target_ann_vol=0.20, max_scale=3.2,
            dd_tier1=0.035, dd_tier2=0.065, pause_next_day_thresh=-0.03,
        ),
        "PHASE4_MACRO_REGIME_ENSEMBLE": simulate_causal_macro_regime_ensemble(
            full_daily, selected_names, active_start_days, init_weights, fred_df, sleeve_classes,
            eta=4.5, vol_window=60, target_ann_vol=0.20, max_scale=3.2,
            dd_tier1=0.035, dd_tier2=0.065, pause_next_day_thresh=-0.03,
        ),
        "PHASE4_HYBRID_REGIME_30R": simulate_causal_exp3_30r_throttle(
            hyb_daily, selected_names, active_start_days, init_weights,
            eta=4.5, vol_window=60, target_ann_vol=0.20, max_scale=3.2,
            dd_tier1=0.035, dd_tier2=0.065, pause_next_day_thresh=-0.03,
        ),
    }

    flagship_key = "PHASE4_MACRO_REGIME_ENSEMBLE"
    fl = routers[flagship_key]
    fl_ret = fl["daily_returns"]
    fl_c15 = simulate_causal_macro_regime_ensemble(
        full_daily_c15, selected_names, active_start_days, init_weights, fred_df, sleeve_classes,
        eta=4.5, vol_window=60, target_ann_vol=0.20, max_scale=3.2,
        dd_tier1=0.035, dd_tier2=0.065, pause_next_day_thresh=-0.03,
    )

    disc_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // 86_400_000_000_000)
    full_u_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // 86_400_000_000_000)
    val_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // 86_400_000_000_000)
    d_m = all_day_ids <= disc_cut
    v_m = (all_day_ids > disc_cut) & (all_day_ids <= val_end)
    h_m = all_day_ids > val_end

    router_splits: dict[str, dict[str, Any]] = {}
    challenges_all: dict[str, dict[str, Any]] = {}
    for rk, rv in routers.items():
        rr = rv["daily_returns"]
        rd = rv["day_ids"]
        dm_r = rd <= disc_cut; dum_r = (rd >= full_u_start) & (rd <= disc_cut)
        vm_r = (rd > disc_cut) & (rd <= val_end); hm_r = rd > val_end
        rv["summary"]["years_ge_30r"] = int(sum(1 for yr in rv["annual_years"] if yr["fixed_return_pct"] >= 30.0))
        router_splits[rk] = {
            "discovery": _split_stats(rr[dm_r], rd[dm_r]),
            "discovery_full_universe_2017_2021": _split_stats(rr[dum_r], rd[dum_r]),
            "validation_2022_2023_3rdgen": _split_stats(rr[vm_r], rd[vm_r]),
            "holdout_2024_2026_3rdgen": _split_stats(rr[hm_r], rd[hm_r]),
        }
        challenges_all[rk] = {
            "discovery": {"static": run_rolling_prop_challenge(rr[dm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[dm_r], trailing=True)},
            "discovery_full_universe_2017_2021": {"static": run_rolling_prop_challenge(rr[dum_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[dum_r], trailing=True)},
            "validation": {"static": run_rolling_prop_challenge(rr[vm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[vm_r], trailing=True)},
            "holdout": {"static": run_rolling_prop_challenge(rr[hm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[hm_r], trailing=True)},
        }

    # Final Discovery-only CPCV PBO verification on selected sleeves
    disc_ov_df = disc_daily_active.loc[disc_daily_active.index >= full_u_start, selected_names].fillna(0.0)
    pbo_overlap = cpcv_pbo(disc_ov_df.to_numpy(np.float64), n_splits=6, purge_days=5) if len(disc_ov_df) >= 120 else {"pbo": 1.0}
    long_cut = int(pd.Timestamp("2006-01-01", tz="UTC").value // 86_400_000_000_000)
    long_cols = [nm for nm in selected_names if active_start_days.get(nm, 10**9) <= long_cut]
    disc_sub = full_daily.iloc[d_m]
    pbo_long = cpcv_pbo(disc_sub[long_cols].to_numpy(np.float64), n_splits=8, purge_days=5) if len(long_cols) >= 2 else {"pbo": 1.0, "note": f"only {len(long_cols)} long sleeves"}
    pbo_main = pbo_long if len(long_cols) >= 2 else pbo_overlap

    dsr_disc = psr_and_dsr(fl_ret[d_m], n_trials=total_n_trials, periods_per_year=router_splits[flagship_key]["discovery"]["obs_per_year"])
    dsr_full = psr_and_dsr(fl_ret, n_trials=total_n_trials, periods_per_year=fl["summary"]["obs_per_year"])
    boot_ci = block_bootstrap_ci(fl_ret, n_draws=5000, block_len=20, seed=2026)

    # Macro regime occupancy distribution
    macro_hist = fl.get("macro_regime_history", [])
    macro_counts: dict[str, int] = {}
    for s in macro_hist:
        macro_counts[s] = macro_counts.get(s, 0) + 1

    # Unrelaxed 10-gate Phase 4 checklist
    checks = {
        "all_sleeves_reconciled": all(s["reconciled"] for s in sleeve_reports),
        "sharpe_ge_1_5_full": fl["summary"]["sharpe_ddof1"] >= 1.5,
        "annual_return_ge_30r_full": fl["summary"]["mean_annual_return_fixed_pct"] >= 30.0,
        "max_dd_le_10pct_full": fl["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
        "worst_day_gt_minus_5pct": fl["summary"]["worst_day_pct"] > -5.0,
        "val_2022_2023_positive": router_splits[flagship_key]["validation_2022_2023_3rdgen"]["total_return_pct"] > 0.0,
        "holdout_2024_2026_positive": router_splits[flagship_key]["holdout_2024_2026_3rdgen"]["total_return_pct"] > 0.0,
        "cost_1_5x_positive": fl_c15["summary"]["total_return_fixed_pct"] > 0.0,
        "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
        "pbo_le_0_30": pbo_main["pbo"] <= 0.30,
    }
    status = "PHASE4_CANDIDATE_FOR_PAPER_FORWARD" if all(checks.values()) else "REJECTED_RESEARCH_ONLY"

    p2_p = ROOT / "deliverables" / "multi_asset" / "multi_asset_validation_summary.json"
    p2_sum = json.loads(p2_p.read_text()) if p2_p.exists() else None
    p3_p = ROOT / "deliverables" / "phase3" / "phase3_validation_summary.json"
    p3_sum = json.loads(p3_p.read_text()) if p3_p.exists() else None

    _plot_phase4_charts(OUT_DIR, routers, flagship_key, pbo_audit, p2_sum, p3_sum, challenges_all[flagship_key])

    # Self-learning journal markdown
    fam_reg_summary = {
        fam: {rn: round(float(np.mean(vs)), 4) for rn, vs in rmap.items() if len(vs) >= 10}
        for fam, rmap in sorted(fam_reg_accum.items())
    }
    journal_lines = [
        "# PROJECT XAU — Phase 4 Self-Learning Journal (31 Families, Discovery ≤ 2021)",
        "",
        f"- **Cumulative Exact Backtests (`N_trials`)**: `{total_n_trials:,}`",
        f"- **Base 25 Plateau Pool**: `{len(p3_cands)}` | **New 6 Alpha Pool**: `{len(p4_cands)}` | **Unique Families Tested**: `{len(fams_seen)}`",
        f"- **Durable Discovery Survivors**: `{len(disc_survivors)}` (`{sum(1 for v in disc_survivors.values() if v['is_new_alpha'])}` from new causal alphas)",
        f"- **Durability Rejection Breakdown**: `{json.dumps(dur_rejects)}`",
        f"- **Genetic Threshold Evaluations (Discovery only)**: `{total_genetic_evals}`",
        f"- **OOS Labeling**: `3rd_generation_oos_after_v1_v2_v3` (NOT virgin holdout)",
        "",
        "## Iterative Leave-One-Out CPCV PBO Reduction (Discovery Only)",
        "",
        "| Step | Action | PBO Long | PBO Overlap | Mean OOS SR (Long) | # Sleeves |",
        "| ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for st in pbo_audit["steps"]:
        journal_lines.append(f"| {st['step']} | `{st['action']}` | {st['pbo_long']:.4f} | {st['pbo_overlap']:.4f} | {st['mean_oos_sr_long']:.4f} | {st['n_selected']} |")
    journal_lines.extend([
        "",
        "## Macro Regime Occupancy (Strict `available_ts_ns < day_id`)",
        "",
        "```json",
        json.dumps(macro_counts, indent=2),
        "```",
        "",
        "## New Causal Alpha Sleeves Selected",
        "",
    ])
    new_sel = [s for s in sleeve_reports if s["is_new_alpha"]]
    if new_sel:
        for s in new_sel:
            journal_lines.append(f"- `{s['sleeve_id']}` ({s['timeframe']} `{s['family']}`): Full=`{s['full_net_r']:+.1f}R` Disc=`{s['disc_net_r']:+.1f}R` Val=`{s['val_22_23_r']:+.1f}R` Hold=`{s['hold_24_26_r']:+.1f}R` c1.5x=`{s['cost_1_5x_full_r']:+.1f}R`")
    else:
        journal_lines.append("- None of the 6 new causal alphas survived the combined durability + LOO-CPCV PBO selection vs the 25 base families.")
    (OUT_DIR / "PHASE4_SELF_LEARNING_JOURNAL.md").write_text("\n".join(journal_lines) + "\n", encoding="utf-8")

    out_summary = {
        "status": status,
        "oos_note": "3rd_generation_oos_after_v1_v2_v3 (NOT virgin holdout; requires fresh paper forward test!)",
        "flagship_router": flagship_key,
        "cumulative_exact_backtests": {
            "xau_v1": c_xau, "multi_v2": c_mul, "phase3_scalp": c_sc,
            "phase3_plateau": c_pl, "phase3_evolution": c_ev,
            "phase4_alphas": c_p4a, "phase4_genetic": total_genetic_evals, "total": total_n_trials,
        },
        "families_evaluated": fams_seen,
        "durability_rejects": dur_rejects,
        "n_durable_survivors": len(disc_survivors),
        "n_new_alpha_selected": len(new_sel),
        "pbo_optimization_audit": pbo_audit,
        "macro_regime_counts": macro_counts,
        "checks": checks,
        "failed_gates": [k for k, v in checks.items() if not v],
        "pbo_comparison": {
            "phase2_argmax_long_2004_2021": p2_sum["pool_cpcv_pbo_long_2004_2021"]["pbo"] if p2_sum else None,
            "phase3_plateau_long_2004_2021": p3_sum["pool_cpcv_pbo_long"]["pbo"] if p3_sum else None,
            "phase4_init_durable_long_2004_2021": pbo_audit["initial_pbo_long"],
            "phase4_final_long_2004_2021": pbo_long["pbo"],
            "phase4_final_overlap_2017_2021": pbo_overlap["pbo"],
        },
        "sleeves": sleeve_reports,
        "routers": {k: {"summary": v["summary"], "annual_years": v["annual_years"], "splits": router_splits[k]} for k, v in routers.items()},
        "flagship_cost_1_5x_summary": fl_c15["summary"],
        "prop_challenges_all_routers": challenges_all,
        "dsr_discovery": dsr_disc,
        "dsr_full": dsr_full,
        "pool_cpcv_pbo_long": pbo_long,
        "pool_cpcv_pbo_overlap": pbo_overlap,
        "block_bootstrap_ci": boot_ci,
        "family_regime_mean_r": fam_reg_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "phase4_validation_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.DataFrame(fl["annual_years"]).to_csv(OUT_DIR / "phase4_flagship_annual_returns.csv", index=False)

    print(f"\n=== PHASE 4 COMPLETE in {out_summary['elapsed_sec']}s | VERDICT: {status} ===")
    print(f"  PBO(long): P2={out_summary['pbo_comparison']['phase2_argmax_long_2004_2021']} -> P3={out_summary['pbo_comparison']['phase3_plateau_long_2004_2021']} -> P4={pbo_long['pbo']} | PBO(ov)={pbo_overlap['pbo']}")
    print(f"  Macro states: {macro_counts}")
    for rk, rv in routers.items():
        s = rv["summary"]
        sp = router_splits[rk]
        print(f"  [{rk:28s}] Full={s['mean_annual_return_fixed_pct']:+6.2f}R/y Sh={s['sharpe_ddof1']:+5.2f} DD={s['max_dd_pct_peak_to_trough']:5.2f}% WD={s['worst_day_pct']:+6.2f}% >=30R:{s['years_ge_30r']}/{s['n_years']} | Val22-23={sp['validation_2022_2023_3rdgen']['total_return_pct']:+6.2f}% Hold24-26={sp['holdout_2024_2026_3rdgen']['total_return_pct']:+6.2f}%")
    print(f"  Flagship c1.5x Full: {fl_c15['summary']['total_return_fixed_pct']:+.2f}% | DSR_disc={dsr_disc['dsr']:.4f}")
    print("  Failed gates:", out_summary["failed_gates"])


if __name__ == "__main__":
    main()
