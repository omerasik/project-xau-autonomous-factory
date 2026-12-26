"""Phase 3 Causal Adaptive Meta-Router Evaluation & Exact Decimal Reconciliation.

Strictly transparent scientific protocol:
  - Candidate pool (`artifacts/phase3_brain_memory.json`) was produced purely inside
    Discovery (<= 2021-12-31) via 2D plateau selection, 3-era consistency, genetic
    mutation, and causal regime-bleed masking.
  - Explicitly records `PHASE3_EVAL_2022_2023` and `PHASE3_EVAL_2024_2026` as
    `2nd_generation_oos_after_v1_v2` (NEVER falsely claimed as virgin holdout!).
  - Reconciles EVERY selected sleeve Exact Decimal == C (`abs_diff_r < 1e-5`).
  - Evaluates 4 meta-routers head-to-head with exact 1% risk & prop-firm DD rules.
"""

from __future__ import annotations

import gc
import json
import math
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
    _summarize_daily_series,
    causal_online_expectancy_gate,
    filter_trades_by_causal_regime_mask,
    simulate_causal_exp3_adaptive_portfolio,
    simulate_causal_regime_specialist_router,
)
from xau_factory.adaptive.regimes import REGIME_NAMES
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import BacktestResult
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.portfolio.prop_portfolio import (
    align_sleeve_daily_returns,
    fit_inv_vol_weights_discovery,
    get_sleeve_start_days,
    run_rolling_prop_challenge,
    select_uncorrelated_sleeves_discovery,
    simulate_prop_portfolio,
)
from xau_factory.validation.scientific_suite import block_bootstrap_ci, cpcv_pbo, psr_and_dsr

OUT_DIR = ROOT / "deliverables" / "phase3"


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


def _plot_phase3_charts(
    out_dir: Path,
    routers: dict[str, dict[str, Any]],
    flagship_key: str,
    scalp_rows: list[dict[str, Any]],
    swing_best_by_tf: dict[str, float],
    fam_reg_mean: dict[str, dict[str, float]],
    challenges_p3: dict[str, dict[str, Any]],
    p2_summary: dict[str, Any] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fl = routers[flagship_key]
    dates = pd.to_datetime(fl["day_ids"] * 86400, unit="s", utc=True)

    # 1. Router comparison equity curves (fixed % of initial $100k)
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    for k, rc in routers.items():
        d_k = pd.to_datetime(rc["day_ids"] * 86400, unit="s", utc=True)
        sh = rc["summary"]["sharpe_ddof1"]
        ann = rc["summary"]["mean_annual_return_fixed_pct"]
        # Normalize large 1%-per-sleeve equity to cumulative % for readable overlay
        ax.plot(d_k, (rc["equity_fixed"] / 100_000.0 - 1.0) * 100.0, label=f"{k} (Sh={sh:.2f}, {ann:+.1f}%/yr)", linewidth=1.4)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0, label="2nd-Gen OOS 2022")
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0, label="2nd-Gen OOS 2024")
    ax.set_title("Phase 3 Causal Adaptive Meta-Routers — Fixed-Base Cumulative Return (%)")
    ax.set_ylabel("Cumulative Return (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_router_comparison_equity.png", dpi=135)
    plt.close(fig)

    # 2. Scalp (2m..12m) vs Swing (30m..1D) decay chart
    fig, ax = plt.subplots(figsize=(12, 4.6))
    xau_scalp = sorted([r for r in scalp_rows if r["symbol"] == "XAUUSD"], key=lambda x: x["tf_minutes"])
    labels = [r["timeframe"] for r in xau_scalp]
    raw_vals = [r["best_raw_ann_r"] for r in xau_scalp]
    plat_vals = [r["best_plateau_ann_r"] if r["best_plateau_ann_r"] is not None else 0.0 for r in xau_scalp]
    for sw_tf in ("30m", "1H", "2H", "4H", "6H", "8H", "12H", "1D"):
        if sw_tf in swing_best_by_tf:
            labels.append(sw_tf)
            raw_vals.append(swing_best_by_tf[sw_tf])
            plat_vals.append(swing_best_by_tf[sw_tf])
    xs = np.arange(len(labels))
    w = 0.38
    ax.bar(xs - w / 2, raw_vals, width=w, label="Best Raw Net R/yr (incl. needle)", color="#94a3b8", edgecolor="black", linewidth=0.3)
    ax.bar(xs + w / 2, plat_vals, width=w, label="Verified Plateau Net R/yr", color="#2563eb", edgecolor="black", linewidth=0.3)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=25)
    ax.set_title("XAU/USD Micro-Scalp (2m..12m) vs Swing (30m..1D) — Cost Drag & Plateau Survival")
    ax.set_ylabel("Discovery Mean Annual R")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_scalp_vs_swing_decay.png", dpi=135)
    plt.close(fig)

    # 3. Dynamic weight evolution stacked area (ONLINE_EXP3_VOLTARGET)
    if "weight_history" in routers.get("ONLINE_EXP3_VOLTARGET", {}):
        wh: pd.DataFrame = routers["ONLINE_EXP3_VOLTARGET"]["weight_history"]
        wh_m = wh.copy()
        wh_m.index = pd.to_datetime(wh_m.index * 86400, unit="s", utc=True)
        wh_m = wh_m.resample("ME").mean().fillna(0.0)
        fig, ax = plt.subplots(figsize=(12.2, 4.8))
        ax.stackplot(wh_m.index, wh_m.to_numpy().T, labels=[c[:16] for c in wh_m.columns], alpha=0.85)
        ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", linewidth=1.0)
        ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0)
        ax.set_ylim(0, 1.0)
        ax.set_title("Causal ONLINE_EXP3 Router — Monthly Dynamic Capital Allocation Weights")
        ax.set_ylabel("Portfolio Weight Share")
        ax.legend(loc="upper left", ncol=4, fontsize=6.8, framealpha=0.85)
        fig.tight_layout()
        fig.savefig(out_dir / "phase3_dynamic_weights_evolution.png", dpi=135)
        plt.close(fig)

    # 4. Family x Regime mean R heatmap (Discovery)
    if fam_reg_mean:
        fams = sorted(fam_reg_mean.keys())[:18]
        r_names = [REGIME_NAMES[i] for i in range(8)]
        mat = np.zeros((len(fams), len(r_names)), dtype=np.float64)
        for i, fm in enumerate(fams):
            for j, rn in enumerate(r_names):
                mat[i, j] = fam_reg_mean[fm].get(rn, 0.0)
        fig, ax = plt.subplots(figsize=(11.5, 7.2))
        vlim = max(0.2, float(np.max(np.abs(mat))))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vlim, vmax=vlim, aspect="auto")
        ax.set_xticks(range(len(r_names))); ax.set_xticklabels(r_names, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(fams))); ax.set_yticklabels(fams, fontsize=8)
        for i in range(len(fams)):
            for j in range(len(r_names)):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=6.2, color="black")
        ax.set_title("Strategy Family × Causal Market Regime — Discovery Mean R/Trade")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        fig.tight_layout()
        fig.savefig(out_dir / "phase3_regime_heatmap.png", dpi=135)
        plt.close(fig)

    # 5. Annual returns bar chart for flagship Phase 3 adaptive router
    ay = fl["annual_years"]
    yrs = [r["year"] for r in ay]
    vals = [r["fixed_return_pct"] for r in ay]
    cols = ["#16a34a" if v >= 25.0 else ("#3b82f6" if v > 0 else "#dc2626") for v in vals]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(yrs, vals, color=cols, edgecolor="black", linewidth=0.35)
    ax.axhline(25.0, color="green", linestyle="--", linewidth=1.0, label="25%/yr Target")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(f"Phase 3 Flagship Router ({flagship_key}) — Calendar-Year Return (%)")
    ax.set_ylabel("Fixed-Base Return (%)")
    ax.set_xticks(yrs); ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_annual_returns_1pct.png", dpi=135)
    plt.close(fig)

    # 6. Rolling FTMO/FundedNext pass rates comparison: Phase 2 vs Phase 3 flagship
    splits = ["discovery", "validation", "holdout"]
    x = np.arange(len(splits))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    p3_p12 = [challenges_p3[s]["static"]["p1_p2_pass_rate_pct"] for s in splits]
    p3_tr = [challenges_p3[s]["trailing"]["p1_p2_pass_rate_pct"] for s in splits]
    p2_p12 = [p2_summary["prop_challenges"][s]["static"]["p1_p2_pass_rate_pct"] for s in splits] if p2_summary else [0.0, 0.0, 0.0]
    ax.bar(x - w, p2_p12, width=w, label="Phase 2 Argmax Static P1+P2", color="#94a3b8", edgecolor="black", linewidth=0.35)
    ax.bar(x, p3_p12, width=w, label=f"Phase 3 ({flagship_key}) Static P1+P2", color="#2563eb", edgecolor="black", linewidth=0.35)
    ax.bar(x + w, p3_tr, width=w, label=f"Phase 3 ({flagship_key}) Trailing P1+P2", color="#10b981", edgecolor="black", linewidth=0.35)
    ax.set_xticks(x); ax.set_xticklabels(["Discovery\n(2004–2021)", "2nd-Gen OOS\n(2022–2023)", "2nd-Gen OOS\n(2024–2026)"])
    ax.set_ylabel("Challenge Pass Rate (%)")
    ax.set_ylim(0, 105)
    for i in range(len(splits)):
        ax.text(x[i] - w, p2_p12[i] + 1.5, f"{p2_p12[i]:.0f}%", ha="center", fontsize=8)
        ax.text(x[i], p3_p12[i] + 1.5, f"{p3_p12[i]:.0f}%", ha="center", fontsize=8)
        ax.text(x[i] + w, p3_tr[i] + 1.5, f"{p3_tr[i]:.0f}%", ha="center", fontsize=8)
    ax.set_title("Rolling $100k Prop Challenge Pass Rates — Phase 2 Argmax vs Phase 3 Plateau+Adaptive")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_prop_challenge_comparison.png", dpi=135)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mem_path = ROOT / "artifacts" / "phase3_brain_memory.json"
    if not mem_path.exists():
        raise FileNotFoundError(f"Missing {mem_path} — run run_phase3_plateau_brain.py first!")
    brain_mem = json.loads(mem_path.read_text(encoding="utf-8"))
    survivors = brain_mem["survivors"]

    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    c_xau = ledger.cumulative_counts("project_xau_v1")["exact_backtests"]
    c_mul = ledger.cumulative_counts("project_xau_multi_v2")["exact_backtests"]
    c_sc = ledger.cumulative_counts("project_xau_phase3_scalp")["exact_backtests"]
    c_pl = ledger.cumulative_counts("project_xau_phase3_plateau")["exact_backtests"]
    c_ev = ledger.cumulative_counts("project_xau_phase3_evolution")["exact_backtests"]
    total_n_trials = max(c_xau + c_mul + c_sc + c_pl + c_ev, 1)
    print(f"=== PHASE 3 VALIDATION | TRUE Cumulative N_trials = {total_n_trials:,} (XAU={c_xau:,} Multi={c_mul:,} Scalp={c_sc:,} Plat={c_pl:,} Evo={c_ev:,}) ===")

    # Stage 1: Discovery-only daily alignment of survivors for uncorrelated selection & CPCV PBO
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    disc_res_map: dict[str, BacktestResult] = {}
    disc_scores: dict[str, float] = {}
    disc_assets: dict[str, str] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for sv in survivors:
        by_sym.setdefault(sv["symbol"], []).append(sv)
        meta_by_id[sv["sleeve_id"]] = sv

    for sym, sv_list in by_sym.items():
        spec = ASSET_SPECS[sym]
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        d_cut = DISCOVERY_END_NS + 86_400_000_000_000
        ts_all = raw["ts_ns"].to_numpy(np.int64)
        m_end = int(np.searchsorted(ts_all, d_cut, side="right"))
        b_ts = ts_all[:m_end]; b_o = raw["open"].to_numpy(np.float64)[:m_end]
        b_h = raw["high"].to_numpy(np.float64)[:m_end]; b_l = raw["low"].to_numpy(np.float64)[:m_end]
        b_c = raw["close"].to_numpy(np.float64)[:m_end]; b_v = raw["volume"].to_numpy(np.float64)[:m_end]
        del raw, ts_all
        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        banks_cache: dict[str, Any] = {}
        for sv in sv_list:
            tf = sv["timeframe"]
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                if sv["source_pool"] == "scalp" and d_e > 900_000:
                    bd = bd.slice_mask(np.arange(len(bd)) >= (d_e - 900_000))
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
            rd = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, d_e, record_trades=False)
            disc_res_map[sv["sleeve_id"]] = rd
            disc_scores[sv["sleeve_id"]] = sv["disc_score"]
            disc_assets[sv["sleeve_id"]] = sym
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    disc_daily_active = align_sleeve_daily_returns(disc_res_map, mask_pre_start=True)
    selected_names = select_uncorrelated_sleeves_discovery(
        disc_daily_active, disc_scores, disc_assets,
        max_corr=0.35, max_sleeves=14, max_per_asset=2,
    )
    if len(selected_names) < 2:
        raise RuntimeError(f"Insufficient Phase 3 uncorrelated sleeves: {len(selected_names)}")
    init_weights = fit_inv_vol_weights_discovery(disc_daily_active, selected_names)
    print(f"=== Selected {len(selected_names)} Uncorrelated Phase 3 Plateau Sleeves ===")

    # Record 2nd-generation OOS evaluation honestly!
    ledger.record_window_open("PHASE3_EVAL_2022_2023", "PHASE3_ADAPTIVE", "2nd_generation_oos_after_v1_v2", {"n_sleeves": len(selected_names)})
    ledger.record_window_open("PHASE3_EVAL_2024_2026", "PHASE3_ADAPTIVE", "2nd_generation_oos_after_v1_v2", {"n_sleeves": len(selected_names)})

    # Stage 2: Exact Decimal == C reconciliation on full history for EVERY selected sleeve
    full_exact: dict[str, BacktestResult] = {}
    full_c15: dict[str, BacktestResult] = {}
    full_hybrid_trades: dict[str, list[Any]] = {}
    full_masked_trades: dict[str, list[Any]] = {}
    sleeve_reports: list[dict[str, Any]] = []
    sel_by_sym: dict[str, list[str]] = {}
    for nm in selected_names:
        sel_by_sym.setdefault(disc_assets[nm], []).append(nm)

    for sym, nms in sel_by_sym.items():
        spec = ASSET_SPECS[sym]
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        b_ts = raw["ts_ns"].to_numpy(np.int64); b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64); b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64); b_v = raw["volume"].to_numpy(np.float64)
        del raw
        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        banks_cache = {}
        cm15 = type(spec.cost_model)(**{**asdict(spec.cost_model), "cost_multiplier": 1.5})

        for nm in nms:
            sv = meta_by_id[nm]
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
            # Apply Discovery-locked causal regime-bleed mask + online shadow expectancy gate!
            m_tr = filter_trades_by_causal_regime_mask(dec.trades, sv["disabled_regimes"])
            h_tr, h_info = causal_online_expectancy_gate(m_tr, lookback_trades=25, pause_thresh=-0.05, resume_thresh=0.05)
            full_masked_trades[nm] = m_tr
            full_hybrid_trades[nm] = h_tr

            disc_r = sum(t.realized_r for t in dec.trades if t.exit_year <= 2021)
            val_r = sum(t.realized_r for t in dec.trades if 2022 <= t.exit_year <= 2023)
            hold_r = sum(t.realized_r for t in dec.trades if t.exit_year >= 2024)
            hyb_oos_r = sum(t.realized_r for t in h_tr if t.exit_year >= 2022)

            sdir = OUT_DIR / "sleeves" / nm
            sdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([asdict(t) for t in dec.trades]).to_csv(sdir / "trades_exact_decimal.csv", index=False)
            (sdir / f"{nm}.pine").write_text(export_to_pinescript_v5(g, status_label="PHASE3_PLATEAU_RESEARCH"), encoding="utf-8")
            (sdir / "genome.json").write_text(g.to_json(), encoding="utf-8")

            sleeve_reports.append({
                "sleeve_id": nm, "symbol": sym, "asset_class": spec.asset_class,
                "timeframe": tf, "source_pool": sv["source_pool"], "family": sv["family"],
                "weight_inv_vol": round(init_weights[nm], 4),
                "disabled_regimes": [REGIME_NAMES[i] for i in sv["disabled_regimes"]],
                "reconciled": ok, "abs_diff_r": round(diff, 10),
                "n_trades": dec.n_trades, "full_net_r": round(dec.total_net_r, 2),
                "disc_net_r": round(disc_r, 2), "val_22_23_r": round(val_r, 2), "hold_24_26_r": round(hold_r, 2),
                "hybrid_oos_22_26_r": round(hyb_oos_r, 2), "shadow_paused_trades": h_info["n_paused_shadow"],
                "max_dd_r": round(dec.max_dd_r, 2), "cost_1_5x_full_r": round(c15.total_net_r, 2),
                "disc_sharpe": sv["disc_sharpe"],
                "plateau_q25_ann_r": sv["plateau_meta"].get("plateau_q25_ann_r"),
                "plateau_pos_frac": sv["plateau_meta"].get("plateau_pos_frac"),
            })
            print(f"  [VERIFIED] {nm:26s} | {tf:3s} {sv['family']:18s} | Full={dec.total_net_r:+6.1f}R (Val={val_r:+5.1f} Hold={hold_r:+5.1f}) | c1.5x={c15.total_net_r:+6.1f}R | diff={diff:.1e}")
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    full_daily = align_sleeve_daily_returns(full_exact, mask_pre_start=False)
    full_daily_c15 = align_sleeve_daily_returns(full_c15, mask_pre_start=False)
    all_day_ids = full_daily.index.to_numpy(np.int64)
    active_start_days = get_sleeve_start_days(full_exact)
    weights_eq = {nm: 1.0 / len(selected_names) for nm in selected_names}

    # Build hybrid (masked + online shadow-gated) daily DataFrame aligned strictly to all_day_ids
    hyb_cols = {nm: _trades_to_daily_series(full_hybrid_trades[nm], all_day_ids, risk_per_trade=0.01) for nm in selected_names}
    hyb_daily = pd.DataFrame(hyb_cols, index=all_day_ids)

    # Evaluate ALL 4 Meta-Routers head-to-head!
    routers = {
        "STATIC_EQUAL_1PCT": simulate_prop_portfolio(
            full_daily, selected_names, weights_eq, risk_scale=float(len(selected_names)),
            active_start_days=active_start_days,
        ),
        "REGIME_SPECIALIST_MOE_1PCT": simulate_causal_regime_specialist_router(
            {nm: full_exact[nm].trades for nm in selected_names}, all_day_ids,
            risk_per_trade=0.01, max_concurrent_risk=0.04, decay=0.95, min_obs=8, allow_cash=True,
        ),
        "ONLINE_EXP3_VOLTARGET": simulate_causal_exp3_adaptive_portfolio(
            full_daily, selected_names, active_start_days, init_weights,
            eta=4.0, vol_window=60, target_ann_vol=0.14, pause_next_day_thresh=-0.03,
        ),
        "HYBRID_PLATEAU_REGIME_EXP3": simulate_causal_exp3_adaptive_portfolio(
            hyb_daily, selected_names, active_start_days, init_weights,
            eta=4.0, vol_window=60, target_ann_vol=0.14, pause_next_day_thresh=-0.03,
        ),
    }

    flagship_key = "HYBRID_PLATEAU_REGIME_EXP3"
    fl = routers[flagship_key]
    fl_ret = fl["daily_returns"]
    fl_c15 = simulate_causal_exp3_adaptive_portfolio(
        full_daily_c15, selected_names, active_start_days, init_weights,
        eta=4.0, vol_window=60, target_ann_vol=0.14, pause_next_day_thresh=-0.03,
    )

    disc_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // 86_400_000_000_000)
    full_u_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // 86_400_000_000_000)
    val_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // 86_400_000_000_000)
    d_m = all_day_ids <= disc_cut
    du_m = (all_day_ids >= full_u_start) & (all_day_ids <= disc_cut)
    v_m = (all_day_ids > disc_cut) & (all_day_ids <= val_end)
    h_m = all_day_ids > val_end

    router_splits: dict[str, dict[str, Any]] = {}
    challenges_all: dict[str, dict[str, Any]] = {}
    for rk, rv in routers.items():
        rr = rv["daily_returns"]
        rd = rv["day_ids"]
        dm_r = rd <= disc_cut; dum_r = (rd >= full_u_start) & (rd <= disc_cut)
        vm_r = (rd > disc_cut) & (rd <= val_end); hm_r = rd > val_end
        router_splits[rk] = {
            "discovery": _split_stats(rr[dm_r], rd[dm_r]),
            "discovery_full_universe_2017_2021": _split_stats(rr[dum_r], rd[dum_r]),
            "validation_2022_2023_2ndgen": _split_stats(rr[vm_r], rd[vm_r]),
            "holdout_2024_2026_2ndgen": _split_stats(rr[hm_r], rd[hm_r]),
        }
        challenges_all[rk] = {
            "discovery": {"static": run_rolling_prop_challenge(rr[dm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[dm_r], trailing=True)},
            "discovery_full_universe_2017_2021": {"static": run_rolling_prop_challenge(rr[dum_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[dum_r], trailing=True)},
            "validation": {"static": run_rolling_prop_challenge(rr[vm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[vm_r], trailing=True)},
            "holdout": {"static": run_rolling_prop_challenge(rr[hm_r], trailing=False), "trailing": run_rolling_prop_challenge(rr[hm_r], trailing=True)},
        }

    # Discovery-only CPCV PBO comparison vs Phase 2 (0.9286)!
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

    checks = {
        "all_sleeves_reconciled": all(s["reconciled"] for s in sleeve_reports),
        "sharpe_ge_1_5_full": fl["summary"]["sharpe_ddof1"] >= 1.5,
        "annual_return_ge_25pct_full": fl["summary"]["mean_annual_return_fixed_pct"] >= 25.0,
        "max_dd_le_10pct_full": fl["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
        "worst_day_gt_minus_5pct": fl["summary"]["worst_day_pct"] > -5.0,
        "val_2022_2023_positive": router_splits[flagship_key]["validation_2022_2023_2ndgen"]["total_return_pct"] > 0.0,
        "holdout_2024_2026_positive": router_splits[flagship_key]["holdout_2024_2026_2ndgen"]["total_return_pct"] > 0.0,
        "cost_1_5x_positive": fl_c15["summary"]["total_return_fixed_pct"] > 0.0,
        "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
        "pbo_le_0_30": pbo_main["pbo"] <= 0.30,
    }
    status = "PHASE3_CANDIDATE_FOR_PAPER_FORWARD" if all(checks.values()) else "REJECTED_RESEARCH_ONLY"

    scalp_p = OUT_DIR / "scalp_sweep_summary.json"
    scalp_rows = json.loads(scalp_p.read_text())["rows"] if scalp_p.exists() else []
    p2_p = ROOT / "deliverables" / "multi_asset" / "multi_asset_validation_summary.json"
    p2_sum = json.loads(p2_p.read_text()) if p2_p.exists() else None
    swing_best_xau: dict[str, float] = {}
    for sv in survivors:
        if sv["symbol"] == "XAUUSD" and sv["source_pool"] == "swing":
            tf = sv["timeframe"]
            ann = sv["plateau_meta"].get("plateau_median_ann_r", sv["disc_net_r"] / max(sv["disc_years_eff"], 1.0))
            if tf not in swing_best_xau or ann > swing_best_xau[tf]:
                swing_best_xau[tf] = float(ann)

    _plot_phase3_charts(
        OUT_DIR, routers, flagship_key, scalp_rows, swing_best_xau,
        brain_mem["family_regime_mean_r"], challenges_all[flagship_key], p2_sum,
    )

    out_summary = {
        "status": status,
        "oos_note": "2nd_generation_oos_after_v1_v2 (NOT virgin holdout; requires fresh paper forward test!)",
        "flagship_router": flagship_key,
        "cumulative_exact_backtests": {
            "xau_v1": c_xau, "multi_v2": c_mul, "phase3_scalp": c_sc,
            "phase3_plateau": c_pl, "phase3_evolution": c_ev, "total": total_n_trials,
        },
        "checks": checks,
        "failed_gates": [k for k, v in checks.items() if not v],
        "pbo_comparison": {
            "phase2_argmax_long_2004_2021": p2_sum["pool_cpcv_pbo_long_2004_2021"]["pbo"] if p2_sum else None,
            "phase3_plateau_long_2004_2021": pbo_long["pbo"],
            "phase3_plateau_overlap_2017_2021": pbo_overlap["pbo"],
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
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "phase3_validation_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.DataFrame(fl["annual_years"]).to_csv(OUT_DIR / "phase3_flagship_annual_returns.csv", index=False)

    print(f"\n=== PHASE 3 COMPLETE in {out_summary['elapsed_sec']}s | VERDICT: {status} ===")
    print(f"  PBO(long) Phase 2 = {out_summary['pbo_comparison']['phase2_argmax_long_2004_2021']} -> Phase 3 = {pbo_long['pbo']} | PBO(overlap) = {pbo_overlap['pbo']}")
    for rk, rv in routers.items():
        s = rv["summary"]
        sp = router_splits[rk]
        print(f"  [{rk:26s}] Full={s['mean_annual_return_fixed_pct']:+6.2f}%/y Sh={s['sharpe_ddof1']:+5.2f} DD={s['max_dd_pct_peak_to_trough']:5.2f}% WD={s['worst_day_pct']:+6.2f}% | Val22-23={sp['validation_2022_2023_2ndgen']['total_return_pct']:+6.2f}% Hold24-26={sp['holdout_2024_2026_2ndgen']['total_return_pct']:+6.2f}%")
    print("  Failed gates:", out_summary["failed_gates"])


if __name__ == "__main__":
    main()
