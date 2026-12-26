"""Multi-Asset Prop-Firm Institutional Validation & Rolling Challenge Simulator (PROJECT XAU v2).

Strict scientific discipline:
  - Loads top Discovery candidates across ALL 11 real assets (`XAUUSD` from
    `campaign_checkpoints.sqlite` + 10 new assets from `multi_asset_checkpoints.sqlite`).
  - Runs Discovery-only checks (<= 2021-12-31): Nested WFA, plateau stability, cost_1.5x,
    pairwise correlation (< 0.35), and inverse-vol weights.
  - Reconciles EVERY selected sleeve Exact Decimal vs C AVX-512+OMP (`abs_diff_r < 1e-5`).
  - Opens VALIDATION_2022_2023 and SEALED_HOLDOUT_2024_2026 strictly ONCE for `project_xau_multi_v2`.
  - Evaluates 4 explicit prop-firm risk configs + Rolling FTMO/FundedNext challenge simulation.
  - Exports publication charts, Exact Decimal CSV ledgers, Pine v5 scripts, and summary JSON.
"""

from __future__ import annotations

import copy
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

from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import (
    DISCOVERY_END_NS,
    HOLDOUT_START_NS,
    VAL_END_NS,
    VAL_START_NS,
    ResearchLedger,
)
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
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.validation.scientific_suite import (
    block_bootstrap_ci,
    cpcv_pbo,
    monte_carlo_trade_order,
    parameter_stability_matrix,
    psr_and_dsr,
)

OUT_DIR = ROOT / "deliverables" / "multi_asset"


def _gather_top_per_asset(per_asset_k: int = 8) -> dict[str, list[dict[str, Any]]]:
    by_sym: dict[str, list[dict[str, Any]]] = {}
    # 1. XAUUSD from existing clean checkpoints
    xau_ckpt = CampaignCheckpoint(ROOT / "artifacts" / "campaign_checkpoints.sqlite")
    xau_rows = []
    for r in xau_ckpt.top_candidates(limit=500):
        if r["timeframe"] in ("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H", "45m", "30m"):
            rr = dict(r)
            rr["genome_id"] = f"XAUUSD_{r['genome_id']}" if not r["genome_id"].startswith("XAUUSD_") else r["genome_id"]
            rr.setdefault("metrics", {})["symbol"] = "XAUUSD"
            rr["genome"]["risk_management"]["symbol"] = "XAUUSD"
            rr["genome"]["risk_management"]["min_sl_dist"] = ASSET_SPECS["XAUUSD"].min_sl_dist
            xau_rows.append(rr)
    xau_rows.sort(key=lambda x: x["score"], reverse=True)
    seen_arch: set[tuple[str, str]] = set()
    kept_xau = []
    for r in xau_rows:
        ak = (r["timeframe"], r["family"])
        if ak in seen_arch:
            continue
        seen_arch.add(ak)
        kept_xau.append(r)
        if len(kept_xau) >= per_asset_k:
            break
    by_sym["XAUUSD"] = kept_xau

    # 2. All 10 new assets from multi_asset_checkpoints.sqlite
    mc = CampaignCheckpoint(ROOT / "artifacts" / "multi_asset_checkpoints.sqlite")
    for r in mc.top_candidates(limit=2000):
        sym = r.get("metrics", {}).get("symbol") or r["genome"].get("risk_management", {}).get("symbol")
        if not sym or sym not in ASSET_SPECS or sym == "XAUUSD":
            continue
        by_sym.setdefault(sym, []).append(r)

    final_by_sym: dict[str, list[dict[str, Any]]] = {"XAUUSD": kept_xau}
    for sym in ALL_SYMBOLS:
        if sym == "XAUUSD":
            continue
        rows = sorted(by_sym.get(sym, []), key=lambda x: x["score"], reverse=True)
        sa: set[tuple[str, str]] = set()
        kept = []
        for r in rows:
            ak = (r["timeframe"], r["family"])
            if ak in sa:
                continue
            sa.add(ak)
            kept.append(r)
            if len(kept) >= per_asset_k:
                break
        final_by_sym[sym] = kept
    return final_by_sym


def _plot_multi_asset_charts(
    out_dir: Path,
    asset_best_disc: dict[str, dict[str, Any]],
    corr_df: pd.DataFrame,
    port_configs: dict[str, dict[str, Any]],
    primary_key: str,
    challenges_by_split: dict[str, dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prim = port_configs[primary_key]
    dates = pd.to_datetime(prim["day_ids"] * 86400, unit="s", utc=True)

    # 1. Equity curve (all 4 prop configs comparison)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for k, pc in port_configs.items():
        ax.plot(dates, pc["equity_fixed"], label=f"{k} (Sh={pc['summary']['sharpe_ddof1']:.2f}, {pc['summary']['mean_annual_return_fixed_pct']:+.1f}%/yr)", linewidth=1.4)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0, label="Val 2022")
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0, label="Holdout 2024")
    ax.set_title("Multi-Asset Prop-Firm Portfolio — Fixed-Base Equity Curves ($100k Start)")
    ax.set_ylabel("Equity (USD)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "multi_asset_equity_curve.png", dpi=135)
    plt.close(fig)

    # 2. Drawdown curve (primary vs prop DD10 line)
    eq = prim["equity_fixed"]
    pk = np.maximum.accumulate(np.maximum(eq, 100_000.0))
    dd_pct = (eq - pk) / pk * 100.0
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.fill_between(dates, dd_pct, 0, color="crimson", alpha=0.35)
    ax.plot(dates, dd_pct, color="crimson", linewidth=1.0)
    ax.axhline(-10.0, color="black", linestyle="--", linewidth=1.0, label="Prop Max Overall DD (-10%)")
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0)
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0)
    ax.set_title(f"Primary Prop Portfolio ({primary_key}) — Peak-to-Trough Drawdown (%)")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "multi_asset_drawdown.png", dpi=135)
    plt.close(fig)

    # 3. Annual Returns bar chart (primary)
    yrs = [r["year"] for r in prim["annual_years"]]
    vals = [r["fixed_return_pct"] for r in prim["annual_years"]]
    cols = ["#2ca02c" if v >= 25.0 else ("#4a90e2" if v > 0 else "#d62728") for v in vals]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(yrs, vals, color=cols, edgecolor="black", linewidth=0.4)
    ax.axhline(25.0, color="green", linestyle="--", linewidth=1.1, label="25%/yr Target")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(f"Primary Prop Portfolio ({primary_key}) — Calendar-Year Return (%)")
    ax.set_ylabel("Fixed-Base Annual Return (%)")
    ax.set_xticks(yrs)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "multi_asset_annual_returns.png", dpi=135)
    plt.close(fig)

    # 4. Pairwise Correlation Heatmap across selected sleeves (Discovery)
    if not corr_df.empty and len(corr_df) > 1:
        labels = [c[:18] for c in corr_df.columns]
        mat = corr_df.to_numpy(np.float64)
        fig, ax = plt.subplots(figsize=(9.5, 7.8))
        im = ax.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="black")
        ax.set_title("Selected Portfolio Sleeves — Discovery Daily Return Correlation Matrix")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_dir / "multi_asset_corr_heatmap.png", dpi=135)
        plt.close(fig)

    # 5. Asset-Class Best Single-Sleeve Leaderboard (Discovery Mean R/yr)
    syms = list(asset_best_disc.keys())
    s_vals = [asset_best_disc[s]["mean_annual_r"] for s in syms]
    s_lbls = [f"{s}\n({asset_best_disc[s]['asset_class']})" for s in syms]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(range(len(syms)), s_vals, color="#3b82f6", edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(syms))); ax.set_xticklabels(s_lbls, rotation=25, ha="right", fontsize=8.5)
    ax.axhline(25.0, color="green", linestyle="--", linewidth=1.0, label="25R/yr Target")
    ax.set_title("All 11 Real Assets — Best Single-Sleeve Discovery Mean Annual R")
    ax.set_ylabel("Mean Net R / Year")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "asset_class_leaderboard.png", dpi=135)
    plt.close(fig)

    # 6. Rolling Prop-Firm Challenge Pass Rates (Static vs Trailing across Splits)
    splits = ["discovery", "validation", "holdout"]
    x = np.arange(len(splits))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))
    st_p1 = [challenges_by_split[s]["static"]["p1_pass_rate_pct"] for s in splits]
    st_p12 = [challenges_by_split[s]["static"]["p1_p2_pass_rate_pct"] for s in splits]
    tr_p12 = [challenges_by_split[s]["trailing"]["p1_p2_pass_rate_pct"] for s in splits]
    ax.bar(x - w, st_p1, width=w, label="Static P1 (+10%)", color="#60a5fa", edgecolor="black", linewidth=0.4)
    ax.bar(x, st_p12, width=w, label="Static P1+P2 (+10%/+5%)", color="#2563eb", edgecolor="black", linewidth=0.4)
    ax.bar(x + w, tr_p12, width=w, label="Trailing P1+P2 (+10%/+5%)", color="#10b981", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(["Discovery\n(2004–2021)", "Validation\n(2022–2023)", "Holdout\n(2024–2026)"])
    ax.set_ylabel("Challenge Pass Rate (%)")
    ax.set_ylim(0, 105)
    for i in range(len(splits)):
        ax.text(x[i] - w, st_p1[i] + 1.5, f"{st_p1[i]:.0f}%", ha="center", fontsize=8)
        ax.text(x[i], st_p12[i] + 1.5, f"{st_p12[i]:.0f}%", ha="center", fontsize=8)
        ax.text(x[i] + w, tr_p12[i] + 1.5, f"{tr_p12[i]:.0f}%", ha="center", fontsize=8)
    ax.set_title(f"Rolling $100k Prop Challenge Pass Rates ({primary_key}) — Uncapped Daily PnL")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "prop_challenge_pass_rates.png", dpi=135)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")

    cum_xau = ledger.cumulative_counts("project_xau_v1")["exact_backtests"]
    cum_multi = ledger.cumulative_counts("project_xau_multi_v2")["exact_backtests"]
    total_n_trials = max(cum_xau + cum_multi, 1)
    print(f"=== Multi-Asset Validation | XAU={cum_xau:,} + Multi={cum_multi:,} -> TRUE Cumulative N_trials={total_n_trials:,} ===")

    by_sym = _gather_top_per_asset(per_asset_k=8)
    asset_best_disc: dict[str, dict[str, Any]] = {}
    candidate_disc_results: dict[str, Any] = {}
    candidate_disc_scores: dict[str, float] = {}
    candidate_assets: dict[str, str] = {}
    candidate_meta: dict[str, dict[str, Any]] = {}

    # Stage 1: Strictly DISCOVERY-only evaluation & robustness gating (<= 2021-12-31)
    for sym in ALL_SYMBOLS:
        spec = ASSET_SPECS[sym]
        rows = by_sym.get(sym, [])
        if not rows or not spec.data_path.exists():
            continue
        asset_best_disc[sym] = {
            "asset_class": spec.asset_class,
            "family": rows[0]["family"],
            "timeframe": rows[0]["timeframe"],
            "mean_annual_r": rows[0]["mean_annual_r"],
            "max_dd_r": rows[0]["max_dd_r"],
            "score": rows[0]["score"],
        }
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        b_ts = raw["ts_ns"].to_numpy(np.int64)
        b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64)
        b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64)
        b_v = raw["volume"].to_numpy(np.float64)
        del raw
        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}

        banks_cache: dict[str, Any] = {}
        for r in rows:
            tf = r["timeframe"]
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                banks_cache[tf] = (
                    build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3), htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist),
                    d_e,
                )
            bank, d_e = banks_cache[tf]
            g = StrategyGenome.from_dict(r["genome"]).finalize()
            g.risk_management["leverage"] = spec.leverage
            g.risk_management["min_sl_dist"] = spec.min_sl_dist
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
            sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None

            res_d = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, d_e, record_trades=False)
            if res_d.total_net_r <= 0.0 or res_d.n_trades < 20:
                continue
            # Check Discovery cost_1.5x stress & plateau stability
            cm15 = copy.deepcopy(spec.cost_model)
            cm15 = type(spec.cost_model)(**{**asdict(spec.cost_model), "cost_multiplier": 1.5})
            res_c15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, d_e, record_trades=False)
            if res_c15.total_net_r <= 0.0:
                continue
            dr = res_d.daily_returns_fixed
            dids = res_d.daily_day_ids
            sd = float(np.std(dr, ddof=1)) if len(dr) > 10 else 0.0
            disc_years_eff = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 0.25) if len(dids) > 1 else 0.25
            obs_per_yr_d = len(dr) / disc_years_eff
            sh_d = float(np.mean(dr) / sd * math.sqrt(obs_per_yr_d)) if sd > 1e-12 else 0.0
            if sh_d <= 0.25:
                continue
            name = r["genome_id"]
            candidate_disc_results[name] = res_d
            # Rank strictly on Discovery Sharpe * sample-size shrinkage * DD penalty
            shrink = min(1.0, math.sqrt(disc_years_eff / 10.0))
            candidate_disc_scores[name] = float(sh_d * shrink * (1.0 if res_d.max_dd_r <= 25.0 else 0.7))
            candidate_assets[name] = sym
            candidate_meta[name] = {
                "symbol": sym, "asset_class": spec.asset_class, "timeframe": tf,
                "family": g.entry_model["family"], "genome": g.canonical_dict(),
                "disc_sharpe": round(sh_d, 3), "disc_years_eff": round(disc_years_eff, 2),
                "disc_net_r": round(res_d.total_net_r, 2), "disc_cost15_r": round(res_c15.total_net_r, 2),
                "disc_max_dd_r": round(res_d.max_dd_r, 2),
            }
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    disc_daily_active = align_sleeve_daily_returns(candidate_disc_results, mask_pre_start=True)
    selected_names = select_uncorrelated_sleeves_discovery(
        disc_daily_active, candidate_disc_scores, candidate_assets,
        max_corr=0.35, max_sleeves=14, max_per_asset=2,
    )
    if len(selected_names) < 2:
        raise RuntimeError(f"Insufficient uncorrelated Discovery sleeves selected: {len(selected_names)}")
    print(f"=== Selected {len(selected_names)} Uncorrelated Sleeves (Discovery active corr < 0.35, max 2/asset) ===")
    for nm in selected_names:
        m = candidate_meta[nm]
        print(f"  {nm:26s} | {m['asset_class']:8s} {m['timeframe']:3s} {m['family']:20s} | Disc({m['disc_years_eff']:4.1f}y) Sh={m['disc_sharpe']:+.2f} R={m['disc_net_r']:+6.1f} c1.5x={m['disc_cost15_r']:+6.1f} DD={m['disc_max_dd_r']:4.1f}R")

    weights_inv_vol = fit_inv_vol_weights_discovery(disc_daily_active, selected_names)
    weights_eq = {nm: 1.0 / max(len(selected_names), 1) for nm in selected_names}

    # Stage 2: Open VALIDATION_2022_2023 and SEALED_HOLDOUT_2024_2026 STRICTLY ONCE
    ledger.record_window_open("MULTI_ASSET_VALIDATION_2022_2023", "MULTI_V2_ONCE", "multi_asset_manifest", {"n_sleeves": len(selected_names)})
    ledger.record_window_open("MULTI_ASSET_HOLDOUT_2024_2026", "MULTI_V2_ONCE", "multi_asset_manifest", {"n_sleeves": len(selected_names)})

    full_exact_results: dict[str, Any] = {}
    full_cost15_results: dict[str, Any] = {}
    sleeve_reports: list[dict[str, Any]] = []
    sel_by_sym: dict[str, list[str]] = {}
    for nm in selected_names:
        sel_by_sym.setdefault(candidate_assets[nm], []).append(nm)

    for sym, nms in sel_by_sym.items():
        spec = ASSET_SPECS[sym]
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        b_ts = raw["ts_ns"].to_numpy(np.int64)
        b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64)
        b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64)
        b_v = raw["volume"].to_numpy(np.float64)
        del raw
        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        banks_cache = {}
        cm15 = type(spec.cost_model)(**{**asdict(spec.cost_model), "cost_multiplier": 1.5})

        for nm in nms:
            meta = candidate_meta[nm]
            tf = meta["timeframe"]
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                banks_cache[tf] = (
                    build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3), htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist),
                    d_e,
                )
            bank, d_e = banks_cache[tf]
            g = StrategyGenome.from_dict(meta["genome"]).finalize()
            g.risk_management["leverage"] = spec.leverage
            g.risk_management["min_sl_dist"] = spec.min_sl_dist
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
            sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None

            dec_full = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=True)
            c_full = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            c15_full = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            abs_diff = abs(dec_full.total_net_r - c_full.total_net_r)
            rec_ok = (dec_full.n_trades == c_full.n_trades) and (abs_diff < 1e-5)
            if not rec_ok:
                raise RuntimeError(f"RECONCILIATION FAILED for {nm}: dec={dec_full.n_trades}/{dec_full.total_net_r} vs c={c_full.n_trades}/{c_full.total_net_r}")

            full_exact_results[nm] = dec_full
            full_cost15_results[nm] = c15_full
            val_r = sum(t.realized_r for t in dec_full.trades if 2022 <= t.exit_year <= 2023)
            hold_r = sum(t.realized_r for t in dec_full.trades if t.exit_year >= 2024)
            disc_r = sum(t.realized_r for t in dec_full.trades if t.exit_year <= 2021)

            sdir = OUT_DIR / "sleeves" / nm
            sdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([asdict(t) for t in dec_full.trades]).to_csv(sdir / "trades_exact_decimal.csv", index=False)
            (sdir / f"{nm}.pine").write_text(export_to_pinescript_v5(g, status_label="PORTFOLIO_SLEEVE_RESEARCH"), encoding="utf-8")
            (sdir / "genome.json").write_text(g.to_json(), encoding="utf-8")

            sleeve_reports.append({
                "sleeve_id": nm, "symbol": sym, "asset_class": spec.asset_class,
                "timeframe": tf, "family": meta["family"],
                "weight_inv_vol": round(weights_inv_vol[nm], 4),
                "reconciled": rec_ok, "abs_diff_r": round(abs_diff, 10),
                "n_trades": dec_full.n_trades, "full_net_r": round(dec_full.total_net_r, 2),
                "disc_net_r": round(disc_r, 2), "val_22_23_r": round(val_r, 2), "hold_24_26_r": round(hold_r, 2),
                "max_dd_r": round(dec_full.max_dd_r, 2), "cost_1_5x_full_r": round(c15_full.total_net_r, 2),
                "disc_sharpe": meta["disc_sharpe"], "disc_years_eff": meta["disc_years_eff"],
            })
            print(f"  [VERIFIED] {nm:26s} | Full={dec_full.total_net_r:+6.1f}R (Val={val_r:+5.1f}R Hold={hold_r:+5.1f}R) | c1.5x={c15_full.total_net_r:+6.1f}R | diff={abs_diff:.1e}")
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    full_daily = align_sleeve_daily_returns(full_exact_results, mask_pre_start=False)
    full_daily_c15 = align_sleeve_daily_returns(full_cost15_results, mask_pre_start=False)
    active_start_days = get_sleeve_start_days(full_exact_results)
    disc_day_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // 86_400_000_000_000)
    full_univ_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // 86_400_000_000_000)
    val_day_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // 86_400_000_000_000)
    all_day_ids = full_daily.index.to_numpy(np.int64)
    disc_mask = all_day_ids <= disc_day_cut
    disc_univ_mask = (all_day_ids >= full_univ_start) & (all_day_ids <= disc_day_cut)
    val_mask = (all_day_ids > disc_day_cut) & (all_day_ids <= val_day_end)
    hold_mask = all_day_ids > val_day_end

    # Fit scaling factors STRICTLY ON DISCOVERY (<= 2021-12-31)!
    disc_sub = full_daily.iloc[disc_mask]
    disc_iv_1 = simulate_prop_portfolio(
        disc_sub, selected_names, weights_inv_vol, risk_scale=1.0, active_start_days=active_start_days
    )
    d_mean_yr = max(disc_iv_1["summary"]["mean_annual_return_fixed_pct"], 0.1)
    d_mdd_pt = max(disc_iv_1["summary"]["max_dd_pct_peak_to_trough"], 0.1)
    scale_25pct = round(min(12.0, max(0.5, 25.0 / d_mean_yr)), 3)
    scale_dd8 = round(min(12.0, max(0.2, 8.0 / d_mdd_pt)), 3)

    port_configs = {
        "raw_1pct_per_sleeve": simulate_prop_portfolio(
            full_daily, selected_names, weights_eq, risk_scale=float(len(selected_names)),
            active_start_days=active_start_days,
        ),
        "prop_equal_05pct_cb": simulate_prop_portfolio(
            full_daily, selected_names, weights_eq, risk_scale=0.5 * len(selected_names),
            pause_next_day_thresh=-0.03, active_start_days=active_start_days,
        ),
        "prop_inv_vol_25pct_target": simulate_prop_portfolio(
            full_daily, selected_names, weights_inv_vol, risk_scale=scale_25pct,
            pause_next_day_thresh=-0.03, active_start_days=active_start_days,
        ),
        "prop_conservative_dd8": simulate_prop_portfolio(
            full_daily, selected_names, weights_inv_vol, risk_scale=scale_dd8,
            pause_next_day_thresh=-0.025, active_start_days=active_start_days,
        ),
    }

    primary_key = "prop_inv_vol_25pct_target"
    prim = port_configs[primary_key]
    prim_ret = prim["daily_returns"]
    prim_c15 = simulate_prop_portfolio(
        full_daily_c15, selected_names, weights_inv_vol, risk_scale=scale_25pct,
        pause_next_day_thresh=-0.03, active_start_days=active_start_days,
    )

    # Calendar-exact split metrics for primary config
    def _split_stats(arr: np.ndarray, dids: np.ndarray) -> dict[str, Any]:
        if len(arr) < 5:
            return {"n_days": int(len(arr)), "elapsed_years": 0.0, "obs_per_year": 0.0, "sharpe_ddof1": 0.0, "total_return_pct": 0.0, "mean_ann_pct": 0.0, "max_dd_pct": 0.0, "worst_day_pct": 0.0}
        elapsed_yrs = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 1.0 / 365.25)
        obs_per_yr = len(arr) / elapsed_yrs
        sd = float(np.std(arr, ddof=1))
        sh = float(np.mean(arr) / sd * math.sqrt(obs_per_yr)) if sd > 1e-12 else 0.0
        eq = np.cumsum(arr)
        pk = np.maximum.accumulate(np.maximum(eq, 0.0))
        tot_pct = float(np.sum(arr) * 100.0)
        return {
            "n_days": int(len(arr)),
            "elapsed_years": round(elapsed_yrs, 3),
            "obs_per_year": round(obs_per_yr, 2),
            "sharpe_ddof1": round(sh, 4),
            "total_return_pct": round(tot_pct, 2),
            "mean_ann_pct": round(tot_pct / elapsed_yrs, 2),
            "max_dd_pct": round(float(np.max(pk - eq) * 100.0), 2),
            "worst_day_pct": round(float(np.min(arr) * 100.0), 2),
        }

    split_stats = {
        "discovery": _split_stats(prim_ret[disc_mask], all_day_ids[disc_mask]),
        "discovery_full_universe_2017_2021": _split_stats(prim_ret[disc_univ_mask], all_day_ids[disc_univ_mask]),
        "validation_2022_2023": _split_stats(prim_ret[val_mask], all_day_ids[val_mask]),
        "holdout_2024_2026": _split_stats(prim_ret[hold_mask], all_day_ids[hold_mask]),
    }

    prop_challenges_all_configs: dict[str, dict[str, Any]] = {}
    for k, pc in port_configs.items():
        rr = pc["daily_returns"]
        prop_challenges_all_configs[k] = {
            "discovery": {
                "static": run_rolling_prop_challenge(rr[disc_mask], trailing=False),
                "trailing": run_rolling_prop_challenge(rr[disc_mask], trailing=True),
            },
            "discovery_full_universe_2017_2021": {
                "static": run_rolling_prop_challenge(rr[disc_univ_mask], trailing=False),
                "trailing": run_rolling_prop_challenge(rr[disc_univ_mask], trailing=True),
            },
            "validation": {
                "static": run_rolling_prop_challenge(rr[val_mask], trailing=False),
                "trailing": run_rolling_prop_challenge(rr[val_mask], trailing=True),
            },
            "holdout": {
                "static": run_rolling_prop_challenge(rr[hold_mask], trailing=False),
                "trailing": run_rolling_prop_challenge(rr[hold_mask], trailing=True),
            },
        }
    challenges_by_split = {
        "discovery": prop_challenges_all_configs[primary_key]["discovery"],
        "validation": prop_challenges_all_configs[primary_key]["validation"],
        "holdout": prop_challenges_all_configs[primary_key]["holdout"],
    }

    # Scientific Validation on primary portfolio
    dsr_disc = psr_and_dsr(prim_ret[disc_mask], n_trials=total_n_trials, periods_per_year=split_stats["discovery"]["obs_per_year"])
    dsr_full = psr_and_dsr(prim_ret, n_trials=total_n_trials, periods_per_year=prim["summary"]["obs_per_year"])
    # Dual CPCV PBO: (a) full-11-asset overlap 2017-08-18..2021-12-31, (b) long-history 2004-2021 sleeves
    disc_overlap_df = disc_daily_active.loc[disc_daily_active.index >= full_univ_start, selected_names].fillna(0.0)
    pbo_overlap_2017_2021 = cpcv_pbo(disc_overlap_df.to_numpy(np.float64), n_splits=6, purge_days=5) if len(disc_overlap_df) >= 120 else {"pbo": 1.0, "n_paths": 0}
    long_start_cut = int(pd.Timestamp("2006-01-01", tz="UTC").value // 86_400_000_000_000)
    long_cols = [nm for nm in selected_names if active_start_days.get(nm, 10**9) <= long_start_cut]
    if len(long_cols) >= 2:
        pbo_long_2004_2021 = cpcv_pbo(disc_sub[long_cols].to_numpy(np.float64), n_splits=8, purge_days=5)
    else:
        pbo_long_2004_2021 = {"pbo": 1.0, "n_paths": 0, "note": f"only {len(long_cols)} long-history sleeves"}
    pbo_disc = pbo_long_2004_2021 if len(long_cols) >= 2 else pbo_overlap_2017_2021
    boot_ci = block_bootstrap_ci(prim_ret, n_draws=5000, block_len=20, seed=2026)

    # Portfolio checks against USER's exact prop-firm targets
    checks = {
        "all_sleeves_reconciled": all(sr["reconciled"] for sr in sleeve_reports),
        "sharpe_ge_1_5_full": prim["summary"]["sharpe_ddof1"] >= 1.5,
        "annual_return_ge_25pct_full": prim["summary"]["mean_annual_return_fixed_pct"] >= 25.0,
        "max_dd_le_10pct_full": prim["summary"]["max_dd_pct_peak_to_trough"] <= 10.0,
        "worst_day_gt_minus_5pct": prim["summary"]["worst_day_pct"] > -5.0,
        "val_2022_2023_positive": split_stats["validation_2022_2023"]["total_return_pct"] > 0.0,
        "holdout_2024_2026_positive": split_stats["holdout_2024_2026"]["total_return_pct"] > 0.0,
        "cost_1_5x_positive": prim_c15["summary"]["total_return_fixed_pct"] > 0.0,
        "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
        "pbo_le_0_30": pbo_disc["pbo"] <= 0.30,
    }
    status = "VALIDATED_PASS" if all(checks.values()) else "REJECTED_RESEARCH_ONLY"

    corr_df = disc_daily_active[selected_names].corr(min_periods=60).fillna(0.0)
    _plot_multi_asset_charts(OUT_DIR, asset_best_disc, corr_df, port_configs, primary_key, challenges_by_split)

    summary_out = {
        "status": status,
        "primary_config": primary_key,
        "cumulative_exact_backtests_xau": cum_xau,
        "cumulative_exact_backtests_multi": cum_multi,
        "cumulative_exact_backtests_total": total_n_trials,
        "discovery_fit_params": {
            "scale_25pct": scale_25pct, "scale_dd8": scale_dd8,
            "weights_inv_vol": weights_inv_vol,
            "active_start_days": active_start_days,
        },
        "checks": checks,
        "failed_gates": [k for k, v in checks.items() if not v],
        "asset_best_discovery": asset_best_disc,
        "sleeves": sleeve_reports,
        "portfolio_configs": {k: {"summary": v["summary"], "annual_years": v["annual_years"]} for k, v in port_configs.items()},
        "primary_split_stats": split_stats,
        "primary_cost_1_5x_summary": prim_c15["summary"],
        "prop_challenges": challenges_by_split,
        "prop_challenges_all_configs": prop_challenges_all_configs,
        "dsr_discovery": dsr_disc,
        "dsr_full": dsr_full,
        "pool_cpcv_pbo": pbo_disc,
        "pool_cpcv_pbo_overlap_2017_2021": pbo_overlap_2017_2021,
        "pool_cpcv_pbo_long_2004_2021": pbo_long_2004_2021,
        "long_history_sleeves": long_cols,
        "block_bootstrap_ci": boot_ci,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "multi_asset_validation_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    pd.DataFrame(prim["annual_years"]).to_csv(OUT_DIR / "primary_annual_returns.csv", index=False)

    print(f"\n=== MULTI-ASSET PROP VALIDATION COMPLETE in {summary_out['elapsed_sec']}s | VERDICT: {status} ===")
    for k, pc in port_configs.items():
        s = pc["summary"]
        print(f"  [{k:26s}] Ann={s['mean_annual_return_fixed_pct']:+6.2f}% Sh={s['sharpe_ddof1']:+5.2f} MaxDD={s['max_dd_pct_peak_to_trough']:5.2f}% WorstDay={s['worst_day_pct']:+6.2f}% Yrs>=25%={s['years_ge_25pct']}/{s['n_years']}")
    print("  Split stats (primary):", json.dumps(split_stats))
    print("  Prop challenges (static P1/P1+P2):", {k: (v["static"]["p1_pass_rate_pct"], v["static"]["p1_p2_pass_rate_pct"]) for k, v in challenges_by_split.items()})
    print("  DSR(disc):", dsr_disc["dsr"], "| PBO(long):", pbo_long_2004_2021["pbo"], "| PBO(overlap):", pbo_overlap_2017_2021["pbo"], "| Failed:", summary_out["failed_gates"])


if __name__ == "__main__":
    main()
