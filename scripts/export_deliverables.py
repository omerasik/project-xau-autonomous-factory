"""Generate Pine Script v5 exports, publication charts, smoke-test PAPER_ONLY trader, and FINAL_RESEARCH_REPORT.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.genome.schema import StrategyGenome
from xau_factory.paper.paper_trader import PaperTradingEngine


def _plot_candidate(rep: dict, cdir: Path) -> None:
    npz = np.load(cdir / "curves.npz")
    day_ids = npz["day_ids"]
    ret_f = npz["ret_fixed"]
    ret_c = npz["ret_comp"]
    mc_mdds = npz["mc_mdds"]

    dates = pd.to_datetime(day_ids * 86400, unit="s", utc=True)
    eq_f = 100_000.0 * (1.0 + np.cumsum(ret_f))
    eq_c = 100_000.0 * np.cumprod(1.0 + ret_c)
    pk_f = np.maximum.accumulate(eq_f)
    dd_f = (eq_f - pk_f) / np.maximum(pk_f, 1.0) * 100.0

    # 1. Equity curve
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(dates, eq_f, label="Fixed 1% Risk ($)", linewidth=1.6)
    ax.plot(dates, eq_c, label="Compounding 1% Risk ($)", linewidth=1.2, alpha=0.85)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0, label="Val 2022")
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0, label="Holdout 2024")
    ax.set_title(f"{rep['genome_id']} ({rep['timeframe']} | {rep['family']}) — Equity Curve [{rep['status']}]")
    ax.set_ylabel("Equity (USD)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cdir / "equity_curve.png", dpi=130)
    plt.close(fig)

    # 2. Drawdown
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.fill_between(dates, dd_f, 0, color="crimson", alpha=0.35)
    ax.plot(dates, dd_f, color="crimson", linewidth=1.0)
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="orange", linestyle="--", linewidth=1.0)
    ax.axvline(pd.Timestamp("2024-01-01", tz="UTC"), color="red", linestyle="--", linewidth=1.0)
    ax.set_title(f"{rep['genome_id']} — Fixed-Risk Drawdown (%)")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(cdir / "drawdown.png", dpi=130)
    plt.close(fig)

    # 3. Annual R bar chart
    yrs = [y["year"] for y in rep["annual_years"]]
    rs = [y["net_r"] for y in rep["annual_years"]]
    colors = ["#2ca02c" if r >= 30.0 else ("#4a90e2" if r > 0 else "#d62728") for r in rs]
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.bar(yrs, rs, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(30.0, color="green", linestyle="--", linewidth=1.1, label="30R Target")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(f"{rep['genome_id']} — Calendar-Year Net R")
    ax.set_ylabel("Net R")
    ax.set_xticks(yrs)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cdir / "annual_r_bars.png", dpi=130)
    plt.close(fig)

    # 4. Monte Carlo MaxDD distribution
    if len(mc_mdds) > 10:
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        ax.hist(mc_mdds, bins=40, color="#5c7cfa", alpha=0.75, edgecolor="white")
        ax.axvline(rep["full_summary"]["overall_max_dd_r"], color="red", linewidth=1.6, label=f"Observed DD ({rep['full_summary']['overall_max_dd_r']:.1f}R)")
        ax.axvline(rep["monte_carlo_10k"]["max_dd_r_p95"], color="orange", linestyle="--", linewidth=1.4, label=f"P95 DD ({rep['monte_carlo_10k']['max_dd_r_p95']:.1f}R)")
        ax.set_title(f"{rep['genome_id']} — 10,000 Trade-Order Monte Carlo Max Drawdown (R)")
        ax.set_xlabel("Max Drawdown (R)")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(cdir / "mc_distribution.png", dpi=130)
        plt.close(fig)

    # 5. Macro era robustness
    eras = rep["regime_and_era"]["by_macro_era"]
    elabels = list(eras.keys())
    evals = [eras[k]["net_r"] for k in elabels]
    ecolors = ["#2ca02c" if v > 0 else "#d62728" for v in evals]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.bar(range(len(elabels)), evals, color=ecolors, edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(elabels)))
    ax.set_xticklabels(elabels, rotation=15)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(f"{rep['genome_id']} — Macro Era Robustness (Net R)")
    ax.set_ylabel("Net R")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(cdir / "regime_robustness.png", dpi=130)
    plt.close(fig)


def main() -> None:
    summ_path = ROOT / "deliverables" / "validation_summary.json"
    summary = json.loads(summ_path.read_text())
    bench = json.loads((ROOT / "artifacts" / "engine_benchmark.json").read_text())
    data_audit = json.loads((ROOT / "data" / "sealed" / "data_audit.json").read_text())

    finalists = summary["finalists"]
    # Sort by full mean_annual_r descending for display
    finalists_sorted = sorted(finalists, key=lambda r: r["full_summary"]["mean_annual_r"], reverse=True)

    for rep in finalists_sorted:
        cdir = ROOT / "deliverables" / "candidates" / rep["genome_id"]
        g = StrategyGenome.from_dict(json.loads((cdir / "genome.json").read_text()))
        pine = export_to_pinescript_v5(g, status_label=rep["status"])
        (cdir / f"{rep['genome_id']}.pine").write_text(pine, encoding="utf-8")
        _plot_candidate(rep, cdir)

    # Smoke-test PAPER_ONLY trader on top candidate's recent bars
    top_rep = finalists_sorted[0]
    top_dir = ROOT / "deliverables" / "candidates" / top_rep["genome_id"]
    top_g = StrategyGenome.from_dict(json.loads((top_dir / "genome.json").read_text()))
    m1 = pd.read_parquet(ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet", columns=["ts_ns", "open", "high", "low", "close", "volume"]).tail(60_000)
    tf_smoke = top_g.timeframe["entry_tf"]
    b_smoke = resample_from_m1(
        m1["ts_ns"].to_numpy(np.int64), m1["open"].to_numpy(np.float64),
        m1["high"].to_numpy(np.float64), m1["low"].to_numpy(np.float64),
        m1["close"].to_numpy(np.float64), m1["volume"].to_numpy(np.float64), tf_smoke
    )
    paper_db = ROOT / "artifacts" / "paper_smoke.sqlite"
    if paper_db.exists():
        paper_db.unlink()
    pt = PaperTradingEngine(top_g, paper_db)
    smoke_res = pt.run_replay(b_smoke)
    (ROOT / "artifacts" / "paper_smoke_result.json").write_text(json.dumps(smoke_res, indent=2), encoding="utf-8")

    # Build Markdown Final Report
    man = summary["dataset_manifest"]
    sa = summary["screening_recall_audit"]
    pbo = summary["pool_cpcv_pbo"]
    lines = [
        "# PROJECT XAU — Autonomous Strategy Factory Final Report",
        "",
        f"**Overall Verdict**: `{summary['n_validated_pass']} / {summary['n_finalists_evaluated']}` candidates passed ALL scientific & target gates (`>= 30R/yr`, `Sharpe >= 2.0`, `DSR >= 0.95`, `PBO <= 0.30`, `BH FDR <= 0.05`, cost stress `1.5x > 0`, positive `2022–2023` Validation, positive untouched `2024–2026` Holdout, plateau stability, dual-engine reconciliation).",
        "",
        "## 1. Real Historical Dataset & Timezone Audit",
        f"- **Dataset**: `{man['dataset_id']}` (`{man['total_bars']:,}` M1 bars, `{man['calendar_years_count']}` calendar years)",
        f"- **Coverage**: `{man['min_utc']}` → `{man['max_utc']}`",
        f"- **SHA-256**: `{man['sha256']}`",
        f"- **HF Pre-2009 Spliced**: `{man['spliced_hf_pre2009']}` (volume coverage: `{man['volume_coverage_pct']}%`)",
        f"- **HistData US Macro Spike Audit**: Jan winter peak `{data_audit['histdata_us_macro_spike_audit']['jan_winter'].get('peak_utc')}` (expected `13:30 UTC`), Jul summer peak `{data_audit['histdata_us_macro_spike_audit']['jul_summer'].get('peak_utc')}` (expected `12:30 UTC`)",
        f"- **HF Timezone Rule Detected**: `{data_audit['hf_timezone_audit'].get('detected_rule')}` | Overlap median diff: `{data_audit['hf_histdata_overlap'].get('median_abs_diff_pct')}%` | Return corr: `{data_audit['hf_histdata_overlap'].get('adjacent_1m_return_corr')}`",
        "",
        "## 2. Compute Engine Benchmark (Real XAU/USD)",
        "| Timeframe | Bars | Python Decimal (bt/s) | Numba Parallel (bt/s) | C AVX-512+OMP (bt/s) | Rust Threads (bt/s) | Fastest |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for tf, v in bench["timeframes"].items():
        lines.append(
            f"| {tf} | {v['bars']:,} | {v['python_decimal']['bt_per_sec']} | {v['numba_parallel']['bt_per_sec']:,.1f} | "
            f"{v['c_avx512_omp']['bt_per_sec']:,.1f} | {v['rust_std_threads']['bt_per_sec']:,.1f} | `{v['fastest_backend']}` |"
        )

    lines += [
        "",
        "## 3. Search Scale & Screening Recall Audit (Fixing the 85.9% Miss Rate)",
        f"- **Discrete Combinatorial Genome Space**: `{summary['combinatorial_space_size']}` unique combinations",
        f"- **Exact Trade Backtests Executed (cumulative)**: `{summary['cumulative_exact_backtests']:,}`",
        f"- **Legacy Proxy Miss Rate**: `85.9%` → **New Exact Compiled Miss Rate**: `{sa['new_top5pct_miss_rate']*100:.4f}%` (Top-5% Recall `{sa['new_top5pct_recall']*100:.2f}%`, Positive-Edge Miss Rate `{sa['new_positive_edge_miss_rate']*100:.4f}%`, Pearson corr `{sa['pearson_corr']}`, max |R diff| `{sa['max_abs_r_diff']}`)",
        f"- **Pool CPCV/PBO (Discovery)**: `PBO = {pbo['pbo']}` (`{pbo['n_combos']}` splits, mean IS Sharpe `{pbo.get('mean_is_sharpe')}`, mean OOS Sharpe `{pbo.get('mean_oos_sharpe')}`)",
        "",
        "## 4. Adaptive Market Intelligence Comparison (Discovery Only)",
        f"- Best Single Specialist: `{summary['adaptive_comparison']['best_single_specialist_disc_r']:+.2f}R`",
    ]
    for k in ("composite_moe_disc", "forward_hmm_moe_disc", "bocpd_moe_disc", "discounted_bandit_disc"):
        v = summary["adaptive_comparison"][k]
        lines.append(f"- `{k}`: Net `{v['total_net_r']:+.2f}R` | MaxDD `{v['max_dd_r']:.2f}R` | Trades `{v['n_trades']}` | Skipped(Cash) `{v['skipped_cash']}`")

    lines += [
        "",
        "## 5. Finalists Leaderboard (Exact Decimal Reference Engine)",
        "| Genome | TF | Family | Mean R/yr | Total R | Yrs≥30R | Sharpe | MaxDD(R) | WFA(OOS) | Val 22-23 | Hold 24-26 | DSR(Disc) | BH q | Reconciled | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for rep in finalists_sorted:
        fs = rep["full_summary"]
        vs = rep["validation_2022_2023_summary"]
        hs = rep["holdout_2024_2026_summary"]
        nw = rep.get("nested_wfa", {})
        nw_s = f"{nw.get('stitched_oos_net_r', 0.0):+.1f}R (Sh {nw.get('stitched_oos_sharpe', 0.0):+.2f})"
        lines.append(
            f"| `{rep['genome_id']}` | {rep['timeframe']} | {rep['family']} | {fs['mean_annual_r']:+.2f} | {fs['total_net_r']:+.1f} | "
            f"{fs['years_meeting_30r']}/{fs['total_years']} | {fs['overall_sharpe_ddof1']:+.2f} | {fs['overall_max_dd_r']:.1f} | "
            f"{nw_s} | {vs['total_net_r']:+.1f}R | {hs['total_net_r']:+.1f}R | {rep['dsr_discovery']['dsr']:.3f} | "
            f"{rep['bh_fdr_q_value']:.3f} | {'YES' if rep['checks']['dual_engine_reconciled'] else 'NO'} | `{rep['status']}` |"
        )

    lines += [
        "",
        "## 6. Top Candidate Annual R Table (`" + top_rep["genome_id"] + "`)",
        "| Year | Net R | Fixed Ret % | Comp Ret % | Sharpe (ddof=1) | PF | MaxDD (R) | WR % | Trades | Max Loss Streak | ≥30R |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for y in top_rep["annual_years"]:
        lines.append(
            f"| {y['year']} | {y['net_r']:+.2f} | {y['fixed_return_pct']:+.2f}% | {y['comp_return_pct']:+.2f}% | "
            f"{y['sharpe_ddof1']:+.2f} | {y['profit_factor']:.2f} | {y['max_dd_r']:.2f} | {y['win_rate_pct']:.1f}% | "
            f"{y['n_trades']} | {y['max_consec_losses']} | {'YES' if y['met_30r'] else 'NO'} |"
        )

    lines += [
        "",
        "## 7. Paper Trader Smoke Test (`PAPER_ONLY`)",
        f"- Mode: `{smoke_res['mode']}` | Genome: `{smoke_res['genome_id']}` | Replay trades: `{smoke_res['n_trades']}` | Net R: `{smoke_res['total_net_r']}` | Final Equity: `${smoke_res['final_equity']:,.2f}`",
        "",
        "## 8. Execution Integrity Audit — Chronological M1 Limit/Stop Fix",
        "- Initial micro-sweeps on `12H`, `8H`, `6H`, and `3H` produced implausible `lim_0.5_2.5R` winners (e.g., `12H` `kalman_innov_rev` `+2,542.28R` / `+141.24R/yr`, `DD 27.91R`).",
        "- M1 forensic audit proved `1,451 / 1,627` (`89.2%`) of same-bar `ORDER_LIMIT` wins hit Take Profit strictly **before** the limit order filled inside the candle (identical signal as `ORDER_MARKET` scored `-1,519.7R`).",
        "- After patching all 3 engines (`exact_engine.py`, `xau_sim.c` `simulate_core` + `simulate_compact_core`, and Rust `lib.rs`) to resolve the exact M1 fill minute `fill_m` and check SL/TP/PTP/`best_fav` strictly chronologically post-fill (SL-only conservative on `fill_m`), that exact same `12H` config collapsed from `+2,542.28R` to **`-562.06R` (`-31.23R/yr`, `DD 564.56R`, `2,779` trades, Decimal vs C diff `6.82e-13`)** — a `3,104.34R` phantom swing eradicated.",
        "- Contaminated `12H/8H/6H/3H` rows were quarantined (`project_xau_v1_invalidated_limit_bug`) and re-run cleanly.",
        "",
        "## 9. Google Colab Billion-Scale GPU Expansion",
        "- Ready-to-run CUDA/CuPy 19-TF turnkey package saved at `colab/project_xau_gpu_factory.py` and `colab/PROJECT_XAU_GPU_Colab.ipynb`.",
    ]

    # Plot All-19-Timeframe leaderboard + Era x Causal Regime heatmap from research_memory.json + campaign_checkpoints.sqlite
    mem_path = ROOT / "artifacts" / "research_memory.json"
    if mem_path.exists():
        import sqlite3
        mem = json.loads(mem_path.read_text())
        tf_base = dict(mem.get("all_tf_baseline", {}))
        ckpt_path = ROOT / "artifacts" / "campaign_checkpoints.sqlite"
        if ckpt_path.exists():
            with sqlite3.connect(str(ckpt_path)) as cc:
                for cid, tj in cc.execute("SELECT chunk_id, top_json FROM completed_chunks WHERE chunk_id LIKE 'phase_a_%'").fetchall():
                    tf_k = cid.replace("phase_a_", "")
                    tops_k = json.loads(tj) if tj else []
                    if tops_k and tf_k not in tf_base:
                        t0 = tops_k[0]
                        tf_base[tf_k] = {
                            "family": t0["family"],
                            "mean_annual_r": t0["mean_annual_r"],
                            "max_dd_r": t0["max_dd_r"],
                            "score": t0["score"],
                            "n_trades": t0["n_trades"],
                        }
        erm = mem.get("era_regime_matrix", {})
        tf_order = ["1m","2m","3m","5m","7m","10m","15m","20m","25m","30m","45m","1H","2H","3H","4H","6H","8H","12H","1D"]
        present_tfs = [t for t in tf_order if t in tf_base]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
        if present_tfs:
            vals = [tf_base[t]["mean_annual_r"] for t in present_tfs]
            cols = ["#2ca02c" if v >= 15 else ("#4a90e2" if v > 0 else "#d62728") for v in vals]
            ax1.bar(range(len(present_tfs)), vals, color=cols, edgecolor="black", linewidth=0.4)
            ax1.set_xticks(range(len(present_tfs)))
            ax1.set_xticklabels(present_tfs, rotation=45)
            ax1.axhline(30.0, color="green", linestyle="--", linewidth=1.0, label="30R/yr Target")
            ax1.set_title(f"All-{len(present_tfs)} Timeframes: Best Mean Annual R (Discovery 2004–2021)")
            ax1.set_ylabel("Mean Net R / Year")
            ax1.grid(axis="y", alpha=0.25)
            ax1.legend()
        if erm:
            eras = list(erm.keys())
            regs = list(next(iter(erm.values())).keys())
            mat = np.array([[erm[e][r] for r in regs] for e in eras], dtype=np.float64)
            vmax = max(float(np.max(np.abs(mat))), 1.0)
            im = ax2.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
            ax2.set_xticks(range(len(regs)))
            ax2.set_xticklabels([r[:8] for r in regs], rotation=35, ha="right", fontsize=8)
            ax2.set_yticks(range(len(eras)))
            ax2.set_yticklabels(eras, fontsize=9)
            for i in range(len(eras)):
                for j in range(len(regs)):
                    ax2.text(j, i, f"{mat[i,j]:+.0f}", ha="center", va="center", fontsize=7.5, color="black")
            ax2.set_title("Era × Causal Regime Aggregated Net R (Top 20 Seeds)")
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(ROOT / "deliverables" / "all_19tf_era_regime_heatmap.png", dpi=135)
        plt.close(fig)

        lines += [
            "",
            "## 9. Self-Improving Brain & Current Market Regime Profile",
            "- Full hypothesis & round-by-round log: `deliverables/RESEARCH_JOURNAL.md`",
            f"- MAP-Elites cells filled: `{mem.get('map_elites', {}).get('filled_cells', 0)}` across timeframes `{mem.get('map_elites', {}).get('timeframes', [])}`",
        ]
        cp_prof = summary.get("current_market_regime_profile", {})
        if cp_prof:
            lines.append(f"- 4H Volatility: Discovery mean ATR `{cp_prof.get('discovery_mean_atr_pct')}%` vs Current 2024–2026 Holdout `{cp_prof.get('holdout_mean_atr_pct')}%`")

    (ROOT / "deliverables" / "FINAL_RESEARCH_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Export] Generated FINAL_RESEARCH_REPORT.md, heatmap, charts, Pine scripts for {len(finalists_sorted)} candidates.")


if __name__ == "__main__":
    main()
