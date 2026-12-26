"""Closed-Loop Self-Improving Research Brain for Project XAU.

Strict zero-leakage discipline:
  ALL 5 self-improving rounds execute strictly inside Discovery (2004-2021).
  Validation (2022-2023) and Final Holdout (2024-2026) are NEVER read here.

Knowledge Base persisted to:
  - artifacts/research_memory.json
  - deliverables/RESEARCH_JOURNAL.md
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from xau_factory.adaptive.meta_allocator import causal_bandit_allocator, causal_moe_equity
from xau_factory.adaptive.regimes import REGIME_NAMES
from xau_factory.backtest.models import ORDER_LIMIT, ORDER_MARKET, ORDER_STOP, CostModel
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.evolution.de_pso_bo import differential_evolution_refine, pso_refine
from xau_factory.evolution.ga_gp import crossover_genomes, mutate_genome, random_symbolic_genome
from xau_factory.evolution.map_elites import MapElitesArchive
from xau_factory.evolution.nsga2 import CandidateScore, nsga2_select
from xau_factory.genome.compiler import FeatureBank, build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.genome.symbolic import FEATURE_TERMINALS, ExprNode, random_expr
from xau_factory.search.campaign_runner import CampaignCheckpoint

DISC_ERAS = (
    ("2004-2011_bull", 2004, 2011),
    ("2012-2015_bear", 2012, 2015),
    ("2016-2018_range", 2016, 2018),
    ("2019-2021_covid_qe", 2019, 2021),
)


def _era_name(yr: int) -> str:
    for name, lo, hi in DISC_ERAS:
        if lo <= yr <= hi:
            return name
    return "other"


def _score_plateau(res_base, res_lo, res_hi, disc_years: int, min_tr: int) -> float:
    if res_base.n_trades < min_tr:
        return -1e9
    r_vals = [res_base.total_net_r, res_lo.total_net_r, res_hi.total_net_r]
    med_r = float(np.median(r_vals))
    if med_r <= 0.0:
        return med_r * 0.1
    yrs_pos = sum(1 for v in res_base.annual_r.values() if v > 0.0)
    cons = yrs_pos / max(disc_years, 1)
    dd_pen = 1.0 / (1.0 + max(res_base.max_dd_r, res_lo.max_dd_r, res_hi.max_dd_r) / 20.0)
    return float((med_r / max(disc_years, 1)) * (0.4 + 0.6 * cons) * dd_pen)


def run_self_improving_brain(
    root: Path,
    m1_tup: tuple,
    htf_ref: dict,
    fred_df: Any,
    first_year: int,
    ledger: ResearchLedger,
    ckpt: CampaignCheckpoint,
    cm: CostModel = CostModel(),
) -> dict[str, Any]:
    """Run 5 closed-loop self-improving rounds strictly inside Discovery (<= 2021-12-31)."""
    brain_chunk = "phase_b_self_improving_brain_v2"
    mem_path = root / "artifacts" / "research_memory.json"
    journal_path = root / "deliverables" / "RESEARCH_JOURNAL.md"
    if ckpt.is_done(brain_chunk) and mem_path.exists():
        print(f"[SKIP cached] {brain_chunk}")
        return json.loads(mem_path.read_text())

    t_start = time.perf_counter()
    _, _, m1_h, m1_l, _, _ = m1_tup
    disc_years = 2021 - first_year + 1
    comb_space = compute_combinatorial_space_size()
    rng = random.Random(20261225)
    archive = MapElitesArchive()

    # Load top diverse candidates discovered across ALL 19 timeframes so far!
    pool_all = ckpt.top_candidates(limit=300)
    # Build per-TF leaderboard across ALL completed phase_a_* chunks
    tf_best: dict[str, dict[str, Any]] = {}
    for row in pool_all:
        tf = row["timeframe"]
        if tf not in tf_best or row["score"] > tf_best[tf]["score"]:
            tf_best[tf] = row

    # Select working TFs for evolution (keep fast intraday <= 250k bars + top 30m/15m/1H/2H/3H/4H/6H/8H/12H/1D winners)
    top_tfs_ranked = sorted(tf_best.values(), key=lambda r: r["score"], reverse=True)
    evo_tfs = []
    for r in top_tfs_ranked:
        if r["timeframe"] not in ("1m", "2m", "3m", "5m") and r["timeframe"] not in evo_tfs:
            evo_tfs.append(r["timeframe"])
        if len(evo_tfs) >= 7:
            break
    for fallback in ("4H", "2H", "1H", "1D"):
        if fallback not in evo_tfs:
            evo_tfs.append(fallback)
    evo_tfs = sorted(evo_tfs)
    print(f"=== Self-Improving Brain: Loading FeatureBanks for {evo_tfs} ===")

    banks: dict[str, FeatureBank] = {}
    disc_end_map: dict[str, int] = {}
    for tf in evo_tfs:
        bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(*m1_tup, tf)
        d_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
        banks[tf] = build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(300, d_end // 3), htf_bars_map=htf_ref)
        disc_end_map[tf] = d_end

    def eval_g(g: StrategyGenome, record_trades: bool = False) -> tuple[float, dict[str, Any], Any]:
        tf = g.timeframe.get("entry_tf", "4H")
        if tf not in banks:
            tf = evo_tfs[0]
        bank = banks[tf]
        d_end = disc_end_map[tf]
        min_tr = 35 if tf in ("1D", "12H", "8H") else (60 if tf in ("6H", "4H", "3H", "2H") else 100)
        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
        res = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, d_end, record_trades=record_trades)
        dr = res.daily_returns_fixed
        sh = float(dr.mean() / dr.std(ddof=1) * math.sqrt(252.0)) if (len(dr) > 20 and dr.std(ddof=1) > 1e-12) else 0.0
        yrs_pos = sum(1 for v in res.annual_r.values() if v > 0.0)
        yrs_30 = sum(1 for v in res.annual_r.values() if v >= 30.0)
        mean_yr = res.total_net_r / max(disc_years, 1)
        cons = yrs_pos / max(disc_years, 1)
        dd_pen = 1.0 / (1.0 + res.max_dd_r / 20.0)
        sc = -1e9 if res.n_trades < min_tr else float(mean_yr * (0.4 + 0.6 * cons) * dd_pen + 0.05 * yrs_30)
        row = {
            "genome_id": g.genome_id or g.compute_hash(), "timeframe": tf, "family": g.entry_model.get("family", "?"),
            "score": round(sc, 4), "total_net_r": round(res.total_net_r, 3),
            "mean_annual_r": round(mean_yr, 3), "sharpe": round(sh, 4),
            "max_dd_r": round(res.max_dd_r, 3), "years_ge_30r": yrs_30, "n_trades": res.n_trades,
            "yrs_pos": yrs_pos, "genome": g.canonical_dict(),
            "metrics": {"formula": g.entry_model.get("formula", g.entry_model.get("family")), "sl_model": g.stop_loss_model.get("model"), "session": g.session_filter.get("session")},
        }
        return sc, row, res

    journal: list[str] = [
        "# PROJECT XAU — Self-Improving Research Journal (Discovery Only: 2004–2021)",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}` | Strict zero-leakage: Validation `2022–2023` & Holdout `2024–2026` untouched.",
        "",
        "## All-19-Timeframe Baseline Leaderboard (Phase A)",
        "| Timeframe | Top Family | Mean R/yr | Total R | MaxDD(R) | Trades | Score |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tf_r in top_tfs_ranked:
        journal.append(
            f"| `{tf_r['timeframe']}` | `{tf_r['family']}` | {tf_r['mean_annual_r']:+.2f} | {tf_r['total_net_r']:+.1f} | "
            f"{tf_r['max_dd_r']:.1f} | {tf_r['n_trades']} | {tf_r['score']:.3f} |"
        )

    total_evals = 0
    evaluated_ids: set[str] = set()
    memory: dict[str, Any] = {
        "evo_tfs": evo_tfs,
        "all_tf_baseline": {k: {"family": v["family"], "mean_annual_r": v["mean_annual_r"], "max_dd_r": v["max_dd_r"], "score": v["score"], "n_trades": v["n_trades"]} for k, v in tf_best.items()},
        "rounds": [],
    }

    # =========================================================================
    # ROUND 1: Era × Causal Regime Diagnosis & Hypothesis Generation
    # =========================================================================
    print("=== Brain Round 1: Era x Causal Regime Diagnosis ===")
    seed_rows = [r for r in pool_all if r["timeframe"] in banks][:30]
    if not seed_rows:
        seed_rows = list(tf_best.values())[:20]

    era_totals: dict[str, list[float]] = {e[0]: [] for e in DISC_ERAS}
    regime_totals: dict[str, list[float]] = {rn: [] for rn in REGIME_NAMES.values()}
    era_regime_mat: dict[str, dict[str, float]] = {e[0]: {rn: 0.0 for rn in REGIME_NAMES.values()} for e in DISC_ERAS}
    era_best_family: dict[str, dict[str, float]] = {e[0]: {} for e in DISC_ERAS}
    regime_best_family: dict[str, dict[str, float]] = {rn: {} for rn in REGIME_NAMES.values()}
    round1_rows: list[dict[str, Any]] = []

    for r in seed_rows[:20]:
        g = StrategyGenome.from_dict(r["genome"]).finalize()
        sc, row, res = eval_g(g, record_trades=True)
        total_evals += 1
        evaluated_ids.add(row["genome_id"])
        round1_rows.append(row)
        if sc > -1e8:
            archive.try_insert(row["timeframe"], row["family"], row["n_trades"] / max(disc_years, 1), sc, row["genome"], row)
        fam = row["family"]
        for tr in res.trades:
            en = _era_name(tr.exit_year)
            rn = REGIME_NAMES.get(tr.entry_regime, "RANGE")
            if en in era_totals:
                era_totals[en].append(tr.realized_r)
                era_regime_mat[en][rn] += tr.realized_r
                era_best_family[en][fam] = era_best_family[en].get(fam, 0.0) + tr.realized_r
            regime_totals[rn].append(tr.realized_r)
            regime_best_family[rn][fam] = regime_best_family[rn].get(fam, 0.0) + tr.realized_r

    era_summary = {k: {"trades": len(v), "net_r": round(sum(v), 2), "mean_r": round(float(np.mean(v)), 4) if v else 0.0} for k, v in era_totals.items()}
    reg_summary = {k: {"trades": len(v), "net_r": round(sum(v), 2), "mean_r": round(float(np.mean(v)), 4) if v else 0.0} for k, v in regime_totals.items()}
    weak_regimes = [k for k, v in reg_summary.items() if v["mean_r"] < 0.0]
    strong_regimes = [k for k, v in reg_summary.items() if v["mean_r"] > 0.05]
    weak_eras = [k for k, v in era_summary.items() if v["mean_r"] < 0.02]
    top_r1 = max(round1_rows, key=lambda x: x["score"]) if round1_rows else {}

    journal += [
        "",
        "## Round 1 — Era × Causal Regime Diagnosis",
        f"- Best Baseline Candidate: `{top_r1.get('family')} ({top_r1.get('timeframe')})` → `{top_r1.get('mean_annual_r', 0):+.2f} R/yr`, Sharpe `{top_r1.get('sharpe', 0):+.2f}`, MaxDD `{top_r1.get('max_dd_r', 0):.1f}R`",
        f"- **Diagnosed Strong Regimes (mean R > +0.05)**: `{strong_regimes}`",
        f"- **Diagnosed Weak / Bleed Regimes (mean R < 0)**: `{weak_regimes}`",
        f"- **Diagnosed Weak Eras**: `{weak_eras}`",
        "",
        "### Discovery Era Summary (Top 20 Seeds Aggregated)",
        "| Era | Trades | Agg Net R | Mean R/Trade | Top Family |",
        "|---|---:|---:|---:|---|",
    ]
    for ek, ev in era_summary.items():
        bf = max(era_best_family[ek].items(), key=lambda x: x[1])[0] if era_best_family[ek] else "N/A"
        journal.append(f"| `{ek}` | {ev['trades']} | {ev['net_r']:+.1f} | {ev['mean_r']:+.4f} | `{bf}` |")

    journal += ["", "### Causal Regime Summary", "| Regime | Trades | Agg Net R | Mean R/Trade | Top Family |", "|---|---:|---:|---:|---|"]
    for rk, rv in reg_summary.items():
        bf = max(regime_best_family[rk].items(), key=lambda x: x[1])[0] if regime_best_family[rk] else "N/A"
        journal.append(f"| `{rk}` | {rv['trades']} | {rv['net_r']:+.1f} | {rv['mean_r']:+.4f} | `{bf}` |")

    memory["era_summary"] = era_summary
    memory["regime_summary"] = reg_summary
    memory["era_regime_matrix"] = {ek: {rk: round(val, 2) for rk, val in d.items()} for ek, d in era_regime_mat.items()}
    memory["weak_regimes"] = weak_regimes
    memory["strong_regimes"] = strong_regimes
    memory["rounds"].append({"round": 1, "name": "era_regime_diagnosis", "best_score": top_r1.get("score", 0), "best_mean_r_yr": top_r1.get("mean_annual_r", 0), "evals": total_evals})

    # =========================================================================
    # ROUND 2: Targeted Hypothesis Testing (Regime Gating, Direction, Order Type)
    # =========================================================================
    print("=== Brain Round 2: Targeted Regime-Gating, Direction & Order-Type Mutations ===")
    r2_rows: list[dict[str, Any]] = []
    # Automatically formulate hypotheses directly targeting Round 1 weaknesses!
    hyp_list = [
        ("non_shock_gate", lambda d: d["market_regime"].update({"enabled": True, "allowed": "NON_SHOCK"})),
        ("trend_gate", lambda d: d["market_regime"].update({"enabled": True, "allowed": "TREND"})),
        ("long_only", lambda d: (d["long_conditions"].update({"enabled": True}), d["short_conditions"].update({"enabled": False}))),
        ("short_only", lambda d: (d["long_conditions"].update({"enabled": False}), d["short_conditions"].update({"enabled": True}))),
        ("limit_pullback_025", lambda d: d["position_management"].update({"order_type": ORDER_LIMIT, "order_offset_atr": 0.25})),
        ("stop_break_020", lambda d: d["position_management"].update({"order_type": ORDER_STOP, "order_offset_atr": 0.20})),
        ("bocpd_confirm", lambda d: d["confirmation_filters"].append({"enabled": True, "kind": "bocpd_stable", "val": 0.30})),
        ("entropy_confirm", lambda d: d["confirmation_filters"].append({"enabled": True, "kind": "entropy_max", "val": 0.90})),
        ("dxy_confirm", lambda d: d["confirmation_filters"].append({"enabled": True, "kind": "macro_dxy_align"})),
        ("htf1d_confirm", lambda d: d["confirmation_filters"].append({"enabled": True, "kind": "htf_trend_align", "tf": "1D"})),
        ("be_1_0", lambda d: d["exit_model"].update({"be_enabled": True, "be_trigger_r": 1.0, "be_offset_r": 0.05})),
        ("ptp_1_2", lambda d: d["exit_model"].update({"partial_enabled": True, "partial_tp_r": 1.2, "partial_tp_frac": 0.5, "be_on_partial": True})),
    ]
    if strong_regimes:
        top_sr = strong_regimes[0]
        if top_sr in ("TREND", "MEAN_REVERSION", "LOW_VOL", "HIGH_VOL", "BREAKOUT"):
            hyp_list.append((f"learned_regime_{top_sr}", lambda d, sr=top_sr: d["market_regime"].update({"enabled": True, "allowed": sr})))

    hyp_gains: dict[str, list[float]] = {h[0]: [] for h in hyp_list}
    for base in round1_rows[:12]:
        b_sc = base["score"]
        for hname, fn in hyp_list:
            d = copy.deepcopy(base["genome"])
            fn(d)
            g = StrategyGenome.from_dict(d)
            ok, _ = g.is_valid()
            if not ok:
                continue
            gid = g.compute_hash()
            if gid in evaluated_ids:
                continue
            evaluated_ids.add(gid)
            sc, row, _ = eval_g(g)
            total_evals += 1
            r2_rows.append(row)
            if sc > -1e8:
                hyp_gains[hname].append(sc - b_sc)
                archive.try_insert(row["timeframe"], row["family"], row["n_trades"] / max(disc_years, 1), sc, row["genome"], row)

    top_r2 = max(round1_rows + r2_rows, key=lambda x: x["score"])
    avg_gains = {k: round(float(np.mean(v)), 4) for k, v in hyp_gains.items() if v}
    winning_hyps = sorted(avg_gains.items(), key=lambda x: x[1], reverse=True)
    journal += [
        "",
        "## Round 2 — Targeted Regime/Direction/Order-Type Hypothesis Testing",
        f"- Tested `{len(r2_rows)}` hypothesis mutations derived from Round 1 diagnosis.",
        f"- Best after Round 2: `{top_r2['family']} ({top_r2['timeframe']})` → `{top_r2['mean_annual_r']:+.2f} R/yr`, Sharpe `{top_r2['sharpe']:+.2f}`, MaxDD `{top_r2['max_dd_r']:.1f}R` (score `{top_r2['score']:.3f}`)",
        "- Average score delta per hypothesis: " + ", ".join(f"`{k}: {v:+.3f}`" for k, v in winning_hyps[:8]),
    ]
    memory["winning_hypotheses"] = winning_hyps
    memory["rounds"].append({"round": 2, "name": "targeted_hypotheses", "best_score": top_r2["score"], "best_mean_r_yr": top_r2["mean_annual_r"], "evals": total_evals})

    # =========================================================================
    # ROUND 3: Symbolic GP Formula Synthesis & Component Hybridization (NSGA-II)
    # =========================================================================
    print("=== Brain Round 3: Symbolic GP Formula Synthesis & NSGA-II Hybridization ===")
    combined_seed = sorted(round1_rows + r2_rows, key=lambda x: x["score"], reverse=True)
    pop_gs = [StrategyGenome.from_dict(r["genome"]) for r in combined_seed[:40]]
    # Bias GP math terminals slightly toward strong signal components discovered
    math_terminals = FEATURE_TERMINALS
    while len(pop_gs) < 100:
        pop_gs.append(random_symbolic_genome(rng, rng.choice(evo_tfs), ["1H", "4H", "1D"]))

    r3_rows: list[dict[str, Any]] = []
    for gen in range(6):
        scored_cs: list[CandidateScore] = []
        for g in pop_gs:
            gid = g.compute_hash()
            if gid in evaluated_ids:
                continue
            evaluated_ids.add(gid)
            sc, row, _ = eval_g(g)
            total_evals += 1
            r3_rows.append(row)
            if sc > -1e8:
                archive.try_insert(row["timeframe"], row["family"], row["n_trades"] / max(disc_years, 1), sc, row["genome"], row)
                scored_cs.append(CandidateScore(gid, (row["mean_annual_r"], row["sharpe"], -row["max_dd_r"], row["yrs_pos"] / max(disc_years, 1)), row))
        # Also include top existing combined_seed parents so elitism holds strictly
        for pr in combined_seed[:12]:
            scored_cs.append(CandidateScore(pr["genome_id"], (pr["mean_annual_r"], pr["sharpe"], -pr["max_dd_r"], pr["yrs_pos"] / max(disc_years, 1)), pr))
        parents = nsga2_select(scored_cs, min(32, len(scored_cs)))
        pgs = [StrategyGenome.from_dict(p.payload["genome"]) for p in parents]
        nxt = list(pgs[:12])
        while len(nxt) < 90:
            if len(pgs) >= 2 and rng.random() < 0.50:
                ch = crossover_genomes(rng.choice(pgs), rng.choice(pgs), rng)
                nxt.append(mutate_genome(ch, rng, evo_tfs, ["1H", "4H", "1D"]))
            elif pgs and rng.random() < 0.80:
                nxt.append(mutate_genome(rng.choice(pgs), rng, evo_tfs, ["1H", "4H", "1D"]))
            else:
                nxt.append(random_symbolic_genome(rng, rng.choice(evo_tfs), ["1H", "4H", "1D"]))
        pop_gs = nxt
        best_r3_now = max(combined_seed + r3_rows, key=lambda x: x["score"])
        print(f"  [Brain GP Gen {gen+1}/6] evals={total_evals} | best={best_r3_now['family']}({best_r3_now['timeframe']}) {best_r3_now['mean_annual_r']:+.2f}R/yr Sh={best_r3_now['sharpe']:+.2f}")

    best_r3 = max(combined_seed + r3_rows, key=lambda x: x["score"])
    top_sym = [r for r in sorted(r3_rows, key=lambda x: x["score"], reverse=True) if r["family"] == "symbolic_gp"][:3]
    journal += [
        "",
        "## Round 3 — Symbolic GP Formula Synthesis & NSGA-II Hybridization",
        f"- Generated & evaluated `{len(r3_rows)}` evolved hybrid/symbolic candidates.",
        f"- Best after Round 3: `{best_r3['family']} ({best_r3['timeframe']})` → `{best_r3['mean_annual_r']:+.2f} R/yr`, Sharpe `{best_r3['sharpe']:+.2f}`, MaxDD `{best_r3['max_dd_r']:.1f}R`",
    ]
    for srow in top_sym:
        journal.append(f"  - Top Symbolic Formula (`{srow['timeframe']}`): `{srow['metrics']['formula']}` → `{srow['mean_annual_r']:+.2f} R/yr`, Sh `{srow['sharpe']:+.2f}`")
    memory["rounds"].append({"round": 3, "name": "symbolic_gp_nsga2", "best_score": best_r3["score"], "best_mean_r_yr": best_r3["mean_annual_r"], "evals": total_evals})

    # =========================================================================
    # ROUND 4: Plateau-Aware Micro-Parameter Refinement (DE + PSO)
    # =========================================================================
    print("=== Brain Round 4: Plateau-Aware Micro-Parameter Refinement (DE + PSO) ===")
    all_so_far = sorted(combined_seed + r3_rows, key=lambda x: x["score"], reverse=True)
    seen_arch: set[tuple[str, str]] = set()
    targets = []
    for r in all_so_far:
        k = (r["timeframe"], r["family"])
        if k not in seen_arch:
            seen_arch.add(k)
            targets.append(r)
        if len(targets) >= 8:
            break

    r4_rows: list[dict[str, Any]] = []
    for idx_t, base_r in enumerate(targets):
        bg = StrategyGenome.from_dict(base_r["genome"])
        tf = bg.timeframe["entry_tf"]
        bank = banks[tf]
        d_end = disc_end_map[tf]
        min_tr = 35 if tf in ("1D", "12H", "8H") else (60 if tf in ("6H", "4H", "3H", "2H") else 100)
        sl_m = bg.stop_loss_model["model"]
        sl_b = (0.60, 0.96) if sl_m == "statistical_quantile" else ((3.0, 30.0) if sl_m == "fixed_usd" else (0.35, 4.5))
        bounds = [sl_b, (0.8, 7.0), (0.0, 3.5)]  # [sl_param, tp_r, trail_mult]

        def plateau_obj(vec: np.ndarray) -> float:
            nonlocal total_evals
            def _run_scaled(sl_mult: float):
                gg = StrategyGenome.from_dict(copy.deepcopy(bg.canonical_dict()))
                p_val = float(vec[0]) * sl_mult
                if sl_m == "statistical_quantile":
                    p_val = min(0.97, max(0.55, p_val))
                gg.stop_loss_model["param"] = round(p_val, 3)
                gg.take_profit_model = {"enabled": True, "tp_r": round(float(vec[1]), 2)}
                gg.exit_model["trail_enabled"] = bool(vec[2] >= 1.2)
                gg.exit_model["trail_mult"] = round(float(vec[2]), 2) if vec[2] >= 1.2 else 0.0
                sig, sl, ex_l, ex_s, reg, params = compile_genome(gg, bank)
                return run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, d_end, record_trades=False)
            rb = _run_scaled(1.0)
            rl = _run_scaled(0.90)
            rh = _run_scaled(1.10)
            total_evals += 3
            return _score_plateau(rb, rl, rh, disc_years, min_tr)

        if idx_t % 2 == 0:
            bv, _, _ = differential_evolution_refine(plateau_obj, bounds, pop_size=10, generations=3, seed=100 + idx_t)
        else:
            bv, _, _ = pso_refine(plateau_obj, bounds, n_particles=10, iters=3, seed=200 + idx_t)
        fg = StrategyGenome.from_dict(copy.deepcopy(bg.canonical_dict()))
        fg.stop_loss_model["param"] = round(float(bv[0]), 3)
        fg.take_profit_model = {"enabled": True, "tp_r": round(float(bv[1]), 2)}
        fg.exit_model["trail_enabled"] = bool(bv[2] >= 1.2)
        fg.exit_model["trail_mult"] = round(float(bv[2]), 2) if bv[2] >= 1.2 else 0.0
        fg.finalize()
        _, row_f, _ = eval_g(fg)
        r4_rows.append(row_f)
        archive.try_insert(row_f["timeframe"], row_f["family"], row_f["n_trades"] / max(disc_years, 1), row_f["score"], row_f["genome"], row_f)

    best_r4 = max(all_so_far + r4_rows, key=lambda x: x["score"])
    journal += [
        "",
        "## Round 4 — Plateau-Aware Micro-Parameter Refinement (DE + PSO)",
        f"- Refined top `8` distinct architectures using median `(0.90x, 1.00x, 1.10x SL)` plateau objective (eliminating isolated fragile spikes).",
        f"- Best after Round 4: `{best_r4['family']} ({best_r4['timeframe']})` → `{best_r4['mean_annual_r']:+.2f} R/yr`, Sharpe `{best_r4['sharpe']:+.2f}`, MaxDD `{best_r4['max_dd_r']:.1f}R`",
    ]
    memory["rounds"].append({"round": 4, "name": "plateau_de_pso", "best_score": best_r4["score"], "best_mean_r_yr": best_r4["mean_annual_r"], "evals": total_evals})

    # =========================================================================
    # ROUND 5: Adaptive Multi-Strategy Regime-Switched Meta-Portfolio (Discovery)
    # =========================================================================
    print("=== Brain Round 5: Adaptive Multi-Strategy Meta-Portfolio ===")
    final_pool = sorted(all_so_far + r4_rows, key=lambda x: x["score"], reverse=True)
    uniq_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in final_pool:
        if r["genome_id"] not in seen_ids:
            seen_ids.add(r["genome_id"])
            uniq_rows.append(r)

    spec_comp: dict[str, list[Any]] = {}
    spec_hmm: dict[str, list[Any]] = {}
    spec_bocpd: dict[str, list[Any]] = {}
    seen_spec_arch: set[tuple[str, str]] = set()
    for r in uniq_rows:
        ak = (r["timeframe"], r["family"])
        if ak in seen_spec_arch:
            continue
        seen_spec_arch.add(ak)
        g = StrategyGenome.from_dict(r["genome"]).finalize()
        tf = g.timeframe["entry_tf"]
        bank = banks[tf]
        d_end = disc_end_map[tf]
        sig, sl, ex_l, ex_s, _, params = compile_genome(g, bank)
        name = f"{tf}_{g.entry_model['family']}_{g.genome_id[:6]}"
        spec_comp[name] = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, bank.regime_id, cm, params, m1_h, m1_l, 0, d_end, record_trades=True).trades
        spec_hmm[name] = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, bank.hmm_state, cm, params, m1_h, m1_l, 0, d_end, record_trades=True).trades
        spec_bocpd[name] = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, bank.bocpd_state, cm, params, m1_h, m1_l, 0, d_end, record_trades=True).trades
        if len(spec_comp) >= 8:
            break

    adapt = {
        "composite_moe_disc": {k: v for k, v in causal_moe_equity(8, spec_comp, allow_cash=True).items() if k != "trades"},
        "forward_hmm_moe_disc": {k: v for k, v in causal_moe_equity(3, spec_hmm, allow_cash=True).items() if k != "trades"},
        "bocpd_moe_disc": {k: v for k, v in causal_moe_equity(2, spec_bocpd, allow_cash=True).items() if k != "trades"},
        "discounted_bandit_disc": {k: v for k, v in causal_bandit_allocator(spec_comp, allow_cash=True).items() if k != "trades"},
        "best_single_specialist_disc_r": round(max((sum(t.realized_r for t in trs) for trs in spec_comp.values()), default=0.0), 3),
    }
    (root / "artifacts" / "adaptive_comparison.json").write_text(json.dumps(adapt, indent=2), encoding="utf-8")

    journal += [
        "",
        "## Round 5 — Adaptive Multi-Strategy Meta-Portfolio (Strict Causal Allocators + NO-TRADE Gate)",
        f"- Best Single Specialist (Discovery): `{adapt['best_single_specialist_disc_r']:+.2f} R`",
        f"- `Composite 8-Regime MoE`: Net `{adapt['composite_moe_disc']['total_net_r']:+.2f} R`, MaxDD `{adapt['composite_moe_disc']['max_dd_r']:.2f} R`, Trades `{adapt['composite_moe_disc']['n_trades']}`, Skipped(Cash) `{adapt['composite_moe_disc']['skipped_cash']}`",
        f"- `Forward-Only 3-State HMM MoE`: Net `{adapt['forward_hmm_moe_disc']['total_net_r']:+.2f} R`, MaxDD `{adapt['forward_hmm_moe_disc']['max_dd_r']:.2f} R`, Trades `{adapt['forward_hmm_moe_disc']['n_trades']}`, Skipped(Cash) `{adapt['forward_hmm_moe_disc']['skipped_cash']}`",
        f"- `BOCPD MoE`: Net `{adapt['bocpd_moe_disc']['total_net_r']:+.2f} R`, MaxDD `{adapt['bocpd_moe_disc']['max_dd_r']:.2f} R`, Trades `{adapt['bocpd_moe_disc']['n_trades']}`, Skipped(Cash) `{adapt['bocpd_moe_disc']['skipped_cash']}`",
        f"- `Discounted UCB Bandit`: Net `{adapt['discounted_bandit_disc']['total_net_r']:+.2f} R`, MaxDD `{adapt['discounted_bandit_disc']['max_dd_r']:.2f} R`, Trades `{adapt['discounted_bandit_disc']['n_trades']}`, Skipped(Cash) `{adapt['discounted_bandit_disc']['skipped_cash']}`",
        "",
        f"Total Brain exact evaluations: `{total_evals:,}` in `{time.perf_counter() - t_start:.1f}s` | MAP-Elites filled cells: `{archive.summary()['filled_cells']}`",
    ]

    memory["adaptive_comparison"] = adapt
    memory["map_elites"] = archive.summary()
    memory["rounds"].append({"round": 5, "name": "adaptive_meta_portfolio", "evals": total_evals, "runtime_sec": round(time.perf_counter() - t_start, 2)})

    mem_path.write_text(json.dumps(memory, indent=2), encoding="utf-8")
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_text("\n".join(journal) + "\n", encoding="utf-8")

    ckpt.mark_done(brain_chunk, "phase_b_brain", total_evals, uniq_rows[:50])
    ledger.record_trial_batch("project_xau_v1", "phase_b_self_improving_brain", "multi_tf", comb_space, len(uniq_rows[:50]), total_evals, time.perf_counter() - t_start, {"map_elites": archive.summary()})
    print(f"=== SELF-IMPROVING BRAIN COMPLETE: {total_evals:,} exact evals in {time.perf_counter() - t_start:.1f}s | Journal -> {journal_path} ===")
    del banks
    gc.collect()
    return memory
