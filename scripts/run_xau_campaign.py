"""PROJECT XAU — Staged Autonomous Research Campaign Orchestrator.

Usage:
  .venv/bin/python -u scripts/run_xau_campaign.py --stage audit
  .venv/bin/python -u scripts/run_xau_campaign.py --stage phase_a [--tf 1D|4H|2H|1H|30m|15m|5m]
  .venv/bin/python -u scripts/run_xau_campaign.py --stage phase_b
  .venv/bin/python -u scripts/run_xau_campaign.py --stage phase_cd
  .venv/bin/python -u scripts/run_xau_campaign.py --stage all
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.engine_benchmark import run_benchmark
from xau_factory.adaptive.meta_allocator import causal_bandit_allocator, causal_moe_equity
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import CostModel
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_params_array,
    run_c_batch_multi_sl,
    run_c_single,
)
from xau_factory.data.splits import (
    DISCOVERY_END_NS,
    HOLDOUT_START_NS,
    VAL_END_NS,
    VAL_START_NS,
    ResearchLedger,
    make_expanding_wfa_folds,
)
from xau_factory.data.timeframes import BarData, resample_from_m1
from xau_factory.evolution.de_pso_bo import differential_evolution_refine, pso_refine
from xau_factory.evolution.ga_gp import crossover_genomes, mutate_genome, random_symbolic_genome
from xau_factory.evolution.map_elites import MapElitesArchive
from xau_factory.evolution.nsga2 import CandidateScore, nsga2_select
from xau_factory.exits.stop_loss import compute_sl_distance
from xau_factory.exits.take_profit import build_discovery_exit_grid
from xau_factory.genome.compiler import FeatureBank, build_feature_bank, compile_genome, compute_entry_signal
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.search.screening_audit import run_screening_recall_audit
from xau_factory.validation.annual_metrics import compute_annual_breakdown
from xau_factory.validation.scientific_suite import (
    benjamini_hochberg_fdr,
    block_bootstrap_ci,
    cost_and_latency_stress,
    cpcv_pbo,
    max_t_null_pvalue,
    monte_carlo_trade_order,
    parameter_stability_matrix,
    psr_and_dsr,
    regime_and_era_breakdown,
)

DISCOVERY_FAMILIES = [
    "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
    "fft_cycle", "hurst_breakout", "fpt_drift", "entropy_breakout",
    "wasserstein_shift", "path_sig_momentum", "stat_arb_real_yield",
    "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
    "donchian_breakout", "donchian_40", "bb_reversion", "ichimoku_trend",
    "psar_trend", "stoch_rev", "pivot_bounce", "engulfing_confirm", "rsi_divergence",
]

SWEEP_FILTERS: list[tuple[str, list[dict[str, Any]]]] = [
    ("none", []),
    ("htf2h", [{"enabled": True, "kind": "htf_trend_align", "tf": "2H"}]),
    ("htf4h", [{"enabled": True, "kind": "htf_trend_align", "tf": "4H"}]),
    ("htf1d", [{"enabled": True, "kind": "htf_trend_align", "tf": "1D"}]),
    ("adx20", [{"enabled": True, "kind": "adx_min", "val": 20.0}]),
    ("ent90", [{"enabled": True, "kind": "entropy_max", "val": 0.90}]),
    ("dxy", [{"enabled": True, "kind": "macro_dxy_align"}]),
    ("bocpd", [{"enabled": True, "kind": "bocpd_stable", "val": 0.30}]),
]

TF_CONFIGS = [
    ("1D", ["ALL_NON_ROLLOVER"], SWEEP_FILTERS[:1] + SWEEP_FILTERS[4:]),
    ("4H", ["ALL_NON_ROLLOVER", "LONDON", "NY", "LIQUID_LONDON_NY", "DYNAMIC_VOL_ACTIVE"], SWEEP_FILTERS),
    ("2H", ["ALL_NON_ROLLOVER", "LONDON", "NY", "LONDON_NY_OVERLAP", "LIQUID_LONDON_NY"], SWEEP_FILTERS[:6]),
    ("1H", ["ALL_NON_ROLLOVER", "LONDON", "NY", "LONDON_NY_OVERLAP", "ASIA", "LIQUID_LONDON_NY"], SWEEP_FILTERS[:6]),
    ("30m", ["ALL_NON_ROLLOVER", "LONDON", "NY", "LONDON_NY_OVERLAP", "LIQUID_LONDON_NY"], SWEEP_FILTERS[:5]),
    ("15m", ["ALL_NON_ROLLOVER", "LONDON_NY_OVERLAP", "LIQUID_LONDON_NY", "DYNAMIC_VOL_ACTIVE"], SWEEP_FILTERS[:4]),
    ("5m", ["LONDON_NY_OVERLAP", "DYNAMIC_VOL_ACTIVE"], SWEEP_FILTERS[:3]),
]


def _score_row(net_r: float, n_trades: int, max_dd_r: float, n_years: int, yrs_pos: int, yrs_30: int, min_trades: int) -> float:
    if n_trades < min_trades:
        return -1e9
    mean_yr = net_r / max(n_years, 1)
    cons = yrs_pos / max(n_years, 1)
    dd_pen = 1.0 / (1.0 + max_dd_r / 20.0)
    return float(mean_yr * (0.4 + 0.6 * cons) * dd_pen + 0.05 * yrs_30)


def _align_daily_matrix(results_list: list[Any]) -> np.ndarray:
    all_days = sorted(set().union(*(set(r.daily_day_ids.tolist()) for r in results_list if len(r.daily_day_ids) > 0)))
    if not all_days:
        return np.zeros((0, len(results_list)), dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(all_days)}
    mat = np.zeros((len(all_days), len(results_list)), dtype=np.float64)
    for j, r in enumerate(results_list):
        for d, ret in zip(r.daily_day_ids.tolist(), r.daily_returns_fixed.tolist()):
            mat[day_pos[d], j] = ret
    return mat


def _build_sl_sweep_bank(bank: FeatureBank) -> tuple[np.ndarray, list[tuple[str, float, int]]]:
    specs: list[tuple[str, float, int]] = []
    for m in (0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        specs.append(("atr", m, 14))
    for p in (0.3, 0.5, 0.8, 1.2):
        specs.append(("fixed_pct", p, 14))
    for u in (5.0, 10.0, 20.0):
        specs.append(("fixed_usd", u, 14))
    for m in ("volatility_gk", "donchian_hh_ll", "market_structure", "liquidity_sweep", "fractal_williams", "regime_atr", "dynamic_kalman_wavelet"):
        for w in (1.0, 2.0):
            specs.append((m, w, 20))
    for q in (0.75, 0.90):
        specs.append(("statistical_quantile", q, 14))
    for k in (1.0, 1.75):
        specs.append(("probability_cf", k, 20))

    rows_clean = [
        compute_sl_distance(bank.bars, mod, par, atr_cache=bank.atr_cache, regime_id=bank.regime_id, lookback=lb)
        for mod, par, lb in specs
    ]
    return np.ascontiguousarray(np.vstack(rows_clean), dtype=np.float64), specs


def _load_shared_context():
    sealed_path = ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet"
    manifest = json.loads((ROOT / "data" / "sealed" / "manifest.json").read_text())
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    m1 = pd.read_parquet(sealed_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
    m1_ts = m1["ts_ns"].to_numpy(np.int64)
    m1_o = m1["open"].to_numpy(np.float64)
    m1_h = m1["high"].to_numpy(np.float64)
    m1_l = m1["low"].to_numpy(np.float64)
    m1_c = m1["close"].to_numpy(np.float64)
    m1_v = m1["volume"].to_numpy(np.float64)
    del m1
    print(f"=== Loaded Sealed XAU/USD M1 ({manifest['total_bars']:,} bars, {manifest['min_utc']} .. {manifest['max_utc']}) ===")
    htf_ref = {tf: resample_from_m1(m1_ts, m1_o, m1_h, m1_l, m1_c, m1_v, tf) for tf in ("1H", "2H", "4H", "1D")}
    first_year = int(htf_ref["1D"].year[0])
    return manifest, fred_df, (m1_ts, m1_o, m1_h, m1_l, m1_c, m1_v), htf_ref, first_year


def _make_bars_and_bounds(m1_tup, htf_ref, tf: str):
    bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(*m1_tup, tf)
    disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
    val_start = int(np.searchsorted(bd.open_ts_ns, VAL_START_NS, side="left"))
    val_end = int(np.searchsorted(bd.open_ts_ns, VAL_END_NS, side="right"))
    hold_start = int(np.searchsorted(bd.open_ts_ns, HOLDOUT_START_NS, side="left"))
    return bd, disc_end, val_start, val_end, hold_start


def run_stage_audit(manifest, fred_df, m1_tup, htf_ref, ledger: ResearchLedger, cm: CostModel) -> dict:
    bench_path = ROOT / "artifacts" / "engine_benchmark.json"
    if not bench_path.exists():
        run_benchmark()
    audit_path = ROOT / "artifacts" / "screening_recall_audit.json"
    if audit_path.exists():
        s_audit = json.loads(audit_path.read_text())
        print("Using cached Screening Recall Audit:", json.dumps(s_audit))
        return s_audit

    _, _, m1_h, m1_l, _, _ = m1_tup
    banks: dict[str, FeatureBank] = {}
    disc_end_map: dict[str, int] = {}
    for tf in ("15m", "30m", "1H", "2H", "4H", "1D"):
        t0 = time.perf_counter()
        bd, d_end, _, _, _ = _make_bars_and_bounds(m1_tup, htf_ref, tf)
        banks[tf] = build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(300, d_end // 3), htf_bars_map=htf_ref)
        disc_end_map[tf] = d_end
        print(f"  FeatureBank {tf:3s} ({len(bd):,} bars) ready in {time.perf_counter()-t0:.2f}s")

    print("=== Running Screening Recall Audit (2,000 random unscreened genomes on Discovery) ===")
    s_audit = run_screening_recall_audit(banks, m1_h, m1_l, sample_size=2000, seed=2026, cost_model=cm, end_idx_by_tf=disc_end_map)
    audit_path.write_text(json.dumps(s_audit, indent=2), encoding="utf-8")
    ledger.record_screening_audit(s_audit["sample_size"], s_audit["new_top5pct_miss_rate"], s_audit)
    print("Screening Recall Audit:", json.dumps(s_audit))
    if not s_audit["passed_lt_2pct_miss_gate"]:
        raise RuntimeError(f"Screening recall audit FAILED <2% miss gate: {s_audit}")
    return s_audit


def run_stage_phase_a(manifest, fred_df, m1_tup, htf_ref, first_year: int, ledger: ResearchLedger, ckpt: CampaignCheckpoint, cm: CostModel, only_tf: str | None = None) -> None:
    _, _, m1_h, m1_l, _, _ = m1_tup
    comb_space = compute_combinatorial_space_size()
    disc_years = 2021 - first_year + 1
    exit_presets = build_discovery_exit_grid()
    exit_params_arr = pack_params_array([ep.params for ep in exit_presets])
    n_exit = len(exit_presets)
    ledger.record_window_open("DISCOVERY", "PHASE_A", manifest["sha256"], {"end_utc": "2021-12-31", "only_tf": only_tf})

    for tf, sess_list, filt_list in TF_CONFIGS:
        if only_tf is not None and tf != only_tf:
            continue
        chunk_id = f"phase_a_{tf}"
        if ckpt.is_done(chunk_id):
            print(f"  [SKIP cached] {chunk_id}")
            continue
        t_fb = time.perf_counter()
        bd, disc_end, _, _, _ = _make_bars_and_bounds(m1_tup, htf_ref, tf)
        bank = build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(300, disc_end // 3), htf_bars_map=htf_ref)
        print(f"=== Phase A [{tf:3s}] ({len(bd):,} bars, disc={disc_end:,}) | FeatureBank {time.perf_counter()-t_fb:.2f}s ===")

        min_tr = 35 if tf == "1D" else (60 if tf in ("4H", "2H") else 100)
        sl_mat, sl_specs = _build_sl_sweep_bank(bank)
        n_sl = len(sl_specs)
        tf_t0 = time.perf_counter()
        tf_evals = 0
        fam_sigs = {fam: compute_entry_signal(bank, fam, 1.2) for fam in DISCOVERY_FAMILIES}
        tf_top: list[dict[str, Any]] = []

        for fam in DISCOVERY_FAMILIES:
            base_sig, ex_l, ex_s = fam_sigs[fam]
            for sess_name in sess_list:
                s_mask = bank.sessions[sess_name]
                for fname, fspecs in filt_list:
                    d_l = s_mask.copy()
                    d_s = s_mask.copy()
                    for cf in fspecs:
                        kind = cf["kind"]
                        if kind == "htf_trend_align":
                            ht = bank.htf_trend_by_tf.get(cf["tf"], bank.feats["htf_trend_z"])
                            d_l &= ht > 0; d_s &= ht < 0
                        elif kind == "adx_min":
                            ok = np.nan_to_num(bank.raw["adx14"], nan=0.0) >= cf["val"]
                            d_l &= ok; d_s &= ok
                        elif kind == "entropy_max":
                            ok = bank.feats["perm_ent"] <= cf["val"]
                            d_l &= ok; d_s &= ok
                        elif kind == "macro_dxy_align":
                            dc = bank.feats["dxy_chg"]
                            d_l &= dc <= 0.25; d_s &= dc >= -0.25
                        elif kind == "bocpd_stable":
                            ok = bank.feats["bocpd_cp"] < cf["val"]
                            d_l &= ok; d_s &= ok

                    sig = np.where((base_sig == 1) & d_l, 1, np.where((base_sig == -1) & d_s, -1, 0)).astype(np.int8)
                    sig[:120] = 0
                    if int(np.count_nonzero(sig[:disc_end])) < min_tr // 2:
                        continue
                    ns = build_next_sig_idx(sig, 0, disc_end)
                    out_s, ann_mat, _ = run_c_batch_multi_sl(
                        bank.bars, sig, sl_mat, exit_params_arr, n_exit,
                        ex_l, ex_s, bank.atr14, bank.regime_id, ns,
                        cm, m1_h, m1_l, 0, disc_end,
                        return_annual_mat=True, track_daily_sharpe=False,
                    )
                    n_cfgs = n_sl * n_exit
                    tf_evals += n_cfgs

                    trs = out_s["n_trades"]
                    net_r = out_s["total_net_r"]
                    mdd = out_s["max_dd_r"]
                    y30 = out_s["years_ge_30r"]
                    yrs_pos = np.sum(ann_mat > 0.0, axis=1) if ann_mat is not None else np.zeros(n_cfgs)
                    valid = (trs >= min_tr) & (net_r > 0.0)
                    if not np.any(valid):
                        continue
                    v_idx = np.flatnonzero(valid)
                    mean_yr = net_r[v_idx] / max(disc_years, 1)
                    cons = yrs_pos[v_idx] / max(disc_years, 1)
                    scores = mean_yr * (0.4 + 0.6 * cons) / (1.0 + mdd[v_idx] / 20.0) + 0.05 * y30[v_idx]
                    best_local = int(v_idx[int(np.argmax(scores))])
                    best_sc = float(np.max(scores))

                    si = best_local // n_exit
                    ei = best_local % n_exit
                    sl_mod, sl_par, sl_lb = sl_specs[si]
                    ep = exit_presets[ei]
                    g = StrategyGenome(
                        entry_model={"family": fam, "threshold": 1.2},
                        math_features={},
                        long_conditions={"enabled": True},
                        short_conditions={"enabled": True},
                        market_regime={"enabled": False},
                        timeframe={"entry_tf": tf, "regime_tf": "4H" if tf != "1D" else "1D", "risk_tf": tf},
                        session_filter={"session": sess_name},
                        confirmation_filters=copy.deepcopy(fspecs),
                        stop_loss_model={"model": sl_mod, "param": sl_par, "lookback": sl_lb},
                        take_profit_model={"enabled": ep.params.tp_r > 0, "tp_r": ep.params.tp_r},
                        exit_model={
                            "be_enabled": ep.params.be_trigger_r > 0, "be_trigger_r": ep.params.be_trigger_r, "be_offset_r": ep.params.be_offset_r,
                            "trail_enabled": ep.params.trail_mult > 0, "trail_mult": ep.params.trail_mult, "trail_start_r": ep.params.trail_start_r,
                            "partial_enabled": ep.params.partial_tp_r > 0, "partial_tp_r": ep.params.partial_tp_r, "partial_tp_frac": ep.params.partial_tp_frac, "be_on_partial": bool(ep.params.be_on_partial),
                            "time_enabled": ep.params.max_hold_bars > 0, "max_hold_bars": ep.params.max_hold_bars,
                            "use_signal_exit": bool(ep.params.use_signal_exit),
                            "use_regime_exit": bool(ep.params.use_regime_exit),
                        },
                        position_management={"order_type": 0, "order_offset_atr": 0.0, "cooldown_bars": 0},
                        risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": 30.0},
                        adaptation_model={"enabled": False},
                    ).finalize()
                    tf_top.append({
                        "genome_id": g.genome_id, "timeframe": tf, "family": fam,
                        "score": round(best_sc, 4),
                        "total_net_r": round(float(net_r[best_local]), 3),
                        "mean_annual_r": round(float(net_r[best_local] / max(disc_years, 1)), 3),
                        "sharpe": 0.0, "max_dd_r": round(float(mdd[best_local]), 3),
                        "years_ge_30r": int(y30[best_local]), "n_trades": int(trs[best_local]),
                        "genome": g.canonical_dict(),
                        "metrics": {"sl_model": sl_mod, "sl_param": sl_par, "exit_preset": ep.name, "session": sess_name, "filter": fname, "yrs_pos": int(yrs_pos[best_local])},
                    })

        tf_top.sort(key=lambda r: r["score"], reverse=True)
        seen_g: set[str] = set()
        kept = []
        for r in tf_top:
            if r["genome_id"] not in seen_g:
                seen_g.add(r["genome_id"])
                kept.append(r)
            if len(kept) >= 35:
                break
        dt_tf = time.perf_counter() - tf_t0
        ckpt.mark_done(chunk_id, "phase_a", tf_evals, kept)
        ledger.record_trial_batch("project_xau_v1", "phase_a_sweep", tf, comb_space, len(kept), tf_evals, dt_tf, {"sessions": sess_list, "n_sl": n_sl, "n_exit": n_exit})
        best_s = f"{kept[0]['family']} mean={kept[0]['mean_annual_r']:.2f}R/yr dd={kept[0]['max_dd_r']:.1f}R" if kept else "NONE"
        print(f"  [{tf:3s}] DONE: {tf_evals:,} exact backtests in {dt_tf:.1f}s ({tf_evals/max(dt_tf,1e-9):,.0f} bt/s) | top={best_s}")
        del bank, sl_mat, fam_sigs
        gc.collect()


def run_stage_phase_b(manifest, fred_df, m1_tup, htf_ref, first_year: int, ledger: ResearchLedger, ckpt: CampaignCheckpoint, cm: CostModel) -> None:
    evo_chunk = "phase_b_evo_v1"
    if ckpt.is_done(evo_chunk):
        print(f"[SKIP cached] {evo_chunk}")
        return
    _, _, m1_h, m1_l, _, _ = m1_tup
    comb_space = compute_combinatorial_space_size()
    disc_years = 2021 - first_year + 1
    evo_tfs = ["15m", "30m", "1H", "2H", "4H", "1D"]
    banks: dict[str, FeatureBank] = {}
    disc_end_map: dict[str, int] = {}
    for tf in evo_tfs:
        bd, d_end, _, _, _ = _make_bars_and_bounds(m1_tup, htf_ref, tf)
        banks[tf] = build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(300, d_end // 3), htf_bars_map=htf_ref)
        disc_end_map[tf] = d_end

    rng = random.Random(20261225)
    archive = MapElitesArchive()
    seed_rows = ckpt.top_candidates(limit=80)
    pop_genomes: list[StrategyGenome] = [StrategyGenome.from_dict(r["genome"]) for r in seed_rows[:50]]
    while len(pop_genomes) < 110:
        pop_genomes.append(random_symbolic_genome(rng, rng.choice(evo_tfs), ["1H", "4H", "1D"]))

    def eval_genome_disc(g: StrategyGenome) -> tuple[float, dict[str, Any]]:
        tf = g.timeframe.get("entry_tf", "1H")
        if tf not in banks:
            tf = "1H"
        bank = banks[tf]
        disc_end = disc_end_map[tf]
        min_tr = 35 if tf == "1D" else (60 if tf in ("4H", "2H") else 100)
        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
        res = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, disc_end, record_trades=False)
        dr = res.daily_returns_fixed
        sh = float(dr.mean() / dr.std(ddof=1) * math.sqrt(252.0)) if (len(dr) > 20 and dr.std(ddof=1) > 1e-12) else 0.0
        yrs_pos = sum(1 for v in res.annual_r.values() if v > 0.0)
        yrs_30 = sum(1 for v in res.annual_r.values() if v >= 30.0)
        sc = _score_row(res.total_net_r, res.n_trades, res.max_dd_r, disc_years, yrs_pos, yrs_30, min_tr)
        mean_yr = res.total_net_r / max(disc_years, 1)
        return sc, {
            "genome_id": g.genome_id, "timeframe": tf, "family": g.entry_model.get("family", "?"),
            "score": round(sc, 4), "total_net_r": round(res.total_net_r, 3),
            "mean_annual_r": round(mean_yr, 3), "sharpe": round(sh, 4),
            "max_dd_r": round(res.max_dd_r, 3), "years_ge_30r": yrs_30, "n_trades": res.n_trades,
            "yrs_pos": yrs_pos, "genome": g.canonical_dict(),
            "metrics": {"formula": g.entry_model.get("formula", g.entry_model.get("family")), "sl_model": g.stop_loss_model.get("model")},
        }

    t_evo = time.perf_counter()
    evo_evals = 0
    evaluated_ids: set[str] = set()
    all_evo_rows: list[dict[str, Any]] = []
    n_gens = 7
    for gen in range(n_gens):
        scored: list[CandidateScore] = []
        for g in pop_genomes:
            gid = g.compute_hash()
            if gid in evaluated_ids:
                continue
            evaluated_ids.add(gid)
            sc, row = eval_genome_disc(g)
            evo_evals += 1
            all_evo_rows.append(row)
            if sc > -1e8:
                archive.try_insert(row["timeframe"], row["family"], row["n_trades"] / max(disc_years, 1), sc, row["genome"], row)
                scored.append(CandidateScore(gid, (row["mean_annual_r"], row["sharpe"], -row["max_dd_r"], row["yrs_pos"] / max(disc_years, 1)), row))
        parents = nsga2_select(scored, min(32, len(scored))) if scored else []
        parent_gs = [StrategyGenome.from_dict(p.payload["genome"]) for p in parents]
        next_pop = list(parent_gs[:16])
        while len(next_pop) < 100:
            if len(parent_gs) >= 2 and rng.random() < 0.45:
                ch = crossover_genomes(rng.choice(parent_gs), rng.choice(parent_gs), rng)
                next_pop.append(mutate_genome(ch, rng, evo_tfs, ["1H", "4H", "1D"]))
            elif parent_gs and rng.random() < 0.80:
                next_pop.append(mutate_genome(rng.choice(parent_gs), rng, evo_tfs, ["1H", "4H", "1D"]))
            else:
                next_pop.append(random_symbolic_genome(rng, rng.choice(evo_tfs), ["1H", "4H", "1D"]))
        pop_genomes = next_pop
        best_g = max(all_evo_rows, key=lambda r: r["score"]) if all_evo_rows else {}
        print(f"  [Evo Gen {gen+1}/{n_gens}] evals={evo_evals} | best={best_g.get('family')}({best_g.get('timeframe')}) {best_g.get('mean_annual_r',0):.2f}R/yr Sharpe={best_g.get('sharpe',0):.2f}")

    all_evo_rows.sort(key=lambda r: r["score"], reverse=True)
    seen_arch: set[tuple[str, str]] = set()
    refine_targets = []
    for r in all_evo_rows + seed_rows:
        k = (r["timeframe"], r["family"])
        if k not in seen_arch:
            seen_arch.add(k)
            refine_targets.append(r)
        if len(refine_targets) >= 8:
            break

    refined_rows: list[dict[str, Any]] = []
    for idx_t, base_r in enumerate(refine_targets):
        bg = StrategyGenome.from_dict(base_r["genome"])
        sl_m = bg.stop_loss_model["model"]
        sl_b = (0.6, 0.96) if sl_m == "statistical_quantile" else ((3.0, 30.0) if sl_m == "fixed_usd" else (0.3, 4.5))
        bounds = [sl_b, (0.8, 6.0), (0.8, 2.5)]

        def obj(vec: np.ndarray) -> float:
            nonlocal evo_evals
            gg = StrategyGenome.from_dict(copy.deepcopy(bg.canonical_dict()))
            gg.stop_loss_model["param"] = round(float(vec[0]), 3)
            gg.take_profit_model = {"enabled": True, "tp_r": round(float(vec[1]), 2)}
            gg.exit_model["trail_enabled"] = bool(vec[2] > 1.0)
            gg.exit_model["trail_mult"] = round(float(vec[2]), 2) if vec[2] > 1.0 else 0.0
            sc0, _ = eval_genome_disc(gg)
            evo_evals += 1
            return sc0

        if idx_t % 2 == 0:
            best_v, _, _ = differential_evolution_refine(obj, bounds, pop_size=12, generations=4, seed=42 + idx_t)
        else:
            best_v, _, _ = pso_refine(obj, bounds, n_particles=12, iters=4, seed=99 + idx_t)
        fg = StrategyGenome.from_dict(copy.deepcopy(bg.canonical_dict()))
        fg.stop_loss_model["param"] = round(float(best_v[0]), 3)
        fg.take_profit_model = {"enabled": True, "tp_r": round(float(best_v[1]), 2)}
        fg.exit_model["trail_enabled"] = bool(best_v[2] > 1.0)
        fg.exit_model["trail_mult"] = round(float(best_v[2]), 2) if best_v[2] > 1.0 else 0.0
        fg.finalize()
        _, row_f = eval_genome_disc(fg)
        refined_rows.append(row_f)

    combined_b = sorted(all_evo_rows + refined_rows, key=lambda r: r["score"], reverse=True)
    seen_b: set[str] = set()
    kept_b = []
    for r in combined_b:
        if r["genome_id"] not in seen_b:
            seen_b.add(r["genome_id"])
            kept_b.append(r)
        if len(kept_b) >= 40:
            break
    dt_evo = time.perf_counter() - t_evo
    ckpt.mark_done(evo_chunk, "phase_b_evo", evo_evals, kept_b)
    ledger.record_trial_batch("project_xau_v1", "phase_b_evolution", "multi_tf", comb_space, len(kept_b), evo_evals, dt_evo, {"map_elites": archive.summary()})
    print(f"  [Phase B done] {evo_evals:,} exact evolutionary evals in {dt_evo:.1f}s | MAP-Elites={archive.summary()}")


def run_stage_phase_cd(manifest, fred_df, m1_tup, htf_ref, first_year: int, ledger: ResearchLedger, ckpt: CampaignCheckpoint, cm: CostModel) -> None:
    t0 = time.perf_counter()
    _, _, m1_h, m1_l, _, _ = m1_tup
    comb_space = compute_combinatorial_space_size()
    exit_presets = build_discovery_exit_grid()
    s_audit = json.loads((ROOT / "artifacts" / "screening_recall_audit.json").read_text())

    pool = ckpt.top_candidates(limit=160)
    selected_rows: list[dict[str, Any]] = []
    seen_cell: set[tuple[str, str]] = set()
    for r in pool:
        key = (r["timeframe"], r["family"])
        if key not in seen_cell and r["n_trades"] >= (35 if r["timeframe"] == "1D" else 60):
            seen_cell.add(key)
            selected_rows.append(r)
        if len(selected_rows) >= 16:
            break

    needed_tfs = sorted({r["timeframe"] for r in selected_rows})
    banks: dict[str, FeatureBank] = {}
    disc_end_map: dict[str, int] = {}
    val_start_map: dict[str, int] = {}
    val_end_map: dict[str, int] = {}
    hold_start_map: dict[str, int] = {}
    for tf in needed_tfs:
        bd, d_e, v_s, v_e, h_s = _make_bars_and_bounds(m1_tup, htf_ref, tf)
        banks[tf] = build_feature_bank(
            bd,
            fred_df=fred_df,
            hmm_train_end_idx=max(300, d_e // 3),
            htf_bars_map=htf_ref,
            fast_intraday=(tf in ("1m", "2m", "3m", "5m", "7m", "10m")),
        )
        disc_end_map[tf] = d_e; val_start_map[tf] = v_s; val_end_map[tf] = v_e; hold_start_map[tf] = h_s

    print("=== Stage C: Adaptive Market Intelligence (Forward HMM vs BOCPD vs Composite MoE & Bandit) ===")
    specialist_trades_comp: dict[str, list[Any]] = {}
    specialist_trades_hmm: dict[str, list[Any]] = {}
    specialist_trades_bocpd: dict[str, list[Any]] = {}
    for r in selected_rows[:6]:
        g = StrategyGenome.from_dict(r["genome"])
        tf = g.timeframe["entry_tf"]
        bank = banks[tf]
        disc_end = disc_end_map[tf]
        sig, sl, ex_l, ex_s, _, params = compile_genome(g, bank)
        name = f"{tf}_{g.entry_model['family']}_{g.genome_id[:6]}"
        specialist_trades_comp[name] = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, bank.regime_id, cm, params, m1_h, m1_l, 0, disc_end, record_trades=True).trades
        specialist_trades_hmm[name] = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, bank.hmm_state, cm, params, m1_h, m1_l, 0, disc_end, record_trades=True).trades
        specialist_trades_bocpd[name] = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, bank.bocpd_state, cm, params, m1_h, m1_l, 0, disc_end, record_trades=True).trades

    adaptive_report = {
        "composite_moe_disc": {k: v for k, v in causal_moe_equity(8, specialist_trades_comp, allow_cash=True).items() if k != "trades"},
        "forward_hmm_moe_disc": {k: v for k, v in causal_moe_equity(3, specialist_trades_hmm, allow_cash=True).items() if k != "trades"},
        "bocpd_moe_disc": {k: v for k, v in causal_moe_equity(2, specialist_trades_bocpd, allow_cash=True).items() if k != "trades"},
        "discounted_bandit_disc": {k: v for k, v in causal_bandit_allocator(specialist_trades_comp, allow_cash=True).items() if k != "trades"},
        "best_single_specialist_disc_r": round(max((sum(t.realized_r for t in trs) for trs in specialist_trades_comp.values()), default=0.0), 3),
    }
    (ROOT / "artifacts" / "adaptive_comparison.json").write_text(json.dumps(adaptive_report, indent=2), encoding="utf-8")
    print("Adaptive:", json.dumps({k: ({"net_r": round(v["total_net_r"], 2), "mdd": round(v["max_dd_r"], 2), "trades": v["n_trades"], "skipped_cash": v["skipped_cash"]} if isinstance(v, dict) else v) for k, v in adaptive_report.items()}))

    cum_counts = ledger.cumulative_counts("project_xau_v1")
    total_n_trials = max(cum_counts["exact_backtests"], ckpt.total_evals(), 1)
    print(f"=== Stage D: Validation (2022-2023) & ONCE-ONLY Holdout (2024-2026) | Cumulative Exact N_trials={total_n_trials:,} ===")
    ledger.record_window_open("VALIDATION_2022_2023", "PHASE_D", manifest["sha256"], {"n_finalists": len(selected_rows)})
    ledger.record_window_open("SEALED_HOLDOUT_2024_2026", "PHASE_D_SINGLE_OPEN", manifest["sha256"], {"n_finalists": len(selected_rows)})

    disc_c_results = []
    for r in selected_rows:
        g = StrategyGenome.from_dict(r["genome"]).finalize()
        tf = g.timeframe["entry_tf"]
        bank = banks[tf]
        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
        disc_c_results.append(run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, disc_end_map[tf], record_trades=False))

    disc_mat = _align_daily_matrix(disc_c_results)
    pbo_global = cpcv_pbo(disc_mat, n_splits=8, purge_days=5)
    print("Pool CPCV/PBO (Discovery):", json.dumps(pbo_global))

    def nested_wfa_evaluate(bank: FeatureBank, sig: np.ndarray, ex_l: np.ndarray, ex_s: np.ndarray, reg: np.ndarray, sl_model: str, sl_lb: int, base_param: float) -> dict[str, Any]:
        folds = make_expanding_wfa_folds(first_year=first_year, last_discovery_year=2021, min_train_years=4)
        if sl_model == "statistical_quantile":
            sl_params = [round(min(0.97, max(0.55, base_param * s)), 3) for s in (0.85, 0.92, 1.0, 1.05, 1.10)]
        else:
            sl_params = [round(max(0.25, base_param * s), 3) for s in (0.7, 0.85, 1.0, 1.2, 1.4, 1.7)]
        sl_mat = np.ascontiguousarray(np.vstack([compute_sl_distance(bank.bars, sl_model, sp, atr_cache=bank.atr_cache, regime_id=bank.regime_id, lookback=sl_lb) for sp in sl_params]), dtype=np.float64)
        wfa_exits = [exit_presets[i] for i in range(0, len(exit_presets), max(1, len(exit_presets) // 10))][:12]
        wfa_p_arr = pack_params_array([ep.params for ep in wfa_exits])
        n_ex = len(wfa_exits)

        fold_rows: list[dict[str, Any]] = []
        oos_daily_list: list[np.ndarray] = []
        stitched_r = 0.0
        yrs_pos = 0
        years_arr = bank.bars.year
        for fl in folds:
            tr_end = int(np.searchsorted(years_arr, fl.train_end_year, side="right"))
            te_start = tr_end
            te_end = int(np.searchsorted(years_arr, fl.test_year, side="right"))
            if tr_end < 100 or te_end <= te_start:
                continue
            ns_tr = build_next_sig_idx(sig, 0, tr_end)
            out_s, _, _ = run_c_batch_multi_sl(bank.bars, sig, sl_mat, wfa_p_arr, n_ex, ex_l, ex_s, bank.atr14, reg, ns_tr, cm, m1_h, m1_l, 0, tr_end, return_annual_mat=False, track_daily_sharpe=False)
            min_tr_fold = 15 if bank.tf == "1D" else 30
            valid = out_s["n_trades"] >= min_tr_fold
            if not np.any(valid):
                best_idx = 0
            else:
                v_idx = np.flatnonzero(valid)
                sc = out_s["total_net_r"][v_idx] / (1.0 + out_s["max_dd_r"][v_idx] / 20.0)
                best_idx = int(v_idx[int(np.argmax(sc))])
            si = best_idx // n_ex
            ei = best_idx % n_ex
            oos_res = run_c_single(bank.bars, sig, sl_mat[si], ex_l, ex_s, bank.atr14, reg, cm, wfa_exits[ei].params, m1_h, m1_l, te_start, te_end, record_trades=False)
            stitched_r += oos_res.total_net_r
            if oos_res.total_net_r > 0.0:
                yrs_pos += 1
            if len(oos_res.daily_returns_fixed) > 0:
                oos_daily_list.append(oos_res.daily_returns_fixed)
            fold_rows.append({
                "test_year": fl.test_year, "train_end_year": fl.train_end_year,
                "selected_sl_param": sl_params[si], "selected_exit": wfa_exits[ei].name,
                "oos_net_r": round(oos_res.total_net_r, 3), "oos_trades": oos_res.n_trades, "oos_max_dd_r": round(oos_res.max_dd_r, 3),
            })

        if oos_daily_list:
            cat = np.concatenate(oos_daily_list)
            sd = float(np.std(cat, ddof=1))
            oos_sh = float(np.mean(cat) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        else:
            oos_sh = 0.0
        return {
            "n_folds": len(fold_rows), "stitched_oos_net_r": round(stitched_r, 3),
            "stitched_oos_mean_annual_r": round(stitched_r / max(len(fold_rows), 1), 3),
            "stitched_oos_sharpe": round(oos_sh, 4), "oos_positive_years": yrs_pos, "folds": fold_rows,
        }

    p_vals_raw: list[float] = []
    cand_reports: list[dict[str, Any]] = []
    for idx_c, r in enumerate(selected_rows):
        g = StrategyGenome.from_dict(r["genome"]).finalize()
        tf = g.timeframe["entry_tf"]
        bank = banks[tf]
        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)

        dec_disc = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, disc_end_map[tf], record_trades=True)
        dec_val = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, val_start_map[tf], val_end_map[tf], record_trades=True)
        dec_hold = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, hold_start_map[tf], len(bank.bars), record_trades=True)
        dec_full = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, len(bank.bars), record_trades=True)
        c_full = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, m1_h, m1_l, 0, len(bank.bars), record_trades=False)
        reconciled = (c_full.n_trades == dec_full.n_trades) and (abs(c_full.total_net_r - dec_full.total_net_r) < 1e-5)

        ann_full = compute_annual_breakdown(dec_full)
        ann_disc = compute_annual_breakdown(dec_disc)
        ann_val = compute_annual_breakdown(dec_val)
        ann_hold = compute_annual_breakdown(dec_hold)
        nwfa = nested_wfa_evaluate(bank, sig, ex_l, ex_s, reg, str(g.stop_loss_model.get("model", "atr")), int(g.stop_loss_model.get("lookback", 14)), float(g.stop_loss_model.get("param", 1.5)))
        dsr_disc = psr_and_dsr(dec_disc.daily_returns_fixed, n_trials=total_n_trials)
        dsr_full = psr_and_dsr(dec_full.daily_returns_fixed, n_trials=total_n_trials)
        maxt_p = max_t_null_pvalue(disc_mat[:, idx_c], disc_mat, n_blocks=32, n_draws=1000, seed=77)
        p_vals_raw.append(maxt_p)

        boot_ci = block_bootstrap_ci(dec_full.daily_returns_fixed, n_draws=5000, block_len=20, seed=2026 + idx_c)
        mc = monte_carlo_trade_order(np.array([t.realized_r for t in dec_full.trades], dtype=np.float64), n_draws=10_000, ruin_threshold_r=25.0, seed=101 + idx_c)
        stress = cost_and_latency_stress(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, params, m1_h, m1_l, 0, len(bank.bars))
        stab = parameter_stability_matrix(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, params, m1_h, m1_l, 0, disc_end_map[tf])
        reg_era = regime_and_era_breakdown(dec_full)

        checks = {
            "dual_engine_reconciled": reconciled,
            "mean_annual_r_ge_30": ann_full["summary"]["mean_annual_r"] >= 30.0,
            "all_years_ge_30r": ann_full["summary"]["years_meeting_30r"] == ann_full["summary"]["total_years"],
            "sharpe_ge_2_0": ann_full["summary"]["overall_sharpe_ddof1"] >= 2.0,
            "dsr_disc_ge_0_95": dsr_disc["dsr"] >= 0.95,
            "pbo_le_0_30": pbo_global["pbo"] <= 0.30,
            "nested_wfa_oos_positive": nwfa["stitched_oos_net_r"] > 0.0,
            "cost_1_5x_positive": stress["cost_1.5x"]["total_net_r"] > 0.0,
            "val_2022_2023_positive": dec_val.total_net_r > 0.0,
            "holdout_2024_2026_positive": dec_hold.total_net_r > 0.0,
            "holdout_sharpe_positive": ann_hold["summary"]["overall_sharpe_ddof1"] > 0.0,
            "max_dd_le_25r": ann_full["summary"]["overall_max_dd_r"] <= 25.0,
            "plateau_stable": stab["plateau_stable"],
        }

        cdir = ROOT / "deliverables" / "candidates" / g.genome_id
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "genome.json").write_text(g.to_json(), encoding="utf-8")
        pd.DataFrame([asdict(t) for t in dec_full.trades]).to_csv(cdir / "trades_exact_decimal.csv", index=False)
        pd.DataFrame(ann_full["years"]).to_csv(cdir / "annual_r_table.csv", index=False)
        np.savez_compressed(
            cdir / "curves.npz",
            day_ids=dec_full.daily_day_ids, ret_fixed=dec_full.daily_returns_fixed, ret_comp=dec_full.daily_returns_comp,
            mc_mdds=np.array(mc.get("samples_for_plot", []), dtype=np.float64),
            trade_r=np.array([t.realized_r for t in dec_full.trades], dtype=np.float64),
        )
        mc_clean = {k: v for k, v in mc.items() if k != "samples_for_plot"}
        cand_reports.append({
            "genome_id": g.genome_id, "timeframe": tf, "family": g.entry_model.get("family"),
            "formula": g.entry_model.get("formula", g.entry_model.get("family")),
            "session": g.session_filter.get("session"), "sl_model": g.stop_loss_model,
            "tp_model": g.take_profit_model, "exit_model": g.exit_model,
            "status": "PENDING_FDR", "checks": checks, "failed_gates": [],
            "reconciled_c_vs_decimal": {"c_trades": c_full.n_trades, "dec_trades": dec_full.n_trades, "c_net_r": round(c_full.total_net_r, 6), "dec_net_r": round(dec_full.total_net_r, 6), "abs_diff_r": round(abs(c_full.total_net_r - dec_full.total_net_r), 8)},
            "full_summary": ann_full["summary"], "discovery_summary": ann_disc["summary"],
            "validation_2022_2023_summary": ann_val["summary"], "holdout_2024_2026_summary": ann_hold["summary"],
            "annual_years": ann_full["years"], "nested_wfa": nwfa,
            "dsr_discovery": dsr_disc, "dsr_full": dsr_full, "max_t_pvalue": maxt_p,
            "block_bootstrap_ci": boot_ci, "monte_carlo_10k": mc_clean,
            "cost_and_latency_stress": stress, "parameter_stability": stab, "regime_and_era": reg_era,
        })

    fdr = benjamini_hochberg_fdr(p_vals_raw, alpha=0.05)
    for rep, qv, rej in zip(cand_reports, fdr["q_values"], fdr["rejected"]):
        rep["bh_fdr_q_value"] = qv
        rep["bh_fdr_pass"] = rej
        rep["checks"]["bh_fdr_pass"] = bool(rej)
        rep["failed_gates"] = [k for k, v in rep["checks"].items() if not v]
        rep["status"] = "VALIDATED_PASS" if len(rep["failed_gates"]) == 0 else "REJECTED_RESEARCH_ONLY"
        cdir = ROOT / "deliverables" / "candidates" / rep["genome_id"]
        (cdir / "validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"  [{rep['status']:22s}] {rep['genome_id']} {rep['timeframe']:3s} {rep['family']:20s} | "
            f"Full={rep['full_summary']['mean_annual_r']:+6.2f}R/yr Sh={rep['full_summary']['overall_sharpe_ddof1']:+5.2f} "
            f"DD={rep['full_summary']['overall_max_dd_r']:5.1f}R | "
            f"WFA={rep['nested_wfa']['stitched_oos_net_r']:+6.1f}R Val={rep['validation_2022_2023_summary']['total_net_r']:+6.1f}R "
            f"Hold={rep['holdout_2024_2026_summary']['total_net_r']:+6.1f}R | "
            f"DSR={rep['dsr_discovery']['dsr']:.3f} q={qv:.3f} Rec={rep['checks']['dual_engine_reconciled']}"
        )

    passing = [r for r in cand_reports if r["status"] == "VALIDATED_PASS"]
    # Causal 2024-2026 Current Market Regime Profile (read strictly in phase_cd alongside holdout!)
    from xau_factory.adaptive.regimes import REGIME_NAMES
    cur_profile: dict[str, Any] = {}
    if "4H" in banks:
        b4 = banks["4H"]
        hs = hold_start_map["4H"]
        de4 = disc_end_map["4H"]
    elif "4H" in htf_ref:
        bd4, de4, _, _, hs = _make_bars_and_bounds(m1_tup, htf_ref, "4H")
        b4 = build_feature_bank(bd4, fred_df=fred_df, hmm_train_end_idx=max(300, de4 // 3), htf_bars_map=htf_ref)
    else:
        b4 = None
        hs = 0
        de4 = 0
    if b4 is not None:
        rg_h = b4.regime_id[hs:]
        rg_d = b4.regime_id[:de4]
        cur_profile = {
            "timeframe": "4H",
            "holdout_bars": int(len(rg_h)),
            "discovery_regime_share_pct": {REGIME_NAMES[k]: round(float(np.mean(rg_d == k) * 100.0), 2) for k in range(8)},
            "current_2024_2026_regime_share_pct": {REGIME_NAMES[k]: round(float(np.mean(rg_h == k) * 100.0), 2) for k in range(8)},
            "holdout_mean_atr_pct": round(float(np.mean(b4.atr14[hs:] / np.maximum(b4.bars.close[hs:], 1e-9)) * 100.0), 4),
            "discovery_mean_atr_pct": round(float(np.mean(b4.atr14[:de4] / np.maximum(b4.bars.close[:de4], 1e-9)) * 100.0), 4),
        }
    (ROOT / "artifacts" / "current_market_profile.json").write_text(json.dumps(cur_profile, indent=2), encoding="utf-8")

    summary_payload = {
        "dataset_manifest": manifest,
        "combinatorial_space_size": str(comb_space),
        "cumulative_exact_backtests": total_n_trials,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "screening_recall_audit": s_audit,
        "pool_cpcv_pbo": pbo_global,
        "adaptive_comparison": adaptive_report,
        "current_market_regime_profile": cur_profile,
        "n_finalists_evaluated": len(cand_reports),
        "n_validated_pass": len(passing),
        "finalists": cand_reports,
    }
    (ROOT / "deliverables" / "validation_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"=== PHASE CD COMPLETE in {summary_payload['total_runtime_sec']:.1f}s | Exact backtests={total_n_trials:,} | VALIDATED_PASS={len(passing)}/{len(cand_reports)} ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["audit", "phase_a", "phase_b", "brain", "phase_cd", "all"], default="all")
    parser.add_argument("--tf", default=None, help="Optional single TF for phase_a")
    args = parser.parse_args()

    manifest, fred_df, m1_tup, htf_ref, first_year = _load_shared_context()
    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt = CampaignCheckpoint(ROOT / "artifacts" / "campaign_checkpoints.sqlite")
    cm = CostModel()

    if args.stage in ("audit", "all"):
        run_stage_audit(manifest, fred_df, m1_tup, htf_ref, ledger, cm)
    if args.stage in ("phase_a", "all"):
        run_stage_phase_a(manifest, fred_df, m1_tup, htf_ref, first_year, ledger, ckpt, cm, only_tf=args.tf)
    if args.stage in ("phase_b", "all"):
        run_stage_phase_b(manifest, fred_df, m1_tup, htf_ref, first_year, ledger, ckpt, cm)
    if args.stage in ("brain", "all"):
        from xau_factory.evolution.self_improving_brain import run_self_improving_brain
        run_self_improving_brain(ROOT, m1_tup, htf_ref, fred_df, first_year, ledger, ckpt, cm)
    if args.stage in ("phase_cd", "all"):
        run_stage_phase_cd(manifest, fred_df, m1_tup, htf_ref, first_year, ledger, ckpt, cm)


if __name__ == "__main__":
    main()
