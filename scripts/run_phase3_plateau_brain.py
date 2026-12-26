"""Phase 3 Multi-Asset 2D Plateau Discovery & 4-Round Self-Evolving Brain.

Strictly runs inside Discovery (<= 2021-12-31 UTC) — ZERO peeking at 2022–2026!

Stages:
  --stage discovery : 11-asset 2D plateau sweep (20 SL x 42 Exit structured families,
                      25 signal families, 2 sessions, 3 filters) using
                      `select_best_plateau_config` (Q25 > 0, pos_frac >= 0.75, >= 2/3 eras > 0).
  --stage evolve    : Round 2 Discovery-only regime forensics + causal regime-bleed masking
                      Round 3 Discovery-only genetic plateau mutation (threshold, filter, SL/TP neighbors)
                      Writes `artifacts/phase3_brain_memory.json` and
                      `deliverables/phase3/PHASE3_SELF_LEARNING_JOURNAL.md`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from dataclasses import asdict, replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.adaptive.phase3_router import (
    diagnose_regime_and_transitions_discovery,
    filter_trades_by_causal_regime_mask,
)
from xau_factory.adaptive.regimes import REGIME_NAMES
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_compact_bars,
    pack_params_array,
    run_c_fine_micro_sweep,
    run_c_single,
)
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.genome.compiler import build_feature_bank, compile_genome, compute_entry_signal
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.search.plateau_selector import (
    build_plateau_exit_grid,
    build_plateau_sl_bank,
    select_best_plateau_config,
)

DISCOVERY_FAMILIES = [
    "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
    "fft_cycle", "hurst_breakout", "fpt_drift", "entropy_breakout",
    "wasserstein_shift", "path_sig_momentum", "stat_arb_real_yield",
    "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
    "donchian_breakout", "donchian_40", "bb_reversion", "ichimoku_trend",
    "psar_trend", "stoch_rev", "pivot_bounce", "engulfing_confirm", "rsi_divergence",
]

FILTERS_MAP: dict[str, list[dict[str, Any]]] = {
    "none": [],
    "htf1d": [{"enabled": True, "kind": "htf_trend_align", "tf": "1D"}],
    "htf4h": [{"enabled": True, "kind": "htf_trend_align", "tf": "4H"}],
    "adx20": [{"enabled": True, "kind": "adx_min", "val": 20.0}],
    "ent90": [{"enabled": True, "kind": "entropy_max", "val": 0.90}],
    "bocpd": [{"enabled": True, "kind": "bocpd_stable", "val": 0.30}],
}

SWING_TFS_DEFAULT = ["1D", "12H", "8H", "6H", "4H", "2H", "1H"]
SWING_TFS_EXTRA30 = ["1D", "12H", "8H", "6H", "4H", "2H", "1H", "30m"]


def _sharpe_from_trades_daily(res: Any) -> tuple[float, float]:
    dr = res.daily_returns_fixed
    dids = res.daily_day_ids
    if len(dr) < 10:
        return 0.0, 0.25
    sd = float(np.std(dr, ddof=1))
    yrs = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 0.25) if len(dids) > 1 else 0.25
    obs = len(dr) / yrs
    sh = float(np.mean(dr) / sd * math.sqrt(obs)) if sd > 1e-12 else 0.0
    return sh, yrs


def _sharpe_from_trade_list(trades: list[Any], disc_years: float) -> tuple[float, float, float, int]:
    if len(trades) < 10:
        return 0.0, 0.0, 0.0, 0
    # Aggregate daily fixed-base (1% risk/trade) returns strictly from filtered trades
    by_day: dict[int, float] = {}
    eq = 0.0; pk = 0.0; mdd = 0.0
    yr_r: dict[int, float] = {}
    for t in sorted(trades, key=lambda x: (x.exit_ts_ns, x.entry_ts_ns)):
        d = int(t.exit_ts_ns // 86_400_000_000_000)
        by_day[d] = by_day.get(d, 0.0) + float(t.realized_r) * 0.01
        yr_r[t.exit_year] = yr_r.get(t.exit_year, 0.0) + float(t.realized_r)
        eq += float(t.realized_r)
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq
    d_keys = sorted(by_day.keys())
    if len(d_keys) < 5:
        return 0.0, eq, mdd, 0
    d_min, d_max = d_keys[0], d_keys[-1]
    n_span = max(1, d_max - d_min + 1)
    # Build dense calendar vector over active span
    vec = np.zeros(n_span, dtype=np.float64)
    for dk, dv in by_day.items():
        vec[dk - d_min] = dv
    sd = float(np.std(vec, ddof=1))
    sh = float(np.mean(vec) / sd * math.sqrt(365.25)) if sd > 1e-12 else 0.0
    # 3-era count
    all_ys = sorted(yr_r.keys())
    if len(all_ys) >= 3:
        chunks = [c for c in np.array_split(np.array(all_ys), 3) if len(c) > 0]
        era_pos = sum(1 for c in chunks if sum(yr_r[int(y)] for y in c) > 0.0)
    else:
        era_pos = 1 if eq > 0 else 0
    return sh, eq, mdd, era_pos


def run_discovery_stage(symbols: list[str]) -> None:
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt = CampaignCheckpoint(ROOT / "artifacts" / "phase3_plateau_checkpoints.sqlite")
    comb_space = compute_combinatorial_space_size()

    ex_presets, ex_groups = build_plateau_exit_grid(compact=False)
    n_exit = len(ex_presets)

    for sym in symbols:
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            continue
        tfs = SWING_TFS_EXTRA30 if sym in ("XAUUSD", "BTCUSDT", "ETHUSDT") else SWING_TFS_DEFAULT
        pending = [tf for tf in tfs if not ckpt.is_done(f"p3_plat_{sym}_{tf}")]
        if not pending:
            print(f"[SKIP cached] Plateau Discovery done for {sym}")
            continue

        t_load = time.perf_counter()
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        d_cut = DISCOVERY_END_NS + 86_400_000_000_000
        ts_all = raw["ts_ns"].to_numpy(np.int64)
        m_end = int(np.searchsorted(ts_all, d_cut, side="right"))
        b_ts = ts_all[:m_end]
        b_o = raw["open"].to_numpy(np.float64)[:m_end]
        b_h = raw["high"].to_numpy(np.float64)[:m_end]
        b_l = raw["low"].to_numpy(np.float64)[:m_end]
        b_c = raw["close"].to_numpy(np.float64)[:m_end]
        b_v = raw["volume"].to_numpy(np.float64)[:m_end]
        del raw, ts_all

        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        first_yr = int(htf_ref["1D"].year[0])
        disc_years = max(1, 2021 - first_yr + 1)
        ex_p_bound = [dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist) for ep in ex_presets]
        ex_p_arr = pack_params_array(ex_p_bound)
        sess_list = list(spec.sessions_for_sweep)[:2]
        print(f"=== [P3:PLATEAU:{sym}] {len(b_ts):,} Discovery bars ({time.perf_counter()-t_load:.1f}s) | disc_years={disc_years} ===")

        for tf in pending:
            chunk_id = f"p3_plat_{sym}_{tf}"
            tf_t0 = time.perf_counter()
            bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            if disc_end < 250:
                ckpt.mark_done(chunk_id, f"p3_plat_{sym}", 0, [])
                continue
            bank = build_feature_bank(
                bd, fred_df=fred_df, hmm_train_end_idx=max(150, disc_end // 3),
                htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs, sl_groups = build_plateau_sl_bank(bank, spec, compact=False)
            n_sl = len(sl_specs)
            filt_keys = ["none", "adx20", "ent90"] if tf in ("1D", "12H") else (["none", "htf1d", "adx20"] if tf != "30m" else ["none", "htf4h"])
            base_rate = 2.0 if tf == "1D" else (3.5 if tf in ("12H", "8H") else (5.0 if tf in ("6H", "4H") else 8.0))
            min_tr = max(25, int(base_rate * disc_years))
            min_yr = int(bd.year[0])
            use_sub_h = b_h if bd.tf_minutes > spec.base_tf_minutes else None
            use_sub_l = b_l if bd.tf_minutes > spec.base_tf_minutes else None

            tf_evals = 0
            tf_top: list[dict[str, Any]] = []
            for fam in DISCOVERY_FAMILIES:
                base_sig, ex_l, ex_s = compute_entry_signal(bank, fam, 1.2)
                cb = pack_compact_bars(bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=ex_l, sig_exit_short=ex_s)
                for sess_name in sess_list:
                    s_mask = bank.sessions.get(sess_name, bank.sessions["ALL_NON_ROLLOVER"])
                    for fkey in filt_keys:
                        fspecs = FILTERS_MAP[fkey]
                        dl = s_mask.copy()
                        ds = s_mask.copy()
                        for cf in fspecs:
                            kind = cf["kind"]
                            if kind == "htf_trend_align":
                                ht = bank.htf_trend_by_tf.get(cf["tf"], bank.feats["htf_trend_z"])
                                dl &= ht > 0
                                ds &= ht < 0
                            elif kind == "adx_min":
                                ok = np.nan_to_num(bank.raw["adx14"], nan=0.0) >= cf["val"]
                                dl &= ok
                                ds &= ok
                            elif kind == "entropy_max":
                                ok = bank.feats["perm_ent"] <= cf["val"]
                                dl &= ok
                                ds &= ok
                        sig = np.where((base_sig == 1) & dl, 1, np.where((base_sig == -1) & ds, -1, 0)).astype(np.int8)
                        sig[:120] = 0
                        if int(np.count_nonzero(sig[:disc_end])) < max(15, min_tr // 2):
                            continue
                        ns = build_next_sig_idx(sig, 0, disc_end)
                        out_s, ann_mat, _ = run_c_fine_micro_sweep(
                            cb, bd.tf_minutes, sig, sl_mat, ex_p_arr, n_exit,
                            ns, spec.cost_model, use_sub_h, use_sub_l, 0, disc_end, min_yr, 2021, True,
                        )
                        n_cfgs = n_sl * n_exit
                        tf_evals += n_cfgs
                        plat = select_best_plateau_config(
                            out_s["total_net_r"], out_s["max_dd_r"], out_s["n_trades"], ann_mat,
                            n_sl, n_exit, sl_groups, ex_groups,
                            disc_years=float(disc_years), min_trades=min_tr,
                            min_pos_frac=0.75, min_era_pos=2,
                        )
                        if plat is None:
                            continue
                        sl_mod, sl_par, sl_lb = sl_specs[plat["si"]]
                        ep = ex_presets[plat["ei"]]
                        g = StrategyGenome(
                            entry_model={"family": fam, "threshold": 1.2},
                            math_features={},
                            long_conditions={"enabled": bool(ep.params.allow_long)},
                            short_conditions={"enabled": bool(ep.params.allow_short)},
                            market_regime={"enabled": False},
                            timeframe={"entry_tf": tf, "regime_tf": "1D" if tf in ("12H", "8H", "6H") else "4H", "risk_tf": tf},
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
                            position_management={"order_type": ep.params.order_type, "order_offset_atr": ep.params.order_offset_atr, "cooldown_bars": ep.params.cooldown_bars},
                            risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": spec.leverage, "min_sl_dist": spec.min_sl_dist, "symbol": sym},
                            adaptation_model={"enabled": False},
                        ).finalize()
                        gid = f"{sym}_{g.genome_id}"
                        tf_top.append({
                            "genome_id": gid, "timeframe": tf, "family": fam,
                            "score": round(plat["plateau_score"], 4),
                            "total_net_r": round(plat["center_net_r"], 3),
                            "mean_annual_r": round(plat["center_ann_r"], 3),
                            "sharpe": 0.0, "max_dd_r": round(plat["center_mdd_r"], 3),
                            "years_ge_30r": 0, "n_trades": plat["center_trades"],
                            "genome": g.canonical_dict(),
                            "metrics": {
                                "symbol": sym, "asset_class": spec.asset_class, "is_scalp": False,
                                "sl_model": sl_mod, "sl_param": sl_par, "exit_preset": ep.name,
                                "session": sess_name, "filter": fkey, "disc_years": disc_years,
                                "plateau_median_ann_r": plat["plateau_median_ann_r"],
                                "plateau_q25_ann_r": plat["plateau_q25_ann_r"],
                                "plateau_pos_frac": plat["plateau_pos_frac"],
                                "era_pos_count": plat["era_pos_count"],
                                "min_era_r": plat["min_era_r"],
                                "yrs_pos": plat["yrs_pos"],
                            },
                        })
                del cb

            tf_top.sort(key=lambda r: r["score"], reverse=True)
            seen_g: set[str] = set()
            kept = []
            for r in tf_top:
                if r["genome_id"] not in seen_g:
                    seen_g.add(r["genome_id"])
                    kept.append(r)
                if len(kept) >= 20:
                    break
            dt = time.perf_counter() - tf_t0
            ckpt.mark_done(chunk_id, f"p3_plat_{sym}", tf_evals, kept)
            ledger.record_trial_batch(
                "project_xau_phase3_plateau", f"plateau_{sym}", tf, comb_space,
                len(kept), tf_evals, dt, {"symbol": sym, "n_sl": n_sl, "n_exit": n_exit, "plateaus_found": len(kept)},
            )
            bs = f"{kept[0]['family']} {kept[0]['mean_annual_r']:+.2f}R/yr q25={kept[0]['metrics']['plateau_q25_ann_r']:+.2f} frac={kept[0]['metrics']['plateau_pos_frac']:.2f} eras={kept[0]['metrics']['era_pos_count']}/3" if kept else "NO_PLATEAU"
            print(f"  [{sym:7s} {tf:3s}] {tf_evals:,} bt in {dt:.1f}s ({tf_evals/max(dt,1e-9):,.0f} bt/s) | {bs}")
            del bd, bank, sl_mat
            gc.collect()
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref
        gc.collect()


def run_evolve_stage() -> None:
    t0 = time.perf_counter()
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt_plat = CampaignCheckpoint(ROOT / "artifacts" / "phase3_plateau_checkpoints.sqlite")
    ckpt_scalp = CampaignCheckpoint(ROOT / "artifacts" / "phase3_scalp_checkpoints.sqlite")
    comb_space = compute_combinatorial_space_size()

    # Gather top plateau candidates per asset (plus any surviving scalp candidates!)
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for ck, tag in ((ckpt_plat, "swing"), (ckpt_scalp, "scalp")):
        for r in ck.top_candidates(limit=1500):
            sym = r.get("metrics", {}).get("symbol") or r["genome"].get("risk_management", {}).get("symbol")
            if sym in ASSET_SPECS:
                rr = dict(r)
                rr["source_pool"] = tag
                by_sym.setdefault(sym, []).append(rr)

    survivors: list[dict[str, Any]] = []
    agg_regime_stats: dict[str, dict[str, Any]] = {}
    agg_family_regime: dict[str, dict[str, list[float]]] = {}
    post_event_totals: dict[str, list[float]] = {
        "after_liquidity_shock": [],
        "after_high_vol": [],
        "after_regime_transition": [],
        "after_2plus_losses": [],
    }
    mutations_tested = 0
    mutations_promoted = 0
    masks_applied = 0

    for sym in ALL_SYMBOLS:
        spec = ASSET_SPECS[sym]
        rows = sorted(by_sym.get(sym, []), key=lambda x: x["score"], reverse=True)
        if not rows or not spec.data_path.exists():
            continue
        # Deduplicate by (timeframe, family) keeping top 8 per asset
        seen_ak: set[tuple[str, str]] = set()
        picked = []
        for r in rows:
            ak = (r["timeframe"], r["family"])
            if ak in seen_ak:
                continue
            seen_ak.add(ak)
            picked.append(r)
            if len(picked) >= 8:
                break

        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        d_cut = DISCOVERY_END_NS + 86_400_000_000_000
        ts_all = raw["ts_ns"].to_numpy(np.int64)
        m_end = int(np.searchsorted(ts_all, d_cut, side="right"))
        b_ts = ts_all[:m_end]
        b_o = raw["open"].to_numpy(np.float64)[:m_end]
        b_h = raw["high"].to_numpy(np.float64)[:m_end]
        b_l = raw["low"].to_numpy(np.float64)[:m_end]
        b_c = raw["close"].to_numpy(np.float64)[:m_end]
        b_v = raw["volume"].to_numpy(np.float64)[:m_end]
        del raw, ts_all

        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        banks_cache: dict[str, Any] = {}
        cm15 = type(spec.cost_model)(**{**asdict(spec.cost_model), "cost_multiplier": 1.5})

        for r in picked:
            tf = r["timeframe"]
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                # Cap ultra-scalp bar buffer matching run_phase3_scalp_sweep.py
                if r["source_pool"] == "scalp" and d_e > 900_000:
                    st_i = d_e - 900_000
                    bd = bd.slice_mask(np.arange(len(bd)) >= st_i)
                    d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                banks_cache[tf] = (
                    build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3), htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist),
                    d_e,
                )
            bank, d_e = banks_cache[tf]
            g = StrategyGenome.from_dict(r["genome"]).finalize()
            g.risk_management["leverage"] = spec.leverage
            g.risk_management["min_sl_dist"] = spec.min_sl_dist
            sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
            sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None

            # Round 2: Discovery base + cost_1.5x + early/late split consistency
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            res_d = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, d_e, record_trades=True)
            if res_d.total_net_r <= 0.0 or res_d.n_trades < 20:
                continue
            res_c15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, sub_h, sub_l, 0, d_e, record_trades=False)
            if res_c15.total_net_r <= 0.0:
                continue

            sh_base, disc_yrs_eff = _sharpe_from_trades_daily(res_d)
            mid_yr = 2019 if sym in ("BTCUSDT", "ETHUSDT") else 2015
            early_r = sum(t.realized_r for t in res_d.trades if t.exit_year <= mid_yr)
            late_r = sum(t.realized_r for t in res_d.trades if t.exit_year > mid_yr)
            if early_r <= 0.0 or late_r <= 0.0:
                continue

            # Regime diagnostics (Discovery only!)
            diag = diagnose_regime_and_transitions_discovery(res_d.trades, disc_end_year=2021)
            fam = g.entry_model["family"]
            agg_family_regime.setdefault(fam, {})
            for rname, rs in diag["regime_stats"].items():
                if rs["n"] > 0:
                    prev = agg_regime_stats.setdefault(rname, {"n": 0, "net_r": 0.0})
                    prev["n"] += rs["n"]
                    prev["net_r"] += rs["net_r"]
                    agg_family_regime[fam].setdefault(rname, []).append(rs["mean_r"])
            for pek, pev in diag["post_event"].items():
                if pev["n"] > 0:
                    post_event_totals[pek].append(pev["mean_r"])

            # Round 3: Discovery-only Genetic Plateau Mutation (threshold & filter variations)
            best_g = g
            best_res = res_d
            best_c15 = res_c15
            best_sh = sh_base
            if r["source_pool"] == "swing":
                base_thr = float(g.entry_model.get("threshold", 1.2))
                cands_g: list[StrategyGenome] = []
                for thr in (0.9, 1.2, 1.5, 1.8):
                    if abs(thr - base_thr) < 1e-6:
                        continue
                    gc_d = copy.deepcopy(g.canonical_dict())
                    gc_d["entry_model"]["threshold"] = thr
                    cands_g.append(StrategyGenome.from_dict(gc_d).finalize())
                for fk, fsp in FILTERS_MAP.items():
                    if fk == "htf4h" and tf in ("1D", "12H"):
                        continue
                    gc_d = copy.deepcopy(g.canonical_dict())
                    gc_d["confirmation_filters"] = copy.deepcopy(fsp)
                    cands_g.append(StrategyGenome.from_dict(gc_d).finalize())
                for cand_g in cands_g:
                    mutations_tested += 1
                    cs, csl, cel, ces, creg, cp = compile_genome(cand_g, bank)
                    cr = run_c_single(bank.bars, cs, csl, cel, ces, bank.atr14, creg, spec.cost_model, cp, sub_h, sub_l, 0, d_e, record_trades=True)
                    if cr.n_trades < max(20, int(0.75 * res_d.n_trades)) or cr.total_net_r <= 0.0:
                        continue
                    er_c = sum(t.realized_r for t in cr.trades if t.exit_year <= mid_yr)
                    lr_c = sum(t.realized_r for t in cr.trades if t.exit_year > mid_yr)
                    if er_c <= 0.0 or lr_c <= 0.0:
                        continue
                    sh_c, _ = _sharpe_from_trades_daily(cr)
                    if sh_c > best_sh + 0.05:
                        cc15 = run_c_single(bank.bars, cs, csl, cel, ces, bank.atr14, creg, cm15, cp, sub_h, sub_l, 0, d_e, record_trades=False)
                        if cc15.total_net_r > 0.0:
                            best_g, best_res, best_c15, best_sh = cand_g, cr, cc15, sh_c
                            mutations_promoted += 1

            # Test causal regime-bleed masking strictly inside Discovery
            diag_best = diagnose_regime_and_transitions_discovery(best_res.trades, disc_end_year=2021)
            dis_regs = diag_best["disabled_regimes"]
            final_mask: list[int] = []
            if dis_regs:
                sh_unm, eq_unm, _, era_unm = _sharpe_from_trade_list(best_res.trades, disc_yrs_eff)
                filt_tr = filter_trades_by_causal_regime_mask(best_res.trades, dis_regs)
                sh_msk, eq_msk, _, era_msk = _sharpe_from_trade_list(filt_tr, disc_yrs_eff)
                if len(filt_tr) >= max(20, int(0.60 * len(best_res.trades))) and sh_msk > sh_unm + 0.05 and era_msk >= era_unm:
                    final_mask = dis_regs
                    masks_applied += 1

            shrink = min(1.0, math.sqrt(disc_yrs_eff / 10.0))
            survivors.append({
                "sleeve_id": f"{sym}_{best_g.genome_id}",
                "symbol": sym,
                "asset_class": spec.asset_class,
                "timeframe": tf,
                "source_pool": r["source_pool"],
                "family": best_g.entry_model["family"],
                "disc_sharpe": round(best_sh, 4),
                "disc_score": round(best_sh * shrink * (1.0 if best_res.max_dd_r <= 25.0 else 0.75), 4),
                "disc_years_eff": round(disc_yrs_eff, 2),
                "disc_net_r": round(best_res.total_net_r, 2),
                "disc_early_r": round(sum(t.realized_r for t in best_res.trades if t.exit_year <= mid_yr), 2),
                "disc_late_r": round(sum(t.realized_r for t in best_res.trades if t.exit_year > mid_yr), 2),
                "disc_cost15_r": round(best_c15.total_net_r, 2),
                "disc_max_dd_r": round(best_res.max_dd_r, 2),
                "disc_n_trades": int(best_res.n_trades),
                "disabled_regimes": final_mask,
                "plateau_meta": r.get("metrics", {}),
                "genome": best_g.canonical_dict(),
            })
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref, banks_cache
        gc.collect()

    ledger.record_trial_batch(
        "project_xau_phase3_evolution", "genetic_plateau_evolve", "MULTI", comb_space,
        len(survivors), mutations_tested, time.perf_counter() - t0,
        {"mutations_promoted": mutations_promoted, "masks_applied": masks_applied},
    )
    survivors.sort(key=lambda x: x["disc_score"], reverse=True)

    # Compute mean family x regime heatmap matrix
    fam_reg_mean: dict[str, dict[str, float]] = {}
    for fam, rm in agg_family_regime.items():
        fam_reg_mean[fam] = {rn: round(float(np.mean(vs)), 4) for rn, vs in rm.items() if vs}

    post_summary = {
        k: {"n_sleeves": len(v), "mean_next_trade_r": round(float(np.mean(v)), 4) if v else 0.0}
        for k, v in post_event_totals.items()
    }
    brain_mem = {
        "n_survivors": len(survivors),
        "mutations_tested": mutations_tested,
        "mutations_promoted": mutations_promoted,
        "regime_masks_applied": masks_applied,
        "aggregate_regime_stats": {
            k: {"n": v["n"], "net_r": round(v["net_r"], 2), "mean_r": round(v["net_r"] / max(v["n"], 1), 4)}
            for k, v in sorted(agg_regime_stats.items())
        },
        "family_regime_mean_r": fam_reg_mean,
        "post_event_transitions": post_summary,
        "survivors": survivors,
    }
    mem_path = ROOT / "artifacts" / "phase3_brain_memory.json"
    mem_path.write_text(json.dumps(brain_mem, indent=2), encoding="utf-8")

    # Write Self-Learning Journal
    j_dir = ROOT / "deliverables" / "phase3"
    j_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PROJECT XAU Phase 3 — Kendi Kendini Eğiten Beyin Günlüğü (Discovery `<= 2021-12-31`)",
        "",
        f"- Toplam plato & çoklu-dönem filtresinden geçen aday: **{len(survivors)}**",
        f"- Genetik mutasyon testi: **{mutations_tested}** | Terfi edilen: **{mutations_promoted}**",
        f"- Nedensel rejim-kanama maskesi uygulanan sleeve: **{masks_applied}**",
        "",
        "## 1. Keşif (Discovery) Rejim Bazlı Ortalama İşlem Performansı",
        "| Rejim | İşlem Sayısı | Toplam Net R | Ort. R/İşlem |",
        "| --- | ---: | ---: | ---: |",
    ]
    for rn, st in brain_mem["aggregate_regime_stats"].items():
        lines.append(f"| `{rn}` | {st['n']} | {st['net_r']:+.2f}R | {st['mean_r']:+.4f}R |")
    lines += [
        "",
        "## 2. Olay Sonrası Piyasa Geçiş Dinamikleri (Post-Event Transitions)",
        "| Önceki Olay / Durum | Sleeve Örneklemi | Sonraki İşlem Ort. R |",
        "| --- | ---: | ---: |",
    ]
    for pk, pv in post_summary.items():
        lines.append(f"| `{pk}` | {pv['n_sleeves']} | {pv['mean_next_trade_r']:+.4f}R |")
    lines += [
        "",
        "## 3. En Güçlü Discovery Plato Adayları (İlk 20)",
        "| Sleeve | Sınıf | TF | Havuz | Disc Sh | Disc R | Erken R | Geç R | Cost 1.5× R | Disabled Regimes |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for sv in survivors[:20]:
        dm = ",".join(REGIME_NAMES[i] for i in sv["disabled_regimes"]) if sv["disabled_regimes"] else "NONE"
        lines.append(
            f"| `{sv['sleeve_id']}` | {sv['asset_class']} | {sv['timeframe']} | {sv['source_pool']} | "
            f"{sv['disc_sharpe']:+.2f} | {sv['disc_net_r']:+.1f} | {sv['disc_early_r']:+.1f} | {sv['disc_late_r']:+.1f} | "
            f"{sv['disc_cost15_r']:+.1f} | `{dm}` |"
        )
    (j_dir / "PHASE3_SELF_LEARNING_JOURNAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"=== EVOLVE COMPLETE in {time.perf_counter()-t0:.1f}s | survivors={len(survivors)} | mut={mutations_promoted}/{mutations_tested} | masks={masks_applied} ===")
    for sv in survivors[:12]:
        print(f"  {sv['sleeve_id']:26s} | {sv['asset_class']:8s} {sv['timeframe']:3s} {sv['family']:18s} | Sh={sv['disc_sharpe']:+.2f} R={sv['disc_net_r']:+6.1f} early={sv['disc_early_r']:+5.1f} late={sv['disc_late_r']:+5.1f} mask={sv['disabled_regimes']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["discovery", "evolve", "all"], default="all")
    parser.add_argument("--assets", default="ALL")
    args = parser.parse_args()
    syms = list(ALL_SYMBOLS) if args.assets.upper() == "ALL" else [s.strip().upper() for s in args.assets.split(",") if s.strip()]
    if args.stage in ("discovery", "all"):
        run_discovery_stage(syms)
    if args.stage in ("evolve", "all"):
        run_evolve_stage()


if __name__ == "__main__":
    main()
