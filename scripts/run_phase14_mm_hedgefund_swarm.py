"""Phase 14 — Institutional Market-Maker & Hedge-Fund Alpha Swarm Discovery & Virgin OOS.

Strictly Discovery-only (<= 2021-12-31 UTC) sweep across real `BTCUSDT` (15m),
`ETHUSDT` (15m), and `XAUUSD` (M1) on timeframes `("1H", "2H", "4H", "6H", "8H", "12H")`
× 6 Phase 14 institutional MM/HF families × thresholds `(0.75, 1.0, 1.25)` × 20 SL configs
× 50 Exit configs (`build_fine_exit_grid`) = `324,000` trials.

100% of trials are logged into `artifacts/research_ledger.sqlite` under
`campaign_id="project_xau_phase14_mm_hedgefund_swarm"`.

Strict 6-gate Discovery funnel (no relaxed filters, zero cherry-picking):
  1) n_trades >= 25 (12H) or >= 40 (1H..8H)
  2) Discovery Sharpe >= default_min_sharpe_for_symbol(sym)
  3) 3x3 same-group plateau pos_frac >= 0.80 & positive neighbor mean
  4) Discovery 1.5x AND 2.0x cost stress positive
  5) Exact 50-digit Decimal vs C AVX-512 parity |diff| < 1e-6
  6) Discovery max |corr| < 0.35 vs the 79 Phase 8 sleeves

Then runs one-shot virgin OOS evaluation (2022-2023 & 2024-2026) and exports up to
top 12 locked survivors honestly to `deliverables/phase14/virgin_sleeves/`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colab.project_xau_gpu_factory import default_min_sharpe_for_symbol
from scripts.run_phase11_alpha_discovery_validation import _load_79_exact_decimal_sleeves
from scripts.run_phase12_real_data_discovery_and_validation import (
    _build_p12_sl_bank,
    _save_exact_trades_csv,
    _select_3x3_plateau_candidate,
    _split_trade_r,
)
from scripts.run_phase6_gpu_ingest_and_fx_sweep import build_fine_exit_grid
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_compact_bars,
    pack_params_array,
    run_c_fine_micro_sweep,
    run_c_single,
)
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.exits.stop_loss import compute_sl_distance
from xau_factory.features.phase14_institutional_mm_alphas import (
    PHASE14_MM_FAMILIES,
    compute_institutional_mm_features,
    compute_phase14_mm_alpha,
)
from xau_factory.genome.compiler import build_feature_bank
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size

OUT_DIR = ROOT / "deliverables" / "phase14"
VIRGIN_DIR = OUT_DIR / "virgin_sleeves"
LEDGER_PATH = ROOT / "artifacts" / "research_ledger.sqlite"
CAMPAIGN_ID = "project_xau_phase14_mm_hedgefund_swarm"
NS_PER_DAY = 86_400_000_000_000
TARGET_SYMS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "XAUUSD")
TARGET_TFS: tuple[str, ...] = ("1H", "2H", "4H", "6H", "8H", "12H")
THRESHOLDS: tuple[float, ...] = (0.75, 1.0, 1.25)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VIRGIN_DIR.mkdir(parents=True, exist_ok=True)

    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    p8_daily_1x, _, _, _, _, _ = _load_79_exact_decimal_sleeves()
    ledger = ResearchLedger(LEDGER_PATH)
    ex_presets, ex_groups = build_fine_exit_grid()
    n_exit = len(ex_presets)
    comb_space = compute_combinatorial_space_size()

    target_syms = [s for s in TARGET_SYMS if ASSET_SPECS[s].data_path.exists()]
    disc_cut_did = int(pd.Timestamp("2021-12-31", tz="UTC").value // NS_PER_DAY)
    val_end_did = int(pd.Timestamp("2023-12-31", tz="UTC").value // NS_PER_DAY)
    d_cut_ns = DISCOVERY_END_NS + 86_400_000_000_000

    total_evals = 0
    stage_counts: dict[str, int] = {
        "total_evals": 0,
        "plateau_candidates": 0,
        "cost_15x_20x_passed": 0,
        "exact_parity_passed": 0,
        "corr_passed": 0,
        "exported_survivors": 0,
    }
    raw_survivors: list[dict[str, Any]] = []
    cached_assets: dict[str, dict[str, np.ndarray]] = {}
    per_symbol_summary: dict[str, dict[str, Any]] = {}
    per_family_summary: dict[str, dict[str, Any]] = {
        fam: {
            "evals": 0,
            "plateau_candidates": 0,
            "cost_15x_20x_passed": 0,
            "exact_parity_passed": 0,
            "corr_passed": 0,
            "avg_disc_signals": 0.0,
            "_sig_counts": [],
        }
        for fam in PHASE14_MM_FAMILIES
    }

    for sym in target_syms:
        spec = ASSET_SPECS[sym]
        sym_t0 = time.perf_counter()
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        ts_all = raw["ts_ns"].to_numpy(np.int64)
        o_all = raw["open"].to_numpy(np.float64)
        h_all = raw["high"].to_numpy(np.float64)
        l_all = raw["low"].to_numpy(np.float64)
        c_all = raw["close"].to_numpy(np.float64)
        v_all = raw["volume"].to_numpy(np.float64)
        del raw

        m_end = int(np.searchsorted(ts_all, d_cut_ns, side="right"))
        b_ts, b_o, b_h, b_l, b_c, b_v = (
            ts_all[:m_end], o_all[:m_end], h_all[:m_end], l_all[:m_end], c_all[:m_end], v_all[:m_end]
        )
        htf_ref_disc = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        first_yr = int(htf_ref_disc["1D"].year[0])
        disc_years = max(1, 2021 - first_yr + 1)
        min_sh = default_min_sharpe_for_symbol(sym)
        ex_p_bound = [dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist) for ep in ex_presets]
        ex_p_arr = pack_params_array(ex_p_bound)

        cached_assets[sym] = {"ts": ts_all, "o": o_all, "h": h_all, "l": l_all, "c": c_all, "v": v_all}
        sym_evals = sym_plat = sym_cost = sym_par = sym_corr = 0
        print(f"=== [P14:MM_SWARM:{sym}] {len(b_ts):,} Discovery bars ({first_yr}-2021, {disc_years}y) | min_sh={min_sh:.2f} ===", flush=True)

        for tf in TARGET_TFS:
            tf_t0 = time.perf_counter()
            bd = htf_ref_disc[tf] if tf in htf_ref_disc else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            if disc_end < 260:
                print(f"    [{sym} {tf:3s}] SKIP disc_end={disc_end} < 260", flush=True)
                continue

            # Precompute institutional MM/HF features ONCE per (symbol, tf)
            cached_feats = compute_institutional_mm_features(bd)
            bank = build_feature_bank(
                bd,
                fred_df=fred_df,
                hmm_train_end_idx=max(120, disc_end // 3),
                htf_bars_map=htf_ref_disc,
                fast_intraday=(tf == "1H"),
                min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs, sl_groups = _build_p12_sl_bank(bank, spec)
            n_sl = len(sl_specs)
            min_tr = 25 if tf == "12H" else 40
            min_yr = int(bd.year[0])
            use_sub_h = b_h if bd.tf_minutes > spec.base_tf_minutes else None
            use_sub_l = b_l if bd.tf_minutes > spec.base_tf_minutes else None
            s_mask = bank.sessions.get("ALL_NON_ROLLOVER", np.ones(len(bd), dtype=bool))
            z_exit = np.zeros(len(bd), dtype=np.int8)
            cb = pack_compact_bars(bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=z_exit, sig_exit_short=z_exit)

            tf_evals = 0
            for fam in PHASE14_MM_FAMILIES:
                best_cand: dict[str, Any] | None = None
                for thresh in THRESHOLDS:
                    base_sig = compute_phase14_mm_alpha(bd, fam, threshold=thresh, cached_feats=cached_feats)
                    sig = np.where(s_mask, base_sig, 0).astype(np.int8)
                    sig[:120] = 0
                    n_sig = int(np.count_nonzero(sig[:disc_end]))
                    per_family_summary[fam]["_sig_counts"].append(n_sig)

                    ns = build_next_sig_idx(sig, 0, disc_end)
                    out_s, ann_mat, _ = run_c_fine_micro_sweep(
                        cb, bd.tf_minutes, sig, sl_mat, ex_p_arr, n_exit,
                        ns, spec.cost_model, use_sub_h, use_sub_l, 0, disc_end, min_yr, 2021, True,
                    )
                    n_cfgs = n_sl * n_exit
                    tf_evals += n_cfgs
                    sym_evals += n_cfgs
                    total_evals += n_cfgs
                    per_family_summary[fam]["evals"] += n_cfgs

                    if n_sig < max(12, min_tr // 2):
                        continue

                    plat = _select_3x3_plateau_candidate(
                        out_s["total_net_r"], out_s["max_dd_r"], out_s["n_trades"], ann_mat,
                        n_sl, n_exit, sl_groups, ex_groups,
                        disc_years=float(disc_years), min_trades=min_tr, min_sharpe=min_sh,
                        min_pos_frac=0.80,
                    )
                    if plat is not None and (best_cand is None or plat["plateau_score"] > best_cand["plateau_score"]):
                        best_cand = {
                            **plat,
                            "symbol": sym,
                            "asset_class": spec.asset_class,
                            "timeframe": tf,
                            "family": fam,
                            "threshold": float(thresh),
                            "sl_spec": sl_specs[plat["si"]],
                            "exit_preset": ex_presets[plat["ei"]],
                        }

                if best_cand is None:
                    continue
                sym_plat += 1
                stage_counts["plateau_candidates"] += 1
                per_family_summary[fam]["plateau_candidates"] += 1

                sl_mod, sl_par, sl_lb = best_cand["sl_spec"]
                ep = best_cand["exit_preset"]
                ep_p = dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist)
                base_sig = compute_phase14_mm_alpha(bd, fam, threshold=best_cand["threshold"], cached_feats=cached_feats)
                sig = np.where(s_mask, base_sig, 0).astype(np.int8)
                sig[:120] = 0
                sl_dist = compute_sl_distance(
                    bank.bars, sl_mod, sl_par,
                    atr_cache=bank.atr_cache, regime_id=bank.regime_id,
                    lookback=sl_lb, min_sl=spec.min_sl_dist,
                )

                cm15 = dc_replace(spec.cost_model, cost_multiplier=1.5)
                cm20 = dc_replace(spec.cost_model, cost_multiplier=2.0)
                c_1x = run_c_single(bd, sig, sl_dist, z_exit, z_exit, bank.atr14, bank.regime_id, spec.cost_model, ep_p, use_sub_h, use_sub_l, 0, disc_end, record_trades=False)
                c_15 = run_c_single(bd, sig, sl_dist, z_exit, z_exit, bank.atr14, bank.regime_id, cm15, ep_p, use_sub_h, use_sub_l, 0, disc_end, record_trades=False)
                c_20 = run_c_single(bd, sig, sl_dist, z_exit, z_exit, bank.atr14, bank.regime_id, cm20, ep_p, use_sub_h, use_sub_l, 0, disc_end, record_trades=False)
                if c_15.total_net_r <= 0.0 or c_20.total_net_r <= 0.0:
                    continue
                sym_cost += 1
                stage_counts["cost_15x_20x_passed"] += 1
                per_family_summary[fam]["cost_15x_20x_passed"] += 1

                ex_disc = run_exact_decimal_backtest(
                    bd, sig, sl_dist, z_exit, z_exit, bank.atr14, bank.regime_id,
                    spec.cost_model, ep_p, use_sub_h, use_sub_l, 0, disc_end, record_trades=False,
                )
                parity_diff = abs(float(ex_disc.total_net_r) - float(c_1x.total_net_r))
                if parity_diff >= 1e-6:
                    print(f"  [PARITY FAIL] {sym} {tf} {fam}: diff={parity_diff:.2e}", flush=True)
                    continue
                sym_par += 1
                stage_counts["exact_parity_passed"] += 1
                per_family_summary[fam]["exact_parity_passed"] += 1

                max_corr_p8 = 0.0
                if len(ex_disc.daily_day_ids) >= 20 and not p8_daily_1x.empty:
                    ser_cand = pd.Series(ex_disc.daily_returns_fixed, index=ex_disc.daily_day_ids.astype(np.int64)).groupby(level=0).sum()
                    p8_disc = p8_daily_1x.loc[p8_daily_1x.index <= disc_cut_did]
                    common_idx = ser_cand.index.intersection(p8_disc.index)
                    if len(common_idx) >= 60:
                        sc = ser_cand.reindex(common_idx).fillna(0.0).to_numpy(np.float64)
                        sc_sd = float(np.std(sc, ddof=1))
                        if sc_sd > 1e-12:
                            for col in p8_disc.columns:
                                pc = p8_disc[col].reindex(common_idx).fillna(0.0).to_numpy(np.float64)
                                pc_sd = float(np.std(pc, ddof=1))
                                if pc_sd <= 1e-12:
                                    continue
                                rc = abs(float(np.corrcoef(sc, pc)[0, 1]))
                                if math.isfinite(rc) and rc > max_corr_p8:
                                    max_corr_p8 = rc
                if max_corr_p8 >= 0.35:
                    continue
                sym_corr += 1
                stage_counts["corr_passed"] += 1
                per_family_summary[fam]["corr_passed"] += 1

                best_cand["disc_net_r_1x"] = round(float(ex_disc.total_net_r), 4)
                best_cand["disc_net_r_15x"] = round(float(c_15.total_net_r), 4)
                best_cand["disc_net_r_20x"] = round(float(c_20.total_net_r), 4)
                best_cand["parity_diff_r"] = float(parity_diff)
                best_cand["disc_max_corr_vs_p8"] = round(max_corr_p8, 4)
                raw_survivors.append(best_cand)

            ledger.record_trial_batch(
                campaign_id=CAMPAIGN_ID,
                phase="phase14_mm_hedgefund_swarm",
                timeframe=f"{sym}:{tf}",
                combinatorial_space=str(comb_space),
                unique_genomes=len(PHASE14_MM_FAMILIES) * len(THRESHOLDS),
                exact_backtests=tf_evals,
                runtime_sec=round(time.perf_counter() - tf_t0, 3),
                metadata={
                    "symbol": sym,
                    "tf": tf,
                    "n_sl": n_sl,
                    "n_exit": n_exit,
                    "thresholds": list(THRESHOLDS),
                    "families": list(PHASE14_MM_FAMILIES),
                },
            )
            print(f"    [{sym} {tf:3s}] evals={tf_evals:,} | bars={disc_end:,} | {time.perf_counter()-tf_t0:.1f}s", flush=True)

        per_symbol_summary[sym] = {
            "evals": sym_evals,
            "plateau_candidates": sym_plat,
            "cost_15x_20x_passed": sym_cost,
            "exact_parity_passed": sym_par,
            "corr_passed": sym_corr,
            "elapsed_sec": round(time.perf_counter() - sym_t0, 2),
        }
        print(f"  [{sym}] evals={sym_evals:,} | plat={sym_plat} | cost={sym_cost} | parity={sym_par} | corr_ok={sym_corr}", flush=True)

    for fam, fd in per_family_summary.items():
        sc = fd.pop("_sig_counts")
        fd["avg_disc_signals"] = round(float(np.mean(sc)), 1) if sc else 0.0

    stage_counts["total_evals"] = total_evals
    raw_survivors.sort(key=lambda r: float(r["plateau_score"]), reverse=True)
    locked = raw_survivors[:12]

    evaluated: list[dict[str, Any]] = []
    exported_ids: list[str] = []
    full_cache: dict[tuple[str, str], tuple[Any, Any, dict[str, np.ndarray], np.ndarray, np.ndarray]] = {}
    htf_full_cache: dict[str, dict[str, Any]] = {}

    print(f"\n=== [P14 ONE-SHOT VIRGIN OOS] Evaluating {len(locked)} locked MM/HF Discovery survivors ===", flush=True)
    for cand in locked:
        sym = cand["symbol"]
        tf = cand["timeframe"]
        fam = cand["family"]
        thresh = cand["threshold"]
        sl_mod, sl_par, sl_lb = cand["sl_spec"]
        ep = cand["exit_preset"]
        spec = ASSET_SPECS[sym]
        ca = cached_assets[sym]

        if sym not in htf_full_cache:
            htf_full_cache[sym] = {
                t: resample_from_m1(ca["ts"], ca["o"], ca["h"], ca["l"], ca["c"], ca["v"], t)
                for t in ("4H", "1D")
            }
        htf_full = htf_full_cache[sym]

        if (sym, tf) not in full_cache:
            bd_full = htf_full[tf] if tf in htf_full else resample_from_m1(ca["ts"], ca["o"], ca["h"], ca["l"], ca["c"], ca["v"], tf)
            disc_end_full = int(np.searchsorted(bd_full.open_ts_ns, DISCOVERY_END_NS, side="right"))
            bank_full = build_feature_bank(
                bd_full,
                fred_df=fred_df,
                hmm_train_end_idx=max(120, disc_end_full // 3),
                htf_bars_map=htf_full,
                fast_intraday=(tf == "1H"),
                min_sl_dist=spec.min_sl_dist,
            )
            feats_full = compute_institutional_mm_features(bd_full)
            s_mask_full = bank_full.sessions.get("ALL_NON_ROLLOVER", np.ones(len(bd_full), dtype=bool))
            z_exit_full = np.zeros(len(bd_full), dtype=np.int8)
            full_cache[(sym, tf)] = (bd_full, bank_full, feats_full, s_mask_full, z_exit_full)

        bd_full, bank_full, feats_full, s_mask_full, z_exit_full = full_cache[(sym, tf)]
        base_sig = compute_phase14_mm_alpha(bd_full, fam, threshold=thresh, cached_feats=feats_full)
        sig_full = np.where(s_mask_full, base_sig, 0).astype(np.int8)
        sig_full[:120] = 0

        sl_full = compute_sl_distance(
            bank_full.bars, sl_mod, sl_par,
            atr_cache=bank_full.atr_cache, regime_id=bank_full.regime_id,
            lookback=sl_lb, min_sl=spec.min_sl_dist,
        )
        ep_p = dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist)
        use_sub_h_full = ca["h"] if bd_full.tf_minutes > spec.base_tf_minutes else None
        use_sub_l_full = ca["l"] if bd_full.tf_minutes > spec.base_tf_minutes else None

        res_full = run_exact_decimal_backtest(
            bd_full, sig_full, sl_full, z_exit_full, z_exit_full, bank_full.atr14, bank_full.regime_id,
            spec.cost_model, ep_p, use_sub_h_full, use_sub_l_full, 0, len(bd_full), record_trades=True,
        )
        splits = _split_trade_r(res_full.trades, disc_cut_did, val_end_did)

        genome = StrategyGenome(
            entry_model={"family": fam, "threshold": float(thresh)},
            math_features={},
            long_conditions={"enabled": bool(ep_p.allow_long)},
            short_conditions={"enabled": bool(ep_p.allow_short)},
            market_regime={"enabled": False},
            timeframe={"entry_tf": tf, "regime_tf": "1D" if tf in ("12H", "8H", "6H") else "4H", "risk_tf": tf},
            session_filter={"session": "ALL_NON_ROLLOVER"},
            confirmation_filters=[],
            stop_loss_model={"model": sl_mod, "param": float(sl_par), "lookback": int(sl_lb)},
            take_profit_model={"enabled": bool(ep_p.tp_r > 0), "tp_r": float(ep_p.tp_r)},
            exit_model={
                "be_enabled": bool(ep_p.be_trigger_r > 0), "be_trigger_r": float(ep_p.be_trigger_r), "be_offset_r": float(ep_p.be_offset_r),
                "trail_enabled": bool(ep_p.trail_mult > 0), "trail_mult": float(ep_p.trail_mult), "trail_start_r": float(ep_p.trail_start_r),
                "partial_enabled": bool(ep_p.partial_tp_r > 0), "partial_tp_r": float(ep_p.partial_tp_r), "partial_tp_frac": float(ep_p.partial_tp_frac), "be_on_partial": bool(ep_p.be_on_partial),
                "time_enabled": bool(ep_p.max_hold_bars > 0), "max_hold_bars": int(ep_p.max_hold_bars),
                "use_signal_exit": 0,
                "use_regime_exit": 0,
            },
            position_management={"order_type": int(ep_p.order_type), "order_offset_atr": float(ep_p.order_offset_atr), "cooldown_bars": int(ep_p.cooldown_bars)},
            risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": float(spec.leverage), "min_sl_dist": float(spec.min_sl_dist), "symbol": sym},
            adaptation_model={"enabled": False},
        ).finalize()

        sid = f"{sym}_{tf}_{fam[:18]}_{genome.genome_id[:8]}"
        sdir = VIRGIN_DIR / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "genome.json").write_text(json.dumps(genome.canonical_dict(), indent=2), encoding="utf-8")
        _save_exact_trades_csv(res_full.trades, sdir / "trades_exact_decimal.csv")
        exported_ids.append(sid)

        dual_oos_pos = (
            splits["virgin_val_2022_2023"]["net_r"] > 0.0
            and splits["virgin_holdout_2024_2026"]["net_r"] > 0.0
        )
        rec = {
            "sleeve_id": sid,
            "symbol": sym,
            "asset_class": spec.asset_class,
            "timeframe": tf,
            "family": fam,
            "threshold": thresh,
            "sl_model": sl_mod,
            "sl_param": float(sl_par),
            "exit_preset": ep.name,
            "plateau_score": cand["plateau_score"],
            "plateau_pos_frac": cand["plateau_pos_frac"],
            "disc_sharpe_ann_est": cand["disc_sharpe_ann_est"],
            "disc_net_r_1x": cand["disc_net_r_1x"],
            "disc_net_r_15x": cand["disc_net_r_15x"],
            "disc_net_r_20x": cand["disc_net_r_20x"],
            "parity_diff_r": cand["parity_diff_r"],
            "disc_max_corr_vs_p8": cand["disc_max_corr_vs_p8"],
            "full_net_r": round(float(res_full.total_net_r), 3),
            "full_n_trades": int(len(res_full.trades)),
            "dual_oos_positive": bool(dual_oos_pos),
            "splits": splits,
        }
        evaluated.append(rec)
        print(
            f"  [VIRGIN-MM] {sid} | Disc={splits['discovery']['net_r']:+.2f}R ({splits['discovery']['n_trades']}tr) | "
            f"Val22-23={splits['virgin_val_2022_2023']['net_r']:+.2f}R ({splits['virgin_val_2022_2023']['n_trades']}tr) | "
            f"Hold24-26={splits['virgin_holdout_2024_2026']['net_r']:+.2f}R ({splits['virgin_holdout_2024_2026']['n_trades']}tr) | "
            f"DualPos={dual_oos_pos}",
            flush=True,
        )

    stage_counts["exported_survivors"] = len(exported_ids)
    n_dual = sum(1 for r in evaluated if r["dual_oos_positive"])
    p13_sum = json.loads((ROOT / "deliverables" / "phase13" / "vol_intel_virgin_summary.json").read_text(encoding="utf-8"))
    cum_trials = int(p13_sum["cumulative_trials_total"]) + total_evals
    elapsed_sec = round(time.perf_counter() - t0, 2)

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "PAPER_ONLY",
        "autonomous_live_mutation_allowed": False,
        "campaign_id": CAMPAIGN_ID,
        "families": list(PHASE14_MM_FAMILIES),
        "symbols_swept": target_syms,
        "timeframes": list(TARGET_TFS),
        "thresholds": list(THRESHOLDS),
        "cumulative_trials_total": cum_trials,
        "stage_counts": stage_counts,
        "dual_oos_positive_count": n_dual,
        "per_symbol_summary": per_symbol_summary,
        "per_family_summary": per_family_summary,
        "survivors": evaluated,
        "exported_sleeve_ids": exported_ids,
        "elapsed_sec": elapsed_sec,
    }
    (OUT_DIR / "mm_swarm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Honest Turkish summary report
    lines = [
        "# Phase 14 — Kurumsal Market-Maker & Hedge-Fund Alpha Swarm Raporu",
        "",
        f"- **Mod**: `PAPER_ONLY` (otonom canlı kod değişikliği kalıcı olarak `False`)",
        f"- **Kampanya ID**: `{CAMPAIGN_ID}`",
        f"- **Taranan Varlıklar**: `{target_syms}` | **Zaman Dilimleri**: `{list(TARGET_TFS)}` | **Eşikler**: `{list(THRESHOLDS)}`",
        f"- **Aileler (6)**: `{list(PHASE14_MM_FAMILIES)}`",
        f"- **Bu Kampanya Deneme Sayısı**: `{total_evals:,}` | **Kümülatif `N_trials`**: `{cum_trials:,}`",
        f"- **Süre**: `{elapsed_sec:.2f} s`",
        f"- **Aşama Özeti (6-Kapılı Katı Discovery Hunisi)**: `{json.dumps(stage_counts)}`",
        f"- **Çift-OOS Pozitif (2022–2023 VE 2024–2026 > 0R)**: **`{n_dual}/{len(evaluated)}`**",
        "",
        "## Aile Bazlı Discovery Hunisi",
        "",
        "| Aile | Deneme | Ort. Disc Sinyal | 3x3 Plato | 1.5x/2.0x Maliyet | Decimal Parity | Korelasyon (<0.35) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam in PHASE14_MM_FAMILIES:
        fd = per_family_summary[fam]
        lines.append(
            f"| `{fam}` | {fd['evals']:,} | {fd['avg_disc_signals']:.1f} | {fd['plateau_candidates']} | "
            f"{fd['cost_15x_20x_passed']} | {fd['exact_parity_passed']} | {fd['corr_passed']} |"
        )

    lines.extend([
        "",
        "## Kilitlenmiş Top-12 Discovery Adaylarının Tek Atışlık Virgin OOS Sonuçları",
        "",
        "| Sleeve ID | Varlık | TF | Aile | Eşik | SL / Çıkış | Disc R (tr) | Virgin Val 22–23 R (tr) | Virgin Hold 24–26 R (tr) | Max Corr | Parity | Çift-OOS |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    if evaluated:
        for s in evaluated:
            sp = s["splits"]
            dual_lbl = "EVET" if s["dual_oos_positive"] else "HAYIR"
            lines.append(
                f"| `{s['sleeve_id']}` | `{s['symbol']}` | `{s['timeframe']}` | `{s['family']}` | "
                f"{s['threshold']:.2f} | `{s['sl_model']}:{s['sl_param']}` / `{s['exit_preset']}` | "
                f"{sp['discovery']['net_r']:+.2f} ({sp['discovery']['n_trades']}) | "
                f"{sp['virgin_val_2022_2023']['net_r']:+.2f} ({sp['virgin_val_2022_2023']['n_trades']}) | "
                f"{sp['virgin_holdout_2024_2026']['net_r']:+.2f} ({sp['virgin_holdout_2024_2026']['n_trades']}) | "
                f"{s['disc_max_corr_vs_p8']:.3f} | `{s['parity_diff_r']:.2e}` | **{dual_lbl}** |"
            )
    else:
        lines.append("| *(0 survivor — filtreler gevşetilmedi)* | — | — | — | — | — | — | — | — | — | — | — |")

    lines.extend([
        "",
        "## Dürüst Değerlendirme Notu",
        "",
        "- Virgin OOS dönemleri (`2022-2023` ve `2024-2026`) parametre seçimi ve eşik kalibrasyonundan tamamen izole tutulmuştur.",
        "- Hem kazanan hem de başarısız olan tüm adaylar `mm_swarm_summary.json` ve `virgin_sleeves/` dizinine eksiksiz olarak kaydedilmiştir; geriye dönük eleme veya filtre gevşetmesi yapılmamıştır.",
        "- Bu aşamadaki tüm çıktılar yalnızca araştırma / `PAPER_ONLY` amaçlıdır.",
    ])
    (OUT_DIR / "PHASE14_MM_SWARM_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 14 MM/HF SWARM COMPLETE ===", flush=True)
    print(f"  Evals={total_evals:,} | Survivors={len(evaluated)} | Dual-OOS Positive={n_dual}/{len(evaluated)} | Elapsed={elapsed_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
