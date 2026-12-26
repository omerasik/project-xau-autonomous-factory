"""Phase 5 — 11-Asset 2D Plateau Discovery Sweep for All 6 Macro-Crisis & Short-Balanced Alphas.

Strictly runs inside Discovery (`<= 2021-12-31 UTC`) across ALL 11 real assets and
swing timeframes (1D..1H, plus 30m for Crypto & XAUUSD), passing strictly causally aligned
`fred_macro_causal.parquet` into `build_feature_bank`, using the 20 SL x 42 Exit structured
plateau bank (`select_best_plateau_config`). Checkpoints to `artifacts/phase5_alpha_checkpoints.sqlite`
and logs under `campaign_id="project_xau_phase5_alphas"` in `artifacts/research_ledger.sqlite`.
"""

from __future__ import annotations

import copy
import gc
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_compact_bars,
    pack_params_array,
    run_c_fine_micro_sweep,
)
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.features.phase5_alphas import PHASE5_ALPHA_NAMES
from xau_factory.genome.compiler import build_feature_bank, compute_entry_signal
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.search.plateau_selector import (
    build_plateau_exit_grid,
    build_plateau_sl_bank,
    select_best_plateau_config,
)

FILTERS_MAP: dict[str, list[dict[str, Any]]] = {
    "none": [],
    "htf1d": [{"enabled": True, "kind": "htf_trend_align", "tf": "1D"}],
}

SWING_TFS_DEFAULT = ["1D", "12H", "8H", "6H", "4H", "2H", "1H"]
SWING_TFS_EXTRA30 = ["1D", "12H", "8H", "6H", "4H", "2H", "1H", "30m"]


def main() -> None:
    t0 = time.perf_counter()
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    if fred_df is None:
        print("[WARN] fred_macro_causal.parquet missing — Phase 5 macro alphas using price-only fallbacks!")
    else:
        print(f"[MACRO] Loaded FRED causal table: {fred_df.shape}")

    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt = CampaignCheckpoint(ROOT / "artifacts" / "phase5_alpha_checkpoints.sqlite")
    comb_space = compute_combinatorial_space_size()

    ex_presets, ex_groups = build_plateau_exit_grid(compact=False)
    n_exit = len(ex_presets)
    total_bt = 0

    for sym in ALL_SYMBOLS:
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            continue
        tfs = SWING_TFS_EXTRA30 if sym in ("XAUUSD", "BTCUSDT", "ETHUSDT") else SWING_TFS_DEFAULT
        pending = [tf for tf in tfs if not ckpt.is_done(f"p5_alpha_{sym}_{tf}")]
        if not pending:
            print(f"[SKIP cached] Phase 5 macro alphas done for {sym}")
            continue

        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        d_cut = DISCOVERY_END_NS + 86_400_000_000_000
        ts_all = raw["ts_ns"].to_numpy(np.int64)
        m_end = int(np.searchsorted(ts_all, d_cut, side="right"))
        b_ts = ts_all[:m_end]; b_o = raw["open"].to_numpy(np.float64)[:m_end]
        b_h = raw["high"].to_numpy(np.float64)[:m_end]; b_l = raw["low"].to_numpy(np.float64)[:m_end]
        b_c = raw["close"].to_numpy(np.float64)[:m_end]; b_v = raw["volume"].to_numpy(np.float64)[:m_end]
        del raw, ts_all

        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        first_yr = int(htf_ref["1D"].year[0])
        disc_years = max(1, 2021 - first_yr + 1)
        ex_p_bound = [dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist) for ep in ex_presets]
        ex_p_arr = pack_params_array(ex_p_bound)
        sess_list = list(spec.sessions_for_sweep)[:2]
        print(f"=== [P5:6-MACRO-ALPHAS:{sym}] {len(b_ts):,} Discovery bars | disc_years={disc_years} ===")

        for tf in pending:
            chunk_id = f"p5_alpha_{sym}_{tf}"
            tf_t0 = time.perf_counter()
            bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            if disc_end < 250:
                ckpt.mark_done(chunk_id, f"p5_alpha_{sym}", 0, [])
                continue
            bank = build_feature_bank(
                bd, fred_df=fred_df, hmm_train_end_idx=max(150, disc_end // 3),
                htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs, sl_groups = build_plateau_sl_bank(bank, spec, compact=False)
            n_sl = len(sl_specs)
            base_rate = 2.0 if tf == "1D" else (3.5 if tf in ("12H", "8H") else (5.0 if tf in ("6H", "4H") else 8.0))
            min_tr = max(25, int(base_rate * disc_years))
            min_yr = int(bd.year[0])
            use_sub_h = b_h if bd.tf_minutes > spec.base_tf_minutes else None
            use_sub_l = b_l if bd.tf_minutes > spec.base_tf_minutes else None

            tf_evals = 0
            tf_top: list[dict[str, Any]] = []
            for fam in PHASE5_ALPHA_NAMES:
                base_sig, ex_l, ex_s = compute_entry_signal(bank, fam, 1.0)
                cb = pack_compact_bars(bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=ex_l, sig_exit_short=ex_s)
                for sess_name in sess_list:
                    s_mask = bank.sessions.get(sess_name, bank.sessions["ALL_NON_ROLLOVER"])
                    for fkey, fspecs in FILTERS_MAP.items():
                        dl = s_mask.copy(); ds = s_mask.copy()
                        for cf in fspecs:
                            if cf["kind"] == "htf_trend_align":
                                ht = bank.htf_trend_by_tf.get(cf["tf"], bank.feats["htf_trend_z"])
                                dl &= ht > 0; ds &= ht < 0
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
                            entry_model={"family": fam, "threshold": 1.0},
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
                                "symbol": sym, "asset_class": spec.asset_class, "is_phase5_alpha": True,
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
                if len(kept) >= 15:
                    break
            dt = time.perf_counter() - tf_t0
            total_bt += tf_evals
            ckpt.mark_done(chunk_id, f"p5_alpha_{sym}", tf_evals, kept)
            ledger.record_trial_batch(
                "project_xau_phase5_alphas", f"macro_alphas_{sym}", tf, comb_space,
                len(kept), tf_evals, dt, {"symbol": sym, "n_sl": n_sl, "n_exit": n_exit, "plateaus_found": len(kept)},
            )
            bs = f"{kept[0]['family']} {kept[0]['mean_annual_r']:+.2f}R/y q25={kept[0]['metrics']['plateau_q25_ann_r']:+.2f} eras={kept[0]['metrics']['era_pos_count']}/3" if kept else "NO_PLATEAU"
            print(f"  [{sym:7s} {tf:3s}] {tf_evals:,} bt in {dt:.1f}s | {bs}")
            del bd, bank, sl_mat
            gc.collect()
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref
        gc.collect()

    print(f"=== PHASE 5 6-MACRO-ALPHA SWEEP COMPLETE: {total_bt:,} exact bt in {time.perf_counter()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
