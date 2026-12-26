"""Phase 3 Ultra-Scalp (2m..12m) 2D Plateau Discovery Sweep.

Strictly runs inside Discovery (<= 2021-12-31 UTC) with exact M1 intrabar tie-breaking
and realistic spread/slippage/commission costs:
  - XAUUSD: ALL 11 minute timeframes (2m, 3m, 4m, 5m, 6m, 7m, 8m, 9m, 10m, 11m, 12m)
  - USDJPY, EURUSD, SPXUSD: 5m, 8m, 12m

Measures honestly how fast transaction costs erode micro-timeframe edges vs swing TFs,
and applies the 2D plateau + 3-era consistency selector (zero needle-spike argmax!).
"""

from __future__ import annotations

import copy
import gc
import json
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
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.genome.compiler import build_feature_bank, compute_entry_signal
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.search.plateau_selector import (
    build_plateau_exit_grid,
    build_plateau_sl_bank,
    select_best_plateau_config,
)

SCALP_FAMILIES = [
    "ou_reversion", "kalman_innov_rev", "micro_clv_rev", "ema_cross",
    "macd_mom", "rsi_reversion", "donchian_breakout", "bb_reversion",
    "stoch_rev", "engulfing_confirm", "path_sig_momentum", "entropy_breakout",
]

SCALP_PLAN: list[tuple[str, list[str]]] = [
    ("XAUUSD", ["2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "10m", "11m", "12m"]),
    ("USDJPY", ["5m", "8m", "12m"]),
    ("EURUSD", ["5m", "8m", "12m"]),
    ("SPXUSD", ["5m", "8m", "12m"]),
]

SCALP_FILTERS: dict[str, list[dict[str, Any]]] = {
    "none": [],
    "htf4h": [{"enabled": True, "kind": "htf_trend_align", "tf": "4H"}],
}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "deliverables" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt = CampaignCheckpoint(ROOT / "artifacts" / "phase3_scalp_checkpoints.sqlite")
    comb_space = compute_combinatorial_space_size()

    ex_presets, ex_groups = build_plateau_exit_grid(compact=True)
    n_exit = len(ex_presets)
    summary_rows: list[dict[str, Any]] = []

    for sym, tf_list in SCALP_PLAN:
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            print(f"[SKIP missing] {sym}")
            continue

        # Load full summary rows even if cached
        pending = [tf for tf in tf_list if not ckpt.is_done(f"p3_scalp_{sym}_{tf}")]
        if not pending:
            print(f"[SKIP cached] All scalp TFs done for {sym}")
            continue

        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        # Slice M1 strictly inside Discovery (+1 day buffer for final bar close alignment) for speed & zero peeking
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
        sess_name = "LIQUID_LONDON_NY"
        print(f"=== [SCALP:{sym}] loaded {len(b_ts):,} Discovery M1 bars | disc_years={disc_years} ({first_yr}-2021) ===")

        for tf in pending:
            chunk_id = f"p3_scalp_{sym}_{tf}"
            tf_t0 = time.perf_counter()
            bd = resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            # Use compact cap for ultra-fine 2m/3m if >2M bars to stay fast while covering recent 10+ yrs cleanly
            start_i = max(0, disc_end - 900_000)
            bd_slice = bd.slice_mask(np.arange(len(bd)) >= start_i) if start_i > 0 else bd
            if start_i > 0:
                # Recompute sub-bar slice relative to bd_slice without shifting b_h/b_l (m1_start_idx stays valid!)
                pass
            disc_end_s = int(np.searchsorted(bd_slice.open_ts_ns, DISCOVERY_END_NS, side="right"))
            eff_yrs = max(1.0, (int(bd_slice.year[disc_end_s - 1]) - int(bd_slice.year[0]) + 1))

            bank = build_feature_bank(
                bd_slice, fred_df=fred_df, hmm_train_end_idx=max(150, disc_end_s // 3),
                htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs, sl_groups = build_plateau_sl_bank(bank, spec, compact=True)
            n_sl = len(sl_specs)
            min_tr = max(80, int(15.0 * eff_yrs))
            min_yr = int(bd_slice.year[0])
            max_yr = 2021
            s_mask = bank.sessions.get(sess_name, bank.sessions["ALL_NON_ROLLOVER"])

            tf_evals = 0
            tf_top: list[dict[str, Any]] = []
            best_raw_ann_r = -1e9
            best_raw_fam = "NONE"

            for fam in SCALP_FAMILIES:
                base_sig, ex_l, ex_s = compute_entry_signal(bank, fam, 1.2)
                cb = pack_compact_bars(bd_slice, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=ex_l, sig_exit_short=ex_s)
                for fkey, fspecs in SCALP_FILTERS.items():
                    dl = s_mask.copy()
                    ds = s_mask.copy()
                    for cf in fspecs:
                        if cf["kind"] == "htf_trend_align":
                            ht = bank.htf_trend_by_tf.get(cf["tf"], bank.feats["htf_trend_z"])
                            dl &= ht > 0
                            ds &= ht < 0
                    sig = np.where((base_sig == 1) & dl, 1, np.where((base_sig == -1) & ds, -1, 0)).astype(np.int8)
                    sig[:150] = 0
                    if int(np.count_nonzero(sig[:disc_end_s])) < min_tr:
                        continue
                    ns = build_next_sig_idx(sig, 0, disc_end_s)
                    out_s, ann_mat, _ = run_c_fine_micro_sweep(
                        cb, bd_slice.tf_minutes, sig, sl_mat, ex_p_arr, n_exit,
                        ns, spec.cost_model, b_h, b_l, 0, disc_end_s, min_yr, max_yr, True,
                    )
                    n_cfgs = n_sl * n_exit
                    tf_evals += n_cfgs
                    trs = out_s["n_trades"]
                    nr = out_s["total_net_r"]
                    mdd = out_s["max_dd_r"]

                    v_raw = np.flatnonzero(trs >= min_tr)
                    if len(v_raw) > 0:
                        r_best = float(np.max(nr[v_raw]) / eff_yrs)
                        if r_best > best_raw_ann_r:
                            best_raw_ann_r = r_best
                            best_raw_fam = fam

                    plat = select_best_plateau_config(
                        nr, mdd, trs, ann_mat, n_sl, n_exit, sl_groups, ex_groups,
                        disc_years=eff_yrs, min_trades=min_tr, min_pos_frac=0.67, min_era_pos=2,
                    )
                    if plat is None:
                        continue
                    sl_mod, sl_par, sl_lb = sl_specs[plat["si"]]
                    ep = ex_presets[plat["ei"]]
                    g = StrategyGenome(
                        entry_model={"family": fam, "threshold": 1.2},
                        math_features={},
                        long_conditions={"enabled": True},
                        short_conditions={"enabled": True},
                        market_regime={"enabled": False},
                        timeframe={"entry_tf": tf, "regime_tf": "4H", "risk_tf": tf},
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
                    gid = f"{sym}_{tf}_{g.genome_id}"
                    tf_top.append({
                        "genome_id": gid, "timeframe": tf, "family": fam,
                        "score": round(plat["plateau_score"], 4),
                        "total_net_r": round(plat["center_net_r"], 3),
                        "mean_annual_r": round(plat["center_ann_r"], 3),
                        "sharpe": 0.0, "max_dd_r": round(plat["center_mdd_r"], 3),
                        "years_ge_30r": 0, "n_trades": plat["center_trades"],
                        "genome": g.canonical_dict(),
                        "metrics": {
                            "symbol": sym, "asset_class": spec.asset_class, "is_scalp": True,
                            "sl_model": sl_mod, "sl_param": sl_par, "exit_preset": ep.name,
                            "session": sess_name, "filter": fkey, "eff_years": eff_yrs,
                            "plateau_median_ann_r": plat["plateau_median_ann_r"],
                            "plateau_q25_ann_r": plat["plateau_q25_ann_r"],
                            "plateau_pos_frac": plat["plateau_pos_frac"],
                            "era_pos_count": plat["era_pos_count"],
                            "best_raw_ann_r": round(best_raw_ann_r, 3),
                        },
                    })
                del cb

            tf_top.sort(key=lambda r: r["score"], reverse=True)
            kept = tf_top[:10]
            dt = time.perf_counter() - tf_t0
            ckpt.mark_done(chunk_id, f"p3_scalp_{sym}", tf_evals, kept)
            ledger.record_trial_batch(
                "project_xau_phase3_scalp", f"scalp_{sym}", tf, comb_space,
                len(kept), tf_evals, dt, {"symbol": sym, "bars": len(bd_slice), "eff_years": eff_yrs, "best_raw_ann_r": round(best_raw_ann_r, 3)},
            )
            top_s = f"PLATEAU {kept[0]['family']} {kept[0]['mean_annual_r']:+.2f}R/yr q25={kept[0]['metrics']['plateau_q25_ann_r']:+.2f} frac={kept[0]['metrics']['plateau_pos_frac']:.2f}" if kept else f"NO_PLATEAU (best_raw={best_raw_ann_r:+.2f}R/yr {best_raw_fam})"
            print(f"  [{sym:6s} {tf:3s}] bars={len(bd_slice):>7,} ({eff_yrs:.0f}y) | {tf_evals:,} bt in {dt:.1f}s | {top_s}")
            summary_rows.append({
                "symbol": sym, "timeframe": tf, "tf_minutes": bd_slice.tf_minutes,
                "eff_years": eff_yrs, "n_bars": len(bd_slice), "evals": tf_evals,
                "n_plateaus": len(kept),
                "best_raw_ann_r": round(best_raw_ann_r, 3) if best_raw_ann_r > -1e8 else 0.0,
                "best_raw_family": best_raw_fam,
                "best_plateau_ann_r": kept[0]["mean_annual_r"] if kept else None,
                "best_plateau_q25_r": kept[0]["metrics"]["plateau_q25_ann_r"] if kept else None,
                "best_plateau_family": kept[0]["family"] if kept else None,
                "best_plateau_mdd_r": kept[0]["max_dd_r"] if kept else None,
            })
            del bd, bd_slice, bank, sl_mat
            gc.collect()
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref
        gc.collect()

    out_json = out_dir / "scalp_sweep_summary.json"
    out_json.write_text(json.dumps({"rows": summary_rows, "elapsed_sec": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"=== SCALP SWEEP DONE in {time.perf_counter()-t0:.1f}s -> {out_json} ===")


if __name__ == "__main__":
    main()
