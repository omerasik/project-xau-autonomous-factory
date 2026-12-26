"""Multi-Asset Prop-Firm Exact Discovery Sweep (PROJECT XAU v2).

Strictly runs inside Discovery (<= 2021-12-31 UTC) across 11 real assets and
prop-optimal timeframes (1D..30m) using C AVX-512+OMP CompactBar kernel with
asset-scaled SL floors, realistic ECN/CFD/exchange bps & quote CostModels,
and prop-firm low-drawdown Discovery scoring.

Usage:
  .venv/bin/python -u scripts/run_multi_asset_campaign.py --assets BTCUSDT,ETHUSDT
  .venv/bin/python -u scripts/run_multi_asset_campaign.py --assets USDJPY,GBPJPY
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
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
from xau_factory.data.asset_registry import ASSET_SPECS, AssetSpec
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.exits.stop_loss import compute_sl_distance
from xau_factory.exits.take_profit import build_fine_micro_exit_grid
from xau_factory.genome.compiler import FeatureBank, build_feature_bank, compute_entry_signal
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint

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


def _build_asset_sl_bank(bank: FeatureBank, spec: AssetSpec) -> tuple[np.ndarray, list[tuple[str, float, int]]]:
    specs: list[tuple[str, float, int]] = []
    for m in (0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        specs.append(("atr", m, 14))
    pcts = (0.8, 1.2, 1.8, 2.5, 3.5, 5.0) if spec.asset_class == "Crypto" else (0.25, 0.4, 0.6, 0.8, 1.2, 1.8)
    for p in pcts:
        specs.append(("fixed_pct", p, 14))
    for m in (
        "volatility_gk", "donchian_hh_ll", "market_structure",
        "liquidity_sweep", "fractal_williams", "regime_atr", "dynamic_kalman_wavelet",
    ):
        for w in (1.0, 1.75, 2.5):
            specs.append((m, w, 20))
    for q in (0.75, 0.88):
        specs.append(("statistical_quantile", q, 14))
    for k in (1.0, 1.6):
        specs.append(("probability_cf", k, 20))
    rows = [
        compute_sl_distance(
            bank.bars, mod, par, atr_cache=bank.atr_cache,
            regime_id=bank.regime_id, lookback=lb, min_sl=spec.min_sl_dist,
        )
        for mod, par, lb in specs
    ]
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float64), specs


def _tf_sweep_plan(tf: str, spec: AssetSpec) -> tuple[list[str], list[str], int]:
    """Return (sessions, filter_keys, exit_stride) tuned for <300s per asset."""
    all_sess = list(spec.sessions_for_sweep)
    if tf in ("1D", "12H"):
        return all_sess[:2], ["none", "adx20", "ent90", "bocpd"], 1
    if tf in ("8H", "6H", "4H"):
        if spec.start_year <= 2005:
            return all_sess[:2], ["none", "htf1d", "adx20"], 1
        return all_sess[:3], ["none", "htf1d", "adx20", "ent90"], 1
    if tf in ("3H", "2H"):
        return all_sess[:2], ["none", "htf1d", "adx20"], 2
    if tf == "1H":
        return all_sess[:2], ["none", "htf4h", "htf1d"], 2
    return all_sess[:1], ["none", "htf4h"], 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, help="Comma-separated symbols, e.g. BTCUSDT,ETHUSDT")
    args = parser.parse_args()
    symbols = [s.strip().upper() for s in args.assets.split(",") if s.strip()]

    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt = CampaignCheckpoint(ROOT / "artifacts" / "multi_asset_checkpoints.sqlite")
    comb_space = compute_combinatorial_space_size()
    all_fine_exits = build_fine_micro_exit_grid()

    for sym in symbols:
        if sym not in ASSET_SPECS:
            raise ValueError(f"Unknown symbol: {sym}")
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            raise FileNotFoundError(f"Missing sealed dataset for {sym}: {spec.data_path}")

        pending_tfs = [tf for tf in spec.timeframes_for_sweep if not ckpt.is_done(f"multi_{sym}_{tf}")]
        if not pending_tfs:
            print(f"[SKIP cached] All timeframes complete for {sym}")
            continue

        t_load = time.perf_counter()
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        b_ts = raw["ts_ns"].to_numpy(np.int64)
        b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64)
        b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64)
        b_v = raw["volume"].to_numpy(np.float64)
        del raw

        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        first_year = int(htf_ref["1D"].year[0])
        disc_years = max(1, 2021 - first_year + 1)
        print(f"=== [{sym}] ({spec.asset_class}) loaded {len(b_ts):,} base bars ({spec.base_tf_minutes}m) in {time.perf_counter()-t_load:.1f}s | disc_years={disc_years} ({first_year}-2021) ===")
        cm = spec.cost_model

        for tf in pending_tfs:
            chunk_id = f"multi_{sym}_{tf}"
            t_fb = time.perf_counter()
            bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            if disc_end < 250:
                ckpt.mark_done(chunk_id, f"multi_{sym}", 0, [])
                continue
            bank = build_feature_bank(
                bd, fred_df=fred_df, hmm_train_end_idx=max(150, disc_end // 3),
                htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs = _build_asset_sl_bank(bank, spec)
            sess_list, filt_keys, ex_stride = _tf_sweep_plan(tf, spec)
            ex_list = all_fine_exits[::ex_stride]
            ex_p_list = [
                copy.deepcopy(ep.params)
                for ep in ex_list
            ]
            # Bind asset leverage and min_sl_dist cleanly via dataclasses.replace
            from dataclasses import replace as dc_replace
            ex_p_bound = [dc_replace(p, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist) for p in ex_p_list]
            ex_p_arr = pack_params_array(ex_p_bound)
            n_sl = len(sl_specs)
            n_exit = len(ex_list)
            # Require meaningful trade counts scaled to discovery years
            base_rate = 2.0 if tf == "1D" else (3.5 if tf in ("12H", "8H") else (5.0 if tf in ("6H", "4H", "3H") else 8.0))
            min_tr = max(25, int(base_rate * disc_years))
            min_yr = int(bd.year[0])
            max_yr = 2021
            print(f"  [{sym} {tf:3s}] bars={len(bd):,} disc={disc_end:,} | FB {time.perf_counter()-t_fb:.1f}s | {n_sl} SL x {n_exit} Exit = {n_sl*n_exit:,}/sig | min_tr={min_tr}")

            tf_t0 = time.perf_counter()
            tf_evals = 0
            tf_top: list[dict[str, Any]] = []
            use_sub_h = b_h if bd.tf_minutes > spec.base_tf_minutes else None
            use_sub_l = b_l if bd.tf_minutes > spec.base_tf_minutes else None

            for fam in DISCOVERY_FAMILIES:
                base_sig, ex_l, ex_s = compute_entry_signal(bank, fam, 1.2)
                cb = pack_compact_bars(bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=ex_l, sig_exit_short=ex_s)
                for sess_name in sess_list:
                    s_mask = bank.sessions.get(sess_name, bank.sessions["ALL_NON_ROLLOVER"])
                    for fkey in filt_keys:
                        fspecs = FILTERS_MAP[fkey]
                        d_l = s_mask.copy(); d_s = s_mask.copy()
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
                            elif kind == "bocpd_stable":
                                ok = bank.feats["bocpd_cp"] < cf["val"]
                                d_l &= ok; d_s &= ok
                        sig = np.where((base_sig == 1) & d_l, 1, np.where((base_sig == -1) & d_s, -1, 0)).astype(np.int8)
                        sig[:120] = 0
                        if int(np.count_nonzero(sig[:disc_end])) < max(15, min_tr // 2):
                            continue
                        ns = build_next_sig_idx(sig, 0, disc_end)
                        out_s, ann_mat, _ = run_c_fine_micro_sweep(
                            cb, bd.tf_minutes, sig, sl_mat, ex_p_arr, n_exit,
                            ns, cm, use_sub_h, use_sub_l, 0, disc_end, min_yr, max_yr, True,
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
                        mean_yr = net_r[v_idx] / disc_years
                        cons = yrs_pos[v_idx] / disc_years
                        # Prop-firm-aware Discovery score (strongly favors low DD + consistency!)
                        scores = mean_yr * (0.35 + 0.65 * cons) / (1.0 + mdd[v_idx] / 10.0) + 0.05 * y30[v_idx]
                        best_local = int(v_idx[int(np.argmax(scores))])
                        best_sc = float(np.max(scores))

                        si = best_local // n_exit
                        ei = best_local % n_exit
                        sl_mod, sl_par, sl_lb = sl_specs[si]
                        ep = ex_list[ei]
                        g = StrategyGenome(
                            entry_model={"family": fam, "threshold": 1.2},
                            math_features={},
                            long_conditions={"enabled": bool(ep.params.allow_long)},
                            short_conditions={"enabled": bool(ep.params.allow_short)},
                            market_regime={"enabled": False},
                            timeframe={"entry_tf": tf, "regime_tf": "1D" if tf in ("12H", "8H", "6H", "3H") else "4H", "risk_tf": tf},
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
                        # Namespaced genome_id with symbol prefix so identical genome configs across assets never collide
                        full_gid = f"{sym}_{g.genome_id}"
                        tf_top.append({
                            "genome_id": full_gid, "timeframe": tf, "family": fam,
                            "score": round(best_sc, 4),
                            "total_net_r": round(float(net_r[best_local]), 3),
                            "mean_annual_r": round(float(net_r[best_local] / disc_years), 3),
                            "sharpe": 0.0, "max_dd_r": round(float(mdd[best_local]), 3),
                            "years_ge_30r": int(y30[best_local]), "n_trades": int(trs[best_local]),
                            "genome": g.canonical_dict(),
                            "metrics": {"symbol": sym, "asset_class": spec.asset_class, "sl_model": sl_mod, "sl_param": sl_par, "exit_preset": ep.name, "session": sess_name, "filter": fkey, "yrs_pos": int(yrs_pos[best_local]), "disc_years": disc_years},
                        })
                del cb

            tf_top.sort(key=lambda r: r["score"], reverse=True)
            seen_g: set[str] = set()
            kept = []
            for r in tf_top:
                if r["genome_id"] not in seen_g:
                    seen_g.add(r["genome_id"])
                    kept.append(r)
                if len(kept) >= 25:
                    break
            dt_tf = time.perf_counter() - tf_t0
            ckpt.mark_done(chunk_id, f"multi_{sym}", tf_evals, kept)
            ledger.record_trial_batch(
                "project_xau_multi_v2", f"multi_asset_{sym}", tf, comb_space,
                len(kept), tf_evals, dt_tf, {"symbol": sym, "asset_class": spec.asset_class, "n_sl": n_sl, "n_exit": n_exit},
            )
            best_s = f"{kept[0]['family']} {kept[0]['mean_annual_r']:+.2f}R/yr dd={kept[0]['max_dd_r']:.1f}R sc={kept[0]['score']:.2f}" if kept else "NONE"
            print(f"    [{sym} {tf:3s}] DONE {tf_evals:,} bt in {dt_tf:.1f}s ({tf_evals/max(dt_tf,1e-9):,.0f} bt/s) | top={best_s}")
            del bank, sl_mat, bd
            gc.collect()
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref
        gc.collect()


if __name__ == "__main__":
    main()
