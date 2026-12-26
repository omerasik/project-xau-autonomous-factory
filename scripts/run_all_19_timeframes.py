"""Sweep ALL remaining 12 timeframes (1m, 2m, 3m, 7m, 10m, 20m, 25m, 45m, 3H, 6H, 8H, 12H)
with the cache-hot 64-byte CompactBar AVX-512+OpenMP fine micro-sweep kernel.

Usage:
  .venv/bin/python -u scripts/run_all_19_timeframes.py --batch mid
  .venv/bin/python -u scripts/run_all_19_timeframes.py --batch ultra
  .venv/bin/python -u scripts/run_all_19_timeframes.py --tf 12H
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.backtest.models import CostModel
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_compact_bars,
    pack_params_array,
    run_c_fine_micro_sweep,
)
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

FAST_INTRADAY_FAMILIES = [
    "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
    "hurst_breakout", "fpt_drift", "entropy_breakout", "stat_arb_real_yield",
    "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
    "donchian_breakout", "donchian_40", "bb_reversion", "ichimoku_trend",
    "psar_trend", "stoch_rev", "pivot_bounce", "engulfing_confirm", "rsi_divergence",
]

FILTERS_MAP: dict[str, list[dict[str, Any]]] = {
    "none": [],
    "htf1h": [{"enabled": True, "kind": "htf_trend_align", "tf": "1H"}],
    "htf4h": [{"enabled": True, "kind": "htf_trend_align", "tf": "4H"}],
    "htf1d": [{"enabled": True, "kind": "htf_trend_align", "tf": "1D"}],
    "adx20": [{"enabled": True, "kind": "adx_min", "val": 20.0}],
    "ent90": [{"enabled": True, "kind": "entropy_max", "val": 0.90}],
    "bocpd": [{"enabled": True, "kind": "bocpd_stable", "val": 0.30}],
}

# (tf, sessions, filter_keys, fast_intraday, compact_exit_stride)
BATCH_MID = [
    ("12H", ["ALL_NON_ROLLOVER"], ["none", "adx20", "ent90", "bocpd"], False, 1),
    ("8H",  ["ALL_NON_ROLLOVER", "LIQUID_LONDON_NY"], ["none", "htf1d", "adx20", "ent90"], False, 1),
    ("6H",  ["ALL_NON_ROLLOVER", "LIQUID_LONDON_NY", "DYNAMIC_VOL_ACTIVE"], ["none", "htf1d", "adx20", "ent90"], False, 1),
    ("3H",  ["ALL_NON_ROLLOVER", "LONDON", "NY", "LIQUID_LONDON_NY"], ["none", "htf1d", "adx20", "ent90"], False, 1),
    ("45m", ["ALL_NON_ROLLOVER", "LONDON", "NY", "LONDON_NY_OVERLAP"], ["none", "htf4h", "adx20"], False, 2),
    ("25m", ["ALL_NON_ROLLOVER", "LONDON_NY_OVERLAP", "LIQUID_LONDON_NY"], ["none", "htf4h", "adx20"], False, 2),
    ("20m", ["ALL_NON_ROLLOVER", "LONDON_NY_OVERLAP", "LIQUID_LONDON_NY"], ["none", "htf4h"], False, 2),
]

BATCH_ULTRA = [
    ("10m", ["LONDON_NY_OVERLAP", "DYNAMIC_VOL_ACTIVE"], ["none", "htf4h"], True, 3),
    ("7m",  ["LONDON_NY_OVERLAP", "DYNAMIC_VOL_ACTIVE"], ["none", "htf1h"], True, 4),
    ("3m",  ["LONDON_NY_OVERLAP"], ["none", "htf1h"], True, 5),
    ("2m",  ["LONDON_NY_OVERLAP"], ["none", "htf1h"], True, 6),
    ("1m",  ["LONDON_NY_OVERLAP"], ["none", "htf1h"], True, 8),
]


def _build_48_sl_bank(bank: FeatureBank, compact: bool = False) -> tuple[np.ndarray, list[tuple[str, float, int]]]:
    specs: list[tuple[str, float, int]] = []
    if compact:
        for m in (0.8, 1.25, 1.75, 2.5, 3.5, 5.0):
            specs.append(("atr", m, 14))
        for p in (0.3, 0.6, 1.0):
            specs.append(("fixed_pct", p, 14))
        for m in ("volatility_gk", "donchian_hh_ll", "liquidity_sweep", "regime_atr", "dynamic_kalman_wavelet"):
            specs.append((m, 1.5, 20))
    else:
        for m in (0.5, 0.7, 0.9, 1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0):
            specs.append(("atr", m, 14))
        for p in (0.25, 0.4, 0.6, 0.8, 1.2, 1.8):
            specs.append(("fixed_pct", p, 14))
        for u in (4.0, 7.0, 10.0, 15.0, 25.0):
            specs.append(("fixed_usd", u, 14))
        for m in ("volatility_gk", "donchian_hh_ll", "market_structure", "liquidity_sweep", "fractal_williams", "regime_atr", "dynamic_kalman_wavelet"):
            for w in (0.8, 1.5, 2.5):
                specs.append((m, w, 20))
        for q in (0.70, 0.85, 0.93):
            specs.append(("statistical_quantile", q, 14))
        for k in (0.8, 1.4, 2.0):
            specs.append(("probability_cf", k, 20))
    rows = [
        compute_sl_distance(bank.bars, mod, par, atr_cache=bank.atr_cache, regime_id=bank.regime_id, lookback=lb)
        for mod, par, lb in specs
    ]
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float64), specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["mid", "ultra", "all"], default="mid")
    parser.add_argument("--tf", default=None)
    args = parser.parse_args()

    sealed_path = ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet"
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

    htf_ref = {tf: resample_from_m1(m1_ts, m1_o, m1_h, m1_l, m1_c, m1_v, tf) for tf in ("1H", "2H", "4H", "1D")}
    first_year = int(htf_ref["1D"].year[0])
    disc_years = 2021 - first_year + 1

    ledger = ResearchLedger(ROOT / "artifacts" / "research_ledger.sqlite")
    ckpt = CampaignCheckpoint(ROOT / "artifacts" / "campaign_checkpoints.sqlite")
    cm = CostModel()
    comb_space = compute_combinatorial_space_size()
    all_fine_exits = build_fine_micro_exit_grid()

    configs = BATCH_MID if args.batch == "mid" else (BATCH_ULTRA if args.batch == "ultra" else BATCH_MID + BATCH_ULTRA)
    if args.tf is not None:
        configs = [c for c in (BATCH_MID + BATCH_ULTRA) if c[0] == args.tf]

    for tf, sess_list, filt_keys, fast_intra, ex_stride in configs:
        chunk_id = f"phase_a_{tf}"
        if ckpt.is_done(chunk_id):
            print(f"  [SKIP cached] {chunk_id}")
            continue
        t_fb = time.perf_counter()
        bd = resample_from_m1(m1_ts, m1_o, m1_h, m1_l, m1_c, m1_v, tf)
        disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
        bank = build_feature_bank(bd, fred_df=fred_df, hmm_train_end_idx=max(300, disc_end // 3), htf_bars_map=htf_ref, fast_intraday=fast_intra)
        sl_mat, sl_specs = _build_48_sl_bank(bank, compact=fast_intra)
        ex_list = all_fine_exits[::ex_stride]
        ex_p_arr = pack_params_array([ep.params for ep in ex_list])
        n_sl = len(sl_specs)
        n_exit = len(ex_list)
        fams = FAST_INTRADAY_FAMILIES if fast_intra else DISCOVERY_FAMILIES
        min_tr = 35 if tf in ("12H", "8H") else (60 if tf in ("6H", "3H") else 100)
        print(f"=== Micro-Sweep [{tf:3s}] ({len(bd):,} bars, disc={disc_end:,}) | FB {time.perf_counter()-t_fb:.1f}s | {n_sl} SL x {n_exit} Exit = {n_sl*n_exit:,}/sig ===")

        tf_t0 = time.perf_counter()
        tf_evals = 0
        tf_top: list[dict[str, Any]] = []
        min_yr = int(bd.year[0])
        max_yr = 2021

        for fam in fams:
            base_sig, ex_l, ex_s = compute_entry_signal(bank, fam, 1.2)
            # Pack CompactBar ONCE per signal family (saves packing on every session/filter combo!)
            cb = pack_compact_bars(bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=ex_l, sig_exit_short=ex_s)
            for sess_name in sess_list:
                s_mask = bank.sessions[sess_name]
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
                    if int(np.count_nonzero(sig[:disc_end])) < min_tr // 2:
                        continue
                    ns = build_next_sig_idx(sig, 0, disc_end)
                    out_s, ann_mat, _ = run_c_fine_micro_sweep(
                        cb, bd.tf_minutes, sig, sl_mat, ex_p_arr, n_exit,
                        ns, cm, m1_h, m1_l, 0, disc_end, min_yr, max_yr, True,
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
                        "metrics": {"sl_model": sl_mod, "sl_param": sl_par, "exit_preset": ep.name, "session": sess_name, "filter": fkey, "yrs_pos": int(yrs_pos[best_local])},
                    })
            del cb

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
        ckpt.mark_done(chunk_id, "phase_a_micro", tf_evals, kept)
        ledger.record_trial_batch("project_xau_v1", "phase_a_19tf_micro", tf, comb_space, len(kept), tf_evals, dt_tf, {"sessions": sess_list, "n_sl": n_sl, "n_exit": n_exit, "fast_intraday": fast_intra})
        best_s = f"{kept[0]['family']} mean={kept[0]['mean_annual_r']:.2f}R/yr dd={kept[0]['max_dd_r']:.1f}R" if kept else "NONE"
        print(f"  [{tf:3s}] DONE: {tf_evals:,} exact micro-backtests in {dt_tf:.1f}s ({tf_evals/max(dt_tf,1e-9):,.0f} bt/s) | top={best_s}")
        del bank, sl_mat, bd
        gc.collect()


if __name__ == "__main__":
    main()
