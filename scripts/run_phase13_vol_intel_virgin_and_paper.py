"""Phase 13 — Virgin Real-Data Discovery on the 4 GVZ/VRP Volatility Intelligence Families.

Strictly Discovery-only (<= 2021-12-31 UTC) sweep across real `BTCUSDT` (15m),
`ETHUSDT` (15m), and `XAUUSD` (M1) using 20 SL configs x 50 Exits (`build_fine_exit_grid`),
logging 100% of trials into `artifacts/research_ledger.sqlite` under
`campaign_id="project_xau_phase13_vol_intel_virgin"`.

Note: `compute_vol_intelligence_alpha` returns `(sig, long_e, short_e)` where
`long_e`/`short_e` are entry booleans, NOT exit signals — so we pass zero arrays for
`sig_exit_long`/`sig_exit_short` matching `colab/project_xau_gpu_factory.py`.

Applies the exact same strict anti-overfitting Discovery funnel as Phase 12 Part A:
  1) n_trades >= 25 (12H/1D) or >= 40 (intraday)
  2) Discovery Sharpe >= default_min_sharpe_for_symbol(sym)
  3) 3x3 same-group plateau pos_frac >= 0.80 & positive neighbor mean
  4) Discovery 1.5x AND 2.0x cost stress positive
  5) Exact 50-digit Decimal vs C AVX-512 parity |diff| < 1e-6
  6) Discovery max |corr| < 0.35 vs the 79 Phase 8 sleeves

Then runs one-shot virgin OOS evaluation (2022-2023 & 2024-2026) and exports
locked survivors (up to top 12) honestly to `deliverables/phase13/virgin_sleeves/`.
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
    PART_A_TFS,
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
from xau_factory.features.volatility_intelligence import (
    REGIME_CRISIS_EXTREME,
    VOL_INTEL_ALPHA_FAMILIES,
    compute_vol_intelligence_alpha,
    compute_volatility_intelligence,
    generate_iv_spike_fade_positions,
    generate_vol_squeeze_positions,
)
from xau_factory.genome.compiler import build_feature_bank
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.exits.stop_loss import compute_sl_distance

OUT_DIR = ROOT / "deliverables" / "phase13"
VIRGIN_DIR = OUT_DIR / "virgin_sleeves"
LEDGER_PATH = ROOT / "artifacts" / "research_ledger.sqlite"
CAMPAIGN_ID = "project_xau_phase13_vol_intel_virgin"
NS_PER_DAY = 86_400_000_000_000
THRESHOLDS: tuple[float, ...] = (0.75, 1.0, 1.25, 1.50)


def _compute_vi_sig_from_cache(
    c: np.ndarray,
    vi: dict[str, np.ndarray],
    pos_trend: np.ndarray,
    family: str,
    threshold: float,
) -> np.ndarray:
    """Bit-for-bit identical signal wrapper reusing cached `vi` & `pos_trend`."""
    n = len(c)
    th = max(0.5, min(2.5, float(threshold) if math.isfinite(float(threshold)) else 1.0))
    if family == "vi_vol_squeeze_breakout":
        pos = generate_vol_squeeze_positions(c, vi, lookback=20, rank_thresh=max(0.15, min(0.55, 0.35 * th)), hold_bars=10)
    elif family == "vi_iv_spike_fade":
        pos = generate_iv_spike_fade_positions(c, vi, spike_z=max(1.0, min(2.6, 1.5 * th)), ma_window=20, max_hold=10)
    elif family == "vi_vrp_trend_filter":
        pos = pos_trend
    elif family == "vi_adaptive_vol_hybrid":
        sq = generate_vol_squeeze_positions(c, vi, lookback=20, rank_thresh=max(0.15, min(0.55, 0.35 * th)), hold_bars=10)
        fd = generate_iv_spike_fade_positions(c, vi, spike_z=max(1.0, min(2.6, 1.5 * th)), ma_window=20, max_hold=10)
        blend = 0.60 * pos_trend + 0.25 * sq + 0.15 * fd
        pos = np.where(blend > 0.20, 1.0, np.where(blend < -0.20, -1.0, 0.0))
    else:
        raise ValueError(f"Unknown family: {family}")
    return np.where(pos > 0.5, 1, np.where(pos < -0.5, -1, 0)).astype(np.int8)


def _precompute_vi_trend(bd: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
    o = np.asarray(bd.open, dtype=np.float64)
    h = np.asarray(bd.high, dtype=np.float64)
    l = np.asarray(bd.low, dtype=np.float64)
    c = np.asarray(bd.close, dtype=np.float64)
    n = len(c)
    vi = compute_volatility_intelligence(o, h, l, c, iv_pct_points=None, ann_factor=252.0, rank_window=252)
    fast, slow = 20, 60
    af, as_ = 2.0 / (fast + 1.0), 2.0 / (slow + 1.0)
    ema_f = np.full(n, np.nan, dtype=np.float64)
    ema_s = np.full(n, np.nan, dtype=np.float64)
    if n > 0 and np.isfinite(c[0]):
        ema_f[0] = c[0]
        ema_s[0] = c[0]
    for i in range(1, n):
        if np.isfinite(c[i]):
            ema_f[i] = af * c[i] + (1.0 - af) * (ema_f[i - 1] if np.isfinite(ema_f[i - 1]) else c[i])
            ema_s[i] = as_ * c[i] + (1.0 - as_) * (ema_s[i - 1] if np.isfinite(ema_s[i - 1]) else c[i])
        else:
            ema_f[i] = ema_f[i - 1]
            ema_s[i] = ema_s[i - 1]
    pos_trend = np.zeros(n, dtype=np.float64)
    for i in range(slow, n):
        if vi["vol_regime"][i] == REGIME_CRISIS_EXTREME:
            continue
        if np.isfinite(ema_f[i]) and np.isfinite(ema_s[i]):
            pos_trend[i] = 1.0 if ema_f[i] > ema_s[i] else -1.0
    return vi, pos_trend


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

    target_syms = [s for s in ("BTCUSDT", "ETHUSDT", "XAUUSD") if ASSET_SPECS[s].data_path.exists()]
    disc_cut_did = int(pd.Timestamp("2021-12-31", tz="UTC").value // NS_PER_DAY)
    val_end_did = int(pd.Timestamp("2023-12-31", tz="UTC").value // NS_PER_DAY)
    d_cut_ns = DISCOVERY_END_NS + 86_400_000_000_000

    total_evals = 0
    stage_counts = {
        "total_evals": 0,
        "plateau_candidates": 0,
        "cost_15x_20x_passed": 0,
        "exact_parity_passed": 0,
        "corr_passed": 0,
        "exported_survivors": 0,
    }
    raw_survivors: list[dict[str, Any]] = []
    cached_assets: dict[str, dict[str, Any]] = {}
    per_symbol_summary: dict[str, dict[str, Any]] = {}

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
        print(f"=== [P13:VOL_INTEL:{sym}] {len(b_ts):,} Discovery bars ({first_yr}-2021, {disc_years}y) | min_sh={min_sh:.2f} ===")

        for tf in PART_A_TFS:
            tf_t0 = time.perf_counter()
            bd = htf_ref_disc[tf] if tf in htf_ref_disc else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            if disc_end < 260:
                continue
            vi_cache, pos_trend_cache = _precompute_vi_trend(bd)
            c_bd = np.asarray(bd.close, dtype=np.float64)
            bank = build_feature_bank(
                bd,
                fred_df=fred_df,
                hmm_train_end_idx=max(120, disc_end // 3),
                htf_bars_map=htf_ref_disc,
                fast_intraday=(tf in ("30m", "1H")),
                min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs, sl_groups = _build_p12_sl_bank(bank, spec)
            n_sl = len(sl_specs)
            min_tr = 25 if tf in ("12H", "1D") else 40
            min_yr = int(bd.year[0])
            use_sub_h = b_h if bd.tf_minutes > spec.base_tf_minutes else None
            use_sub_l = b_l if bd.tf_minutes > spec.base_tf_minutes else None
            s_mask = bank.sessions.get("ALL_NON_ROLLOVER", np.ones(len(bd), dtype=bool))
            z_exit = np.zeros(len(bd), dtype=np.int8)

            tf_evals = 0
            for fam in VOL_INTEL_ALPHA_FAMILIES:
                best_cand: dict[str, Any] | None = None
                for thresh in THRESHOLDS:
                    # NOTE: cached vi/pos_trend produces bit-for-bit identical int8 signal to compute_vol_intelligence_alpha
                    base_sig = _compute_vi_sig_from_cache(c_bd, vi_cache, pos_trend_cache, fam, thresh)
                    sig = np.where(s_mask, base_sig, 0).astype(np.int8)
                    sig[:120] = 0
                    if int(np.count_nonzero(sig[:disc_end])) < max(12, min_tr // 2):
                        continue
                    cb = pack_compact_bars(bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=z_exit, sig_exit_short=z_exit)
                    ns = build_next_sig_idx(sig, 0, disc_end)
                    out_s, ann_mat, _ = run_c_fine_micro_sweep(
                        cb, bd.tf_minutes, sig, sl_mat, ex_p_arr, n_exit,
                        ns, spec.cost_model, use_sub_h, use_sub_l, 0, disc_end, min_yr, 2021, True,
                    )
                    n_cfgs = n_sl * n_exit
                    tf_evals += n_cfgs
                    sym_evals += n_cfgs
                    total_evals += n_cfgs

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

                sl_mod, sl_par, sl_lb = best_cand["sl_spec"]
                ep = best_cand["exit_preset"]
                ep_p = dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist)
                base_sig = _compute_vi_sig_from_cache(c_bd, vi_cache, pos_trend_cache, fam, best_cand["threshold"])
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

                ex_disc = run_exact_decimal_backtest(
                    bd, sig, sl_dist, z_exit, z_exit, bank.atr14, bank.regime_id,
                    spec.cost_model, ep_p, use_sub_h, use_sub_l, 0, disc_end, record_trades=False,
                )
                parity_diff = abs(float(ex_disc.total_net_r) - float(c_1x.total_net_r))
                if parity_diff >= 1e-6:
                    print(f"  [PARITY FAIL] {sym} {tf} {fam}: diff={parity_diff:.2e}")
                    continue
                sym_par += 1
                stage_counts["exact_parity_passed"] += 1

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

                best_cand["disc_net_r_1x"] = round(float(ex_disc.total_net_r), 4)
                best_cand["disc_net_r_15x"] = round(float(c_15.total_net_r), 4)
                best_cand["disc_net_r_20x"] = round(float(c_20.total_net_r), 4)
                best_cand["parity_diff_r"] = float(parity_diff)
                best_cand["disc_max_corr_vs_p8"] = round(max_corr_p8, 4)
                raw_survivors.append(best_cand)

            ledger.record_trial_batch(
                campaign_id=CAMPAIGN_ID,
                phase="phase13_vol_intel_virgin",
                timeframe=f"{sym}:{tf}",
                combinatorial_space=str(comb_space),
                unique_genomes=len(VOL_INTEL_ALPHA_FAMILIES) * len(THRESHOLDS),
                exact_backtests=tf_evals,
                runtime_sec=round(time.perf_counter() - tf_t0, 3),
                metadata={"symbol": sym, "tf": tf, "n_sl": n_sl, "n_exit": n_exit, "families": list(VOL_INTEL_ALPHA_FAMILIES)},
            )
            print(f"    [{sym} {tf:3s}] evals={tf_evals:,} | bars={disc_end:,} | {time.perf_counter()-tf_t0:.1f}s")

        per_symbol_summary[sym] = {
            "evals": sym_evals,
            "plateau_candidates": sym_plat,
            "cost_15x_20x_passed": sym_cost,
            "exact_parity_passed": sym_par,
            "corr_passed": sym_corr,
            "elapsed_sec": round(time.perf_counter() - sym_t0, 2),
        }
        print(f"  [{sym}] evals={sym_evals:,} | plat={sym_plat} | cost={sym_cost} | parity={sym_par} | corr_ok={sym_corr}")

    stage_counts["total_evals"] = total_evals
    raw_survivors.sort(key=lambda r: float(r["plateau_score"]), reverse=True)
    locked = raw_survivors[:12]

    evaluated: list[dict[str, Any]] = []
    exported_ids: list[str] = []
    print(f"\n=== [P13 ONE-SHOT VIRGIN OOS] Evaluating {len(locked)} locked GVZ/VRP Discovery survivors ===")
    for cand in locked:
        sym = cand["symbol"]
        tf = cand["timeframe"]
        fam = cand["family"]
        thresh = cand["threshold"]
        sl_mod, sl_par, sl_lb = cand["sl_spec"]
        ep = cand["exit_preset"]
        spec = ASSET_SPECS[sym]
        ca = cached_assets[sym]

        ts_all, o_all, h_all, l_all, c_all, v_all = ca["ts"], ca["o"], ca["h"], ca["l"], ca["c"], ca["v"]
        htf_full = {t: resample_from_m1(ts_all, o_all, h_all, l_all, c_all, v_all, t) for t in ("4H", "1D")}
        bd_full = htf_full[tf] if tf in htf_full else resample_from_m1(ts_all, o_all, h_all, l_all, c_all, v_all, tf)
        disc_end_full = int(np.searchsorted(bd_full.open_ts_ns, DISCOVERY_END_NS, side="right"))
        bank_full = build_feature_bank(
            bd_full,
            fred_df=fred_df,
            hmm_train_end_idx=max(120, disc_end_full // 3),
            htf_bars_map=htf_full,
            fast_intraday=(tf in ("30m", "1H")),
            min_sl_dist=spec.min_sl_dist,
        )
        s_mask_full = bank_full.sessions.get("ALL_NON_ROLLOVER", np.ones(len(bd_full), dtype=bool))
        base_sig, _, _ = compute_vol_intelligence_alpha(bd_full, fam, threshold=thresh)
        sig_full = np.where(s_mask_full, base_sig, 0).astype(np.int8)
        sig_full[:120] = 0
        z_exit_full = np.zeros(len(bd_full), dtype=np.int8)
        sl_full = compute_sl_distance(
            bank_full.bars, sl_mod, sl_par,
            atr_cache=bank_full.atr_cache, regime_id=bank_full.regime_id,
            lookback=sl_lb, min_sl=spec.min_sl_dist,
        )
        ep_p = dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist)
        use_sub_h_full = h_all if bd_full.tf_minutes > spec.base_tf_minutes else None
        use_sub_l_full = l_all if bd_full.tf_minutes > spec.base_tf_minutes else None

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
            f"  [VIRGIN-VI] {sid} | Disc={splits['discovery']['net_r']:+.2f}R ({splits['discovery']['n_trades']}tr) | "
            f"Val22-23={splits['virgin_val_2022_2023']['net_r']:+.2f}R ({splits['virgin_val_2022_2023']['n_trades']}tr) | "
            f"Hold24-26={splits['virgin_holdout_2024_2026']['net_r']:+.2f}R ({splits['virgin_holdout_2024_2026']['n_trades']}tr) | "
            f"DualPos={dual_oos_pos}"
        )

    stage_counts["exported_survivors"] = len(exported_ids)
    n_dual = sum(1 for r in evaluated if r["dual_oos_positive"])
    p12_sum = json.loads((ROOT / "deliverables" / "phase12" / "phase12_validation_summary.json").read_text(encoding="utf-8"))
    cum_trials = int(p12_sum["cumulative_trials_total"]) + total_evals

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "PAPER_ONLY",
        "autonomous_live_mutation_allowed": False,
        "campaign_id": CAMPAIGN_ID,
        "symbols_swept": target_syms,
        "timeframes": list(PART_A_TFS),
        "thresholds": list(THRESHOLDS),
        "families": list(VOL_INTEL_ALPHA_FAMILIES),
        "cumulative_trials_total": cum_trials,
        "stage_counts": stage_counts,
        "dual_oos_positive_count": n_dual,
        "per_symbol_summary": per_symbol_summary,
        "survivors": evaluated,
        "exported_sleeve_ids": exported_ids,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "vol_intel_virgin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Phase 13 — GVZ/VRP Volatility Intelligence Virgin Real-Data Discovery",
        "",
        f"- **Mod**: `PAPER_ONLY` (otonom canlı kod değişikliği kalıcı olarak `False`)",
        f"- **Taranan Varlıklar**: `{target_syms}` | **Aileler**: `{list(VOL_INTEL_ALPHA_FAMILIES)}`",
        f"- **Bu Kampanya Deneme Sayısı**: `{total_evals:,}` | **Kümülatif `N_trials`**: `{cum_trials:,}`",
        f"- **Aşama Özeti**: `{json.dumps(stage_counts)}` | **Çift-OOS Pozitif**: **`{n_dual}/{len(evaluated)}`**",
        "",
        "| Sleeve ID | Varlık | TF | Aile | Disc R (tr) | Virgin Val 22–23 R (tr) | Virgin Hold 24–26 R (tr) | Max Corr | Parity |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if evaluated:
        for s in evaluated:
            sp = s["splits"]
            lines.append(
                f"| `{s['sleeve_id']}` | `{s['symbol']}` | `{s['timeframe']}` | `{s['family']}` | "
                f"{sp['discovery']['net_r']:+.2f} ({sp['discovery']['n_trades']}) | "
                f"{sp['virgin_val_2022_2023']['net_r']:+.2f} ({sp['virgin_val_2022_2023']['n_trades']}) | "
                f"{sp['virgin_holdout_2024_2026']['net_r']:+.2f} ({sp['virgin_holdout_2024_2026']['n_trades']}) | "
                f"{s['disc_max_corr_vs_p8']:.3f} | `{s['parity_diff_r']:.2e}` |"
            )
    else:
        lines.append("| *(0 survivor — filtreler gevşetilmedi)* | — | — | — | — | — | — | — | — |")
    (OUT_DIR / "PHASE13_VOL_INTEL_VIRGIN_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 13 GVZ/VRP DISCOVERY COMPLETE ===")
    print(f"  Evals={total_evals:,} | Survivors={len(evaluated)} | Dual-OOS Positive={n_dual}/{len(evaluated)} | Elapsed={time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
