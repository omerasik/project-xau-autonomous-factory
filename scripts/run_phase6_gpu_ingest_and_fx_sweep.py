"""Phase 6 — Colab GPU v4 Ingest & High-Density Local AVX-512 Discovery Fine-Sweep.

Steps:
  A. Download the latest `gpu_plateau_checkpoints_v4.sqlite` from Google Drive and
     print chunk counts (Round 1 / Round 2+) and total GPU FP32 backtests.
  B. Log TRUE GPU backtests into `artifacts/research_ledger.sqlite` under
     `campaign_id="project_xau_colab_gpu_v4"` idempotently (delta-only, zero double-counting).
  C. Convert top deduplicated GPU 2D plateau hits (up to 40 diverse
     `(symbol, tf, family, lookback, threshold)` hits per asset, sorted by
     `plateau_score` desc) into canonical `StrategyGenome`s stored in
     `artifacts/phase6_gpu_candidates.sqlite` (`CampaignCheckpoint`).
  D. Run a targeted high-density local C AVX-512 Discovery (`<= 2021-12-31 UTC`)
     fine-grid sweep on `("EURUSD", "USDJPY", "USDCAD", "XAUUSD", "SPXUSD", "BCOUSD")`
     across `("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H", "45m")` using
     20 SL x 50 Exit presets across continuous lookbacks (`donchian_breakout`,
     `ema_cross`, `zscore_mr`) plus 14 complementary causal alpha families.
     Checkpoints to `artifacts/phase6_fine_checkpoints.sqlite` and logs under
     `campaign_id="project_xau_phase6_fine"`.
"""

from __future__ import annotations

import copy
import gc
import json
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.backtest.models import ORDER_MARKET, SimParams
from xau_factory.backtest.native_engine import (
    build_next_sig_idx,
    pack_compact_bars,
    pack_params_array,
    run_c_fine_micro_sweep,
)
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS, ResearchLedger
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.exits.take_profit import ExitPreset
from xau_factory.genome.compiler import build_feature_bank, compute_entry_signal
from xau_factory.genome.schema import StrategyGenome, compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.search.plateau_selector import (
    build_plateau_sl_bank,
    select_best_plateau_config,
)

COLAB_V4_FILE_ID = "1aA3B6pQ3yi1rGn8IZhvlLrsOUdutmGlX"
COLAB_V4_LOCAL_DB = ROOT / "artifacts" / "colab_v4_live_checkpoints.sqlite"
GPU_CANDIDATES_DB = ROOT / "artifacts" / "phase6_gpu_candidates.sqlite"
FINE_CKPT_DB = ROOT / "artifacts" / "phase6_fine_checkpoints.sqlite"
LEDGER_DB = ROOT / "artifacts" / "research_ledger.sqlite"

GPU_CAMPAIGN_ID = "project_xau_colab_gpu_v4"
FINE_CAMPAIGN_ID = "project_xau_phase6_fine"

FINE_SYMBOLS: tuple[str, ...] = ("EURUSD", "USDJPY", "USDCAD", "XAUUSD", "SPXUSD", "BCOUSD")
FINE_TFS: tuple[str, ...] = ("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H", "45m")

FILTERS_MAP: dict[str, list[dict[str, Any]]] = {
    "none": [],
    "htf1d": [{"enabled": True, "kind": "htf_trend_align", "tf": "1D"}],
}

COMPLEMENTARY_FAMILIES: tuple[str, ...] = (
    "ichimoku_trend",
    "psar_trend",
    "kalman_trend",
    "kalman_innov_rev",
    "path_sig_momentum",
    "stat_arb_dxy",
    "stat_arb_real_yield",
    "volatility_squeeze_breakout",
    "post_shock_fade",
    "multi_horizon_hurst_switch",
    "vol_adjusted_carry_momentum",
    "macro_rate_trend_breakout",
    "vix_expansion_crisis_trend",
    "cross_horizon_tsmom_volscale",
)


def build_fine_signal_specs() -> list[tuple[str, float, int | None]]:
    """Return `(family, threshold, lookback)` list for the Phase 6 Discovery fine sweep."""
    specs: list[tuple[str, float, int | None]] = []
    for lb in (14, 20, 28, 40, 55, 80, 120, 160):
        specs.append(("donchian_breakout", 1.0, lb))
    for lb in (20, 40, 60, 80, 120):
        specs.append(("ema_cross", 1.0, lb))
    for lb in (14, 20, 40, 80, 120):
        specs.append(("zscore_mr", 2.0, lb))
    for fam in COMPLEMENTARY_FAMILIES:
        specs.append((fam, 1.0, None))
    return specs


def build_fine_exit_grid() -> tuple[list[ExitPreset], list[int]]:
    """Build 50 ordered ExitPresets grouped into 5 contiguous families for 2D plateau selection."""
    presets: list[ExitPreset] = []
    groups: list[int] = []

    # Group 0: Fixed TP (11)
    for r in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0):
        presets.append(ExitPreset(f"fixed_{r}R", SimParams(tp_r=r)))
        groups.append(0)

    # Group 1: Break-Even 1.0/1.5/2.0 x TPs (12)
    for be, tps in (
        (1.0, (2.0, 3.0, 4.0, 6.0)),
        (1.5, (2.5, 3.5, 5.0, 7.0)),
        (2.0, (3.5, 5.0, 7.0, 10.0)),
    ):
        for tp in tps:
            presets.append(
                ExitPreset(f"be{be}_{tp}R", SimParams(tp_r=tp, be_trigger_r=be, be_offset_r=0.05))
            )
            groups.append(1)

    # Group 2: Partial TP 1.0/1.5 + Trail / Fixed TP (8)
    for ptp, trails in ((1.0, (2.0, 3.0)), (1.5, (2.5, 3.5))):
        for tm in trails:
            presets.append(
                ExitPreset(
                    f"ptp{ptp}_50_trail{tm}",
                    SimParams(
                        tp_r=0.0,
                        partial_tp_r=ptp,
                        partial_tp_frac=0.5,
                        be_on_partial=1,
                        be_offset_r=0.05,
                        trail_mult=tm,
                        trail_start_r=0.0,
                    ),
                )
            )
            groups.append(2)
    for ptp, tps in ((1.0, (3.0, 5.0)), (1.5, (4.0, 7.0))):
        for tp in tps:
            presets.append(
                ExitPreset(
                    f"ptp{ptp}_50_{tp}R",
                    SimParams(
                        tp_r=tp,
                        partial_tp_r=ptp,
                        partial_tp_frac=0.5,
                        be_on_partial=1,
                        be_offset_r=0.05,
                    ),
                )
            )
            groups.append(2)

    # Group 3: ATR Trailing (12) — 1.75..4.0 x start_r=(0.0, 0.5)
    for start_r in (0.0, 0.5):
        for tm in (1.75, 2.25, 2.5, 3.0, 3.5, 4.0):
            presets.append(
                ExitPreset(
                    f"trail_{tm}_s{start_r}",
                    SimParams(tp_r=0.0, trail_mult=tm, trail_start_r=start_r),
                )
            )
            groups.append(3)

    # Group 4: Time & Signal Exits (7)
    for mh, tp in ((16, 4.0), (32, 4.0), (48, 5.0), (72, 6.0)):
        presets.append(ExitPreset(f"time_{mh}_tp{tp}R", SimParams(tp_r=tp, max_hold_bars=mh)))
        groups.append(4)
    presets.append(ExitPreset("sig_exit_tp4R", SimParams(tp_r=4.0, use_signal_exit=1)))
    groups.append(4)
    presets.append(ExitPreset("sig_exit_trail2.5", SimParams(tp_r=0.0, trail_mult=2.5, use_signal_exit=1)))
    groups.append(4)
    presets.append(ExitPreset("sig_exit_only", SimParams(tp_r=0.0, use_signal_exit=1)))
    groups.append(4)

    return presets, groups


def _parse_symbol_from_tag(tag: str) -> str:
    parts = tag.split("_")
    for p in parts:
        if p in ASSET_SPECS:
            return p
    return "UNKNOWN"


def gpu_hit_to_genome(hit: dict[str, Any]) -> StrategyGenome:
    """Convert a Colab GPU v4 plateau hit dict into a canonical `StrategyGenome`."""
    sym = str(hit["symbol"])
    tf = str(hit["timeframe"])
    if sym not in ASSET_SPECS:
        raise ValueError(f"Unknown symbol in GPU hit: {sym!r}")
    spec = ASSET_SPECS[sym]
    sp = hit["sig_spec"]
    sl = hit["sl_spec"]
    ep = hit["exit_params"]

    fam = str(sp["family"])
    threshold = float(sp.get("z_thresh", sp.get("threshold", 1.0)))
    entry_model: dict[str, Any] = {"family": fam, "threshold": threshold}
    if sp.get("lookback") is not None:
        entry_model["lookback"] = int(sp["lookback"])

    sl_type_raw = str(sl["type"])
    if sl_type_raw == "atr_mult":
        sl_model = "atr"
    elif sl_type_raw == "pct_close":
        sl_model = "fixed_pct"
    else:
        raise ValueError(f"Unsupported Colab sl_spec type: {sl_type_raw!r}")
    sl_param = float(sl["value"])
    sl_lb = 14

    tp_r = float(ep.get("tp_r", 0.0))
    be_tr = float(ep.get("be_tr", 0.0))
    ptp_r = float(ep.get("ptp_r", 0.0))
    ptp_frac = float(ep.get("ptp_frac", 0.0))
    trail = float(ep.get("trail", 0.0))
    hold = int(ep.get("hold", 0))
    cooldown = int(ep.get("cooldown", 0))
    adir = int(ep.get("allow_dir", 0))
    allow_long = adir != -1
    allow_short = adir != 1
    partial_enabled = (ptp_r > 0.0) and (ptp_frac > 0.0)

    return StrategyGenome(
        entry_model=entry_model,
        math_features={},
        long_conditions={"enabled": allow_long},
        short_conditions={"enabled": allow_short},
        market_regime={"enabled": False},
        timeframe={
            "entry_tf": tf,
            "regime_tf": "1D" if tf in ("1D", "12H", "8H", "6H") else "4H",
            "risk_tf": tf,
        },
        session_filter={"session": "ALL_NON_ROLLOVER"},
        confirmation_filters=[],
        stop_loss_model={"model": sl_model, "param": sl_param, "lookback": sl_lb},
        take_profit_model={"enabled": tp_r > 0.0, "tp_r": tp_r},
        exit_model={
            "be_enabled": be_tr > 0.0,
            "be_trigger_r": be_tr,
            "be_offset_r": 0.05,
            "trail_enabled": trail > 0.0,
            "trail_mult": trail,
            "trail_start_r": 0.0,
            "partial_enabled": partial_enabled,
            "partial_tp_r": ptp_r,
            "partial_tp_frac": ptp_frac,
            "be_on_partial": True,
            "time_enabled": hold > 0,
            "max_hold_bars": hold,
            "use_signal_exit": False,
            "use_regime_exit": False,
        },
        position_management={
            "order_type": int(ORDER_MARKET),
            "order_offset_atr": 0.0,
            "cooldown_bars": cooldown,
        },
        risk_management={
            "initial_capital": 100_000.0,
            "risk_pct": 0.01,
            "leverage": spec.leverage,
            "min_sl_dist": spec.min_sl_dist,
            "symbol": sym,
        },
        adaptation_model={"enabled": False},
    ).finalize()


def ingest_colab_gpu_v4(ledger: ResearchLedger, comb_space: int) -> dict[str, Any]:
    """Steps A-C: Download Colab v4 SQLite, log true eval delta, convert top hits."""
    t0 = time.perf_counter()
    COLAB_V4_LOCAL_DB.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = COLAB_V4_LOCAL_DB.with_suffix(".sqlite.tmp")
    cmd = [
        "gdrive",
        "readonly",
        "download",
        COLAB_V4_FILE_ID,
        "--out",
        str(tmp_db),
    ]
    print(f"[STEP A] Downloading Colab v4 checkpoints: {' '.join(cmd)}")
    downloaded = False
    last_err = ""
    for attempt in range(1, 4):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and tmp_db.exists() and tmp_db.stat().st_size > 0:
            tmp_db.replace(COLAB_V4_LOCAL_DB)
            downloaded = True
            if proc.stdout.strip():
                print(proc.stdout.strip())
            break
        last_err = (proc.stderr or proc.stdout or "").strip()
        if tmp_db.exists():
            tmp_db.unlink()
        if attempt < 3:
            wait_s = 5 * attempt
            print(f"[STEP A] Attempt {attempt} failed ({last_err[:160]}...); retrying in {wait_s}s")
            time.sleep(wait_s)
    if not downloaded:
        if COLAB_V4_LOCAL_DB.exists() and COLAB_V4_LOCAL_DB.stat().st_size > 0:
            print(
                f"[STEP A][WARN] Drive download failed ({last_err[:200]}); "
                f"using existing local snapshot {COLAB_V4_LOCAL_DB} ({COLAB_V4_LOCAL_DB.stat().st_size:,} bytes)."
            )
        else:
            raise RuntimeError(f"Colab v4 Drive download failed and no local snapshot exists: {last_err}")

    with sqlite3.connect(str(COLAB_V4_LOCAL_DB)) as conn:
        rows = conn.execute("SELECT tag, evals, ts, top_json FROM done_tags ORDER BY ts").fetchall()

    chunk_count = len(rows)
    r1_count = sum(1 for tag, *_ in rows if str(tag).startswith("v4r1_"))
    r2_plus_count = chunk_count - r1_count
    total_gpu_evals = sum(int(evals) for _, evals, *_ in rows)
    evals_by_sym: dict[str, int] = defaultdict(int)
    raw_hits: list[dict[str, Any]] = []
    round_counts: Counter[str] = Counter()

    for tag, evals, _ts, top_json in rows:
        tag_s = str(tag)
        prefix = tag_s.split("_", 1)[0]
        round_counts[prefix] += 1
        sym_tag = _parse_symbol_from_tag(tag_s)
        evals_by_sym[sym_tag] += int(evals)
        if top_json:
            hits = json.loads(top_json)
            if isinstance(hits, list):
                raw_hits.extend(hits)

    print(
        f"[STEP A] Chunks={chunk_count} | Round1={r1_count} | Round2+={r2_plus_count} "
        f"| Rounds={dict(sorted(round_counts.items()))} | Total GPU FP32 bt={total_gpu_evals:,} "
        f"| Raw hits={len(raw_hits):,}"
    )

    # Step C conversion first (so unique candidate count is exact for ledger logging)
    raw_hits.sort(key=lambda h: float(h.get("plateau_score", 0.0)), reverse=True)
    seen_div: set[tuple[str, str, str, int | None, float]] = set()
    seen_gids: set[str] = set()
    kept_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    invalid_reasons: Counter[str] = Counter()

    for hit in raw_hits:
        if not all(k in hit for k in ("symbol", "timeframe", "sig_spec", "sl_spec", "exit_params")):
            invalid_reasons["MISSING_FIELDS"] += 1
            continue
        sym = str(hit["symbol"])
        if sym not in ASSET_SPECS:
            invalid_reasons["UNKNOWN_SYMBOL"] += 1
            continue
        if len(kept_by_sym[sym]) >= 40:
            continue

        sp = hit["sig_spec"]
        tf = str(hit["timeframe"])
        fam = str(sp["family"])
        lb = int(sp["lookback"]) if sp.get("lookback") is not None else None
        th = float(sp.get("z_thresh", sp.get("threshold", 1.0)))
        div_key = (sym, tf, fam, lb, round(th, 6))
        if div_key in seen_div:
            continue

        g = gpu_hit_to_genome(hit)
        ok, reason = g.is_valid()
        if not ok:
            invalid_reasons[reason] += 1
            continue

        gid = f"{sym}_{g.genome_id}"
        if gid in seen_gids:
            continue

        seen_div.add(div_key)
        seen_gids.add(gid)

        spec = ASSET_SPECS[sym]
        sl_sp = hit["sl_spec"]
        ep = hit["exit_params"]
        kept_by_sym[sym].append(
            {
                "genome_id": gid,
                "timeframe": tf,
                "family": fam,
                "score": round(float(hit.get("plateau_score", 0.0)), 4),
                "total_net_r": round(float(hit.get("net_r", 0.0)), 3),
                "mean_annual_r": round(float(hit.get("mean_r_yr", 0.0)), 3),
                "sharpe": round(float(hit.get("sharpe_est", 0.0)), 4),
                "max_dd_r": round(float(hit.get("max_dd_r", 0.0)), 3),
                "years_ge_30r": int(hit.get("years_ge_25r", 0)),
                "n_trades": int(hit.get("n_trades", 0)),
                "genome": g.canonical_dict(),
                "metrics": {
                    "symbol": sym,
                    "asset_class": spec.asset_class,
                    "source": "colab_gpu_v4",
                    "sig_source": str(sp.get("source", "native")),
                    "sig_spec": dict(sp),
                    "sl_spec": dict(sl_sp),
                    "gpu_exit_params": dict(ep),
                    "lookback": lb,
                    "threshold": th,
                    "sl_model": g.stop_loss_model["model"],
                    "sl_param": g.stop_loss_model["param"],
                    "plateau_pos_frac": float(hit.get("plateau_pos_frac", 0.0)),
                    "plateau_score": float(hit.get("plateau_score", 0.0)),
                    "years_positive": int(hit.get("years_positive", 0)),
                    "worst_day_r": float(hit.get("worst_day_r", 0.0)),
                },
            }
        )

    gpu_ckpt = CampaignCheckpoint(GPU_CANDIDATES_DB)
    total_kept = 0
    syms_to_store = sorted(set(evals_by_sym.keys()) | set(kept_by_sym.keys()))
    for sym in syms_to_store:
        if sym == "UNKNOWN":
            continue
        rows_sym = kept_by_sym.get(sym, [])
        gpu_ckpt.mark_done(f"gpu_v4_{sym}", "colab_gpu_v4", evals_by_sym.get(sym, 0), rows_sym)
        total_kept += len(rows_sym)

    # Step B: idempotent ledger logging (delta only)
    already = ledger.cumulative_counts(GPU_CAMPAIGN_ID)
    already_bt = already["exact_backtests"]
    already_uniq = already["unique_genomes"]
    delta_bt = total_gpu_evals - already_bt
    delta_uniq = max(0, total_kept - already_uniq)
    dt = time.perf_counter() - t0
    if delta_bt > 0:
        ledger.record_trial_batch(
            GPU_CAMPAIGN_ID,
            "colab_gpu_v4_ingest",
            "multi_tf",
            comb_space,
            delta_uniq,
            delta_bt,
            dt,
            {
                "file_id": COLAB_V4_FILE_ID,
                "chunks": chunk_count,
                "r1_chunks": r1_count,
                "r2_plus_chunks": r2_plus_count,
                "total_gpu_evals": total_gpu_evals,
                "already_logged": already_bt,
                "kept_candidates": total_kept,
                "invalid_skipped": dict(invalid_reasons),
            },
        )
        print(f"[STEP B] Logged delta={delta_bt:,} GPU bt (new total={total_gpu_evals:,}) to {GPU_CAMPAIGN_ID}")
    else:
        print(
            f"[STEP B] Ledger already at {already_bt:,} GPU bt (latest={total_gpu_evals:,}, delta={delta_bt:,}); "
            "no duplicate entry written."
        )

    print(
        f"[STEP C] Stored {total_kept} canonical StrategyGenomes in {GPU_CANDIDATES_DB.name} "
        f"| invalid_skipped={dict(invalid_reasons)}"
    )
    for sym in ALL_SYMBOLS:
        c = len(kept_by_sym.get(sym, []))
        if c or evals_by_sym.get(sym, 0):
            top_s = kept_by_sym[sym][0] if c else None
            info = (
                f"top={top_s['timeframe']} {top_s['family']}(lb={top_s['metrics']['lookback']}) "
                f"plat={top_s['score']:.3f} {top_s['mean_annual_r']:+.2f}R/y tr={top_s['n_trades']}"
                if top_s
                else "NO_HITS"
            )
            print(f"  [GPU:{sym:7s}] evals={evals_by_sym.get(sym, 0):>13,} | kept={c:2d} | {info}")

    return {
        "chunks": chunk_count,
        "r1_chunks": r1_count,
        "r2_plus_chunks": r2_plus_count,
        "total_gpu_evals": total_gpu_evals,
        "delta_logged": max(0, delta_bt),
        "total_kept": total_kept,
        "kept_by_sym": {k: len(v) for k, v in sorted(kept_by_sym.items())},
    }


def run_fine_discovery_sweep(ledger: ResearchLedger, comb_space: int) -> dict[str, Any]:
    """Step D: High-density local C AVX-512 Discovery fine-grid sweep."""
    t0 = time.perf_counter()
    fred_path = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None
    if fred_df is None:
        print("[WARN] fred_macro_causal.parquet missing — macro families using price-only fallbacks!")
    else:
        print(f"[STEP D] Loaded FRED causal table: {fred_df.shape}")

    ckpt = CampaignCheckpoint(FINE_CKPT_DB)
    sig_specs = build_fine_signal_specs()
    ex_presets, ex_groups = build_fine_exit_grid()
    n_exit = len(ex_presets)
    print(
        f"[STEP D] Fine grid: {len(FINE_SYMBOLS)} symbols x {len(FINE_TFS)} TFs | "
        f"{len(sig_specs)} signal specs x 2 sessions x 2 filters x 20 SL x {n_exit} Exit"
    )

    new_bt = 0
    plateaus_by_sym: dict[str, int] = defaultdict(int)
    best_by_sym: dict[str, dict[str, Any]] = {}

    for sym in FINE_SYMBOLS:
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            print(f"[SKIP missing data] {sym}")
            continue
        pending = [tf for tf in FINE_TFS if not ckpt.is_done(f"p6_fine_{sym}_{tf}")]
        if not pending:
            print(f"[SKIP cached] Phase 6 fine sweep done for {sym}")
            continue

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
        ex_p_bound = [
            dc_replace(ep.params, leverage=spec.leverage, min_sl_dist=spec.min_sl_dist)
            for ep in ex_presets
        ]
        ex_p_arr = pack_params_array(ex_p_bound)
        sess_list = list(spec.sessions_for_sweep)[:2]
        print(f"=== [P6:FINE:{sym}] {len(b_ts):,} Discovery bars | disc_years={disc_years} | sess={sess_list} ===")

        for tf in pending:
            chunk_id = f"p6_fine_{sym}_{tf}"
            tf_t0 = time.perf_counter()
            bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
            disc_end = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
            if disc_end < 250:
                ckpt.mark_done(chunk_id, f"p6_fine_{sym}", 0, [])
                continue

            bank = build_feature_bank(
                bd,
                fred_df=fred_df,
                hmm_train_end_idx=max(150, disc_end // 3),
                htf_bars_map=htf_ref,
                min_sl_dist=spec.min_sl_dist,
            )
            sl_mat, sl_specs, sl_groups = build_plateau_sl_bank(bank, spec, compact=False)
            n_sl = len(sl_specs)
            base_rate = (
                2.0 if tf == "1D"
                else (3.5 if tf in ("12H", "8H")
                      else (5.0 if tf in ("6H", "4H")
                            else (6.5 if tf in ("3H", "2H") else 8.0)))
            )
            min_tr = max(25, int(base_rate * disc_years))
            min_yr = int(bd.year[0])
            use_sub_h = b_h if bd.tf_minutes > spec.base_tf_minutes else None
            use_sub_l = b_l if bd.tf_minutes > spec.base_tf_minutes else None

            tf_evals = 0
            tf_top: list[dict[str, Any]] = []
            for fam, th, lb in sig_specs:
                base_sig, ex_l, ex_s = compute_entry_signal(bank, fam, threshold=th, lookback=lb)
                cb = pack_compact_bars(
                    bd, atr=bank.atr14, regime_id=bank.regime_id, sig_exit_long=ex_l, sig_exit_short=ex_s
                )
                sig_warm = max(120, (lb + 5) if lb is not None else 120)
                for sess_name in sess_list:
                    s_mask = bank.sessions.get(sess_name, bank.sessions["ALL_NON_ROLLOVER"])
                    for fkey, fspecs in FILTERS_MAP.items():
                        dl = s_mask.copy()
                        ds = s_mask.copy()
                        for cf in fspecs:
                            if cf["kind"] == "htf_trend_align":
                                ht = bank.htf_trend_by_tf.get(cf["tf"], bank.feats["htf_trend_z"])
                                dl &= ht > 0
                                ds &= ht < 0
                        sig = np.where((base_sig == 1) & dl, 1, np.where((base_sig == -1) & ds, -1, 0)).astype(
                            np.int8
                        )
                        sig[: min(len(sig), sig_warm)] = 0
                        if int(np.count_nonzero(sig[:disc_end])) < max(15, min_tr // 2):
                            continue
                        ns = build_next_sig_idx(sig, 0, disc_end)
                        out_s, ann_mat, _ = run_c_fine_micro_sweep(
                            cb,
                            bd.tf_minutes,
                            sig,
                            sl_mat,
                            ex_p_arr,
                            n_exit,
                            ns,
                            spec.cost_model,
                            use_sub_h,
                            use_sub_l,
                            0,
                            disc_end,
                            min_yr,
                            2021,
                            True,
                        )
                        n_cfgs = n_sl * n_exit
                        tf_evals += n_cfgs
                        plat = select_best_plateau_config(
                            out_s["total_net_r"],
                            out_s["max_dd_r"],
                            out_s["n_trades"],
                            ann_mat,
                            n_sl,
                            n_exit,
                            sl_groups,
                            ex_groups,
                            disc_years=float(disc_years),
                            min_trades=min_tr,
                            min_pos_frac=0.70,
                            min_era_pos=2,
                        )
                        if plat is None:
                            continue
                        sl_mod, sl_par, sl_lb = sl_specs[plat["si"]]
                        ep = ex_presets[plat["ei"]]
                        em: dict[str, Any] = {"family": fam, "threshold": th}
                        if lb is not None:
                            em["lookback"] = lb
                        g = StrategyGenome(
                            entry_model=em,
                            math_features={},
                            long_conditions={"enabled": bool(ep.params.allow_long)},
                            short_conditions={"enabled": bool(ep.params.allow_short)},
                            market_regime={"enabled": False},
                            timeframe={
                                "entry_tf": tf,
                                "regime_tf": "1D" if tf in ("1D", "12H", "8H", "6H") else "4H",
                                "risk_tf": tf,
                            },
                            session_filter={"session": sess_name},
                            confirmation_filters=copy.deepcopy(fspecs),
                            stop_loss_model={"model": sl_mod, "param": sl_par, "lookback": sl_lb},
                            take_profit_model={"enabled": ep.params.tp_r > 0, "tp_r": ep.params.tp_r},
                            exit_model={
                                "be_enabled": ep.params.be_trigger_r > 0,
                                "be_trigger_r": ep.params.be_trigger_r,
                                "be_offset_r": ep.params.be_offset_r,
                                "trail_enabled": ep.params.trail_mult > 0,
                                "trail_mult": ep.params.trail_mult,
                                "trail_start_r": ep.params.trail_start_r,
                                "partial_enabled": ep.params.partial_tp_r > 0,
                                "partial_tp_r": ep.params.partial_tp_r,
                                "partial_tp_frac": ep.params.partial_tp_frac,
                                "be_on_partial": bool(ep.params.be_on_partial),
                                "time_enabled": ep.params.max_hold_bars > 0,
                                "max_hold_bars": ep.params.max_hold_bars,
                                "use_signal_exit": bool(ep.params.use_signal_exit),
                                "use_regime_exit": bool(ep.params.use_regime_exit),
                            },
                            position_management={
                                "order_type": ep.params.order_type,
                                "order_offset_atr": ep.params.order_offset_atr,
                                "cooldown_bars": ep.params.cooldown_bars,
                            },
                            risk_management={
                                "initial_capital": 100_000.0,
                                "risk_pct": 0.01,
                                "leverage": spec.leverage,
                                "min_sl_dist": spec.min_sl_dist,
                                "symbol": sym,
                            },
                            adaptation_model={"enabled": False},
                        ).finalize()
                        ok, _ = g.is_valid()
                        if not ok:
                            continue
                        gid = f"{sym}_{g.genome_id}"
                        tf_top.append(
                            {
                                "genome_id": gid,
                                "timeframe": tf,
                                "family": fam,
                                "score": round(plat["plateau_score"], 4),
                                "total_net_r": round(plat["center_net_r"], 3),
                                "mean_annual_r": round(plat["center_ann_r"], 3),
                                "sharpe": 0.0,
                                "max_dd_r": round(plat["center_mdd_r"], 3),
                                "years_ge_30r": 0,
                                "n_trades": plat["center_trades"],
                                "genome": g.canonical_dict(),
                                "metrics": {
                                    "symbol": sym,
                                    "asset_class": spec.asset_class,
                                    "is_phase6_fine": True,
                                    "lookback": lb,
                                    "threshold": th,
                                    "sl_model": sl_mod,
                                    "sl_param": sl_par,
                                    "exit_preset": ep.name,
                                    "session": sess_name,
                                    "filter": fkey,
                                    "disc_years": disc_years,
                                    "plateau_median_ann_r": plat["plateau_median_ann_r"],
                                    "plateau_q25_ann_r": plat["plateau_q25_ann_r"],
                                    "plateau_pos_frac": plat["plateau_pos_frac"],
                                    "era_pos_count": plat["era_pos_count"],
                                    "min_era_r": plat["min_era_r"],
                                    "yrs_pos": plat["yrs_pos"],
                                },
                            }
                        )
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
            new_bt += tf_evals
            plateaus_by_sym[sym] += len(kept)
            ckpt.mark_done(chunk_id, f"p6_fine_{sym}", tf_evals, kept)
            ledger.record_trial_batch(
                FINE_CAMPAIGN_ID,
                f"fine_sweep_{sym}",
                tf,
                comb_space,
                len(kept),
                tf_evals,
                dt,
                {
                    "symbol": sym,
                    "n_signals": len(sig_specs),
                    "n_sl": n_sl,
                    "n_exit": n_exit,
                    "plateaus_found": len(kept),
                },
            )
            bs = (
                f"{kept[0]['family']}(lb={kept[0]['metrics']['lookback']}) "
                f"{kept[0]['mean_annual_r']:+.2f}R/y q25={kept[0]['metrics']['plateau_q25_ann_r']:+.2f} "
                f"eras={kept[0]['metrics']['era_pos_count']}/3"
                if kept
                else "NO_PLATEAU"
            )
            print(f"  [{sym:7s} {tf:3s}] {tf_evals:,} bt in {dt:.1f}s | kept={len(kept):2d} | {bs}")
            del bd, bank, sl_mat
            gc.collect()
        del b_ts, b_o, b_h, b_l, b_c, b_v, htf_ref
        gc.collect()

    # Summarize all stored candidates per asset (works across resumed runs too)
    total_evals_ckpt = ckpt.total_evals()
    with sqlite3.connect(str(FINE_CKPT_DB)) as conn:
        rows = conn.execute(
            "SELECT phase, timeframe, family, score, mean_annual_r, n_trades, metrics_json "
            "FROM candidates ORDER BY score DESC"
        ).fetchall()
    counts_all: Counter[str] = Counter()
    for phase, tf, fam, score, ann_r, n_tr, m_json in rows:
        m = json.loads(m_json)
        sym = str(m.get("symbol", phase.replace("p6_fine_", "")))
        counts_all[sym] += 1
        if sym not in best_by_sym:
            best_by_sym[sym] = {
                "tf": tf,
                "family": fam,
                "lookback": m.get("lookback"),
                "score": score,
                "mean_annual_r": ann_r,
                "q25": m.get("plateau_q25_ann_r"),
                "era_pos": m.get("era_pos_count"),
                "n_trades": n_tr,
                "exit_preset": m.get("exit_preset"),
                "sl_model": m.get("sl_model"),
                "sl_param": m.get("sl_param"),
            }

    print(
        f"=== PHASE 6 FINE SWEEP COMPLETE: new_bt={new_bt:,} | total_ckpt_bt={total_evals_ckpt:,} "
        f"in {time.perf_counter()-t0:.1f}s ==="
    )
    for sym in FINE_SYMBOLS:
        b = best_by_sym.get(sym)
        if b:
            print(
                f"  [FINE:{sym:7s}] plateaus={counts_all[sym]:3d} | "
                f"best={b['tf']} {b['family']}(lb={b['lookback']}) {b['mean_annual_r']:+.2f}R/y "
                f"q25={b['q25']:+.2f} eras={b['era_pos']}/3 tr={b['n_trades']} "
                f"sl={b['sl_model']}({b['sl_param']}) ex={b['exit_preset']}"
            )
        else:
            print(f"  [FINE:{sym:7s}] plateaus=  0 | NO_PLATEAU")

    return {
        "new_bt": new_bt,
        "total_ckpt_bt": total_evals_ckpt,
        "plateaus_by_sym": dict(counts_all),
        "best_by_sym": best_by_sym,
    }


def main() -> None:
    t0 = time.perf_counter()
    ledger = ResearchLedger(LEDGER_DB)
    comb_space = compute_combinatorial_space_size()

    gpu_summary = ingest_colab_gpu_v4(ledger, comb_space)
    fine_summary = run_fine_discovery_sweep(ledger, comb_space)

    gpu_cum = ledger.cumulative_counts(GPU_CAMPAIGN_ID)
    fine_cum = ledger.cumulative_counts(FINE_CAMPAIGN_ID)
    print(
        f"=== PHASE 6 SUMMARY ({time.perf_counter()-t0:.1f}s) ===\n"
        f"  Ledger {GPU_CAMPAIGN_ID}: {gpu_cum}\n"
        f"  Ledger {FINE_CAMPAIGN_ID}: {fine_cum}\n"
        f"  GPU kept={gpu_summary['total_kept']} ({gpu_summary['kept_by_sym']})\n"
        f"  Fine plateaus={fine_summary['plateaus_by_sym']}"
    )


if __name__ == "__main__":
    main()
