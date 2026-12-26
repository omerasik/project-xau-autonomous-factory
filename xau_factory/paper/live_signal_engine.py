"""Dynamic Live Signal & Alert Engine (PAPER_ONLY) for Project XAU.

Evaluates the active WFO roster (e.g. Phase 8 2026 16-sleeve portfolio) using
the exact dynamic `PHASE8_WFO_COV_EXP3` router state (FRED macro regime,
20d/60d covariance vol_scale, recovery-aware CompDD brake, EXP3 weights) and
emits exact ENTRY / STOP LOSS / TAKE PROFIT / TRAIL / DYNAMIC RISK ($) order
cards and JSON alert payloads for PAPER_ONLY / TradingView / webhook workflows.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase8_wfo_engine import simulate_causal_wfo_cov_exp3_p8
from xau_factory.backtest.models import BacktestResult
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS
from xau_factory.data.timeframes import BarData, resample_from_m1
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.portfolio.prop_portfolio import (
    align_sleeve_daily_returns,
    fit_inv_vol_weights_discovery,
    get_sleeve_start_days,
)


@dataclass(slots=True)
class LiveSleeveSignal:
    sleeve_id: str
    symbol: str
    asset_class: str
    timeframe: str
    family: str
    bar_ts_utc: str
    action: str  # "LONG", "SHORT", "FLAT"
    entry_ref_price: float
    stop_loss_price: float | None
    sl_distance: float
    take_profit_price: float | None
    tp_r: float
    be_trigger_r: float
    partial_tp_r: float
    partial_tp_frac: float
    trail_atr_mult: float
    max_hold_bars: int
    dynamic_weight_pct: float
    dynamic_risk_usd: float
    position_units: float
    last_signal_action: str
    last_signal_ts_utc: str
    last_signal_entry_ref: float | None
    last_signal_sl: float | None
    last_signal_tp: float | None
    alert_message: str


def _ts_ns_to_iso(ts_ns: int) -> str:
    return datetime.fromtimestamp(int(ts_ns) // 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def build_sleeve_signal_from_arrays(
    genome: StrategyGenome,
    bars: BarData,
    sig_dir: np.ndarray,
    sl_dist: np.ndarray,
    params: Any,
    dynamic_weight: float,
    eff_scale: float,
    capital_usd: float = 100_000.0,
    base_risk_pct: float = 0.01,
) -> LiveSleeveSignal:
    """Compute exact latest-bar dynamic signal & order levels from compiled arrays."""
    n = len(bars)
    if n < 2:
        raise ValueError("Need at least 2 bars to evaluate closed-bar signal")
    idx = n - 1
    sym = str(genome.risk_management.get("symbol", "XAUUSD"))
    asset_class = ASSET_SPECS[sym].asset_class if sym in ASSET_SPECS else "Other"
    tf = str(genome.timeframe.get("entry_tf", "4H"))
    fam = str(genome.entry_model.get("family", ""))

    px = float(bars.close[idx])
    sd = float(sl_dist[idx]) if np.isfinite(sl_dist[idx]) else 0.0
    sd = max(sd, float(genome.risk_management.get("min_sl_dist", 1e-6)))
    raw_sig = int(sig_dir[idx])
    action = "LONG" if raw_sig == 1 else ("SHORT" if raw_sig == -1 else "FLAT")

    tp_r = float(params.tp_r)
    be_tr = float(params.be_trigger_r)
    ptp_r = float(params.partial_tp_r)
    ptp_frac = float(params.partial_tp_frac)
    trail_m = float(params.trail_mult)
    max_h = int(params.max_hold_bars)

    dyn_risk_usd = float(capital_usd * base_risk_pct * max(dynamic_weight, 0.0) * max(eff_scale, 0.0))
    units = (dyn_risk_usd / sd) if (sd > 1e-12 and raw_sig != 0) else 0.0

    sl_px = (px - raw_sig * sd) if raw_sig != 0 else None
    tp_px = (px + raw_sig * tp_r * sd) if (raw_sig != 0 and tp_r > 0.0) else None

    # Find most recent non-zero signal on closed history for transparency
    nz = np.flatnonzero(sig_dir != 0)
    if len(nz) > 0:
        li = int(nz[-1])
        ld = int(sig_dir[li])
        lpx = float(bars.close[li])
        lsd = max(float(sl_dist[li]) if np.isfinite(sl_dist[li]) else sd, 1e-9)
        last_act = "LONG" if ld == 1 else "SHORT"
        last_ts = _ts_ns_to_iso(int(bars.close_ts_ns[li]))
        last_sl = round(lpx - ld * lsd, 5)
        last_tp = round(lpx + ld * tp_r * lsd, 5) if tp_r > 0.0 else None
        last_ref = round(lpx, 5)
    else:
        last_act, last_ts, last_ref, last_sl, last_tp = "NONE", "N/A", None, None, None

    bar_ts = _ts_ns_to_iso(int(bars.close_ts_ns[idx]))
    if raw_sig != 0:
        tp_txt = f"{tp_px:.5f} ({tp_r:.2f}R)" if tp_px is not None else f"TRAIL {trail_m:.2f}xATR"
        alert = (
            f"[PAPER_ONLY] {action} {sym} ({tf} {fam}) @ ~{px:.5f} | "
            f"SL={sl_px:.5f} (dist={sd:.5f}) | TP={tp_txt} | "
            f"Risk=${dyn_risk_usd:.2f} (w={dynamic_weight*100:.2f}%, scale={eff_scale:.2f}x)"
        )
    else:
        alert = (
            f"[PAPER_ONLY] FLAT {sym} ({tf} {fam}) @ {px:.5f} | "
            f"Son sinyal: {last_act} ({last_ts} @ {last_ref})"
        )

    return LiveSleeveSignal(
        sleeve_id=f"{sym}_{genome.genome_id}",
        symbol=sym,
        asset_class=asset_class,
        timeframe=tf,
        family=fam,
        bar_ts_utc=bar_ts,
        action=action,
        entry_ref_price=round(px, 5),
        stop_loss_price=round(sl_px, 5) if sl_px is not None else None,
        sl_distance=round(sd, 5),
        take_profit_price=round(tp_px, 5) if tp_px is not None else None,
        tp_r=round(tp_r, 3),
        be_trigger_r=round(be_tr, 2),
        partial_tp_r=round(ptp_r, 2),
        partial_tp_frac=round(ptp_frac, 2),
        trail_atr_mult=round(trail_m, 2),
        max_hold_bars=max_h,
        dynamic_weight_pct=round(dynamic_weight * 100.0, 2),
        dynamic_risk_usd=round(dyn_risk_usd, 2),
        position_units=round(units, 4),
        last_signal_action=last_act,
        last_signal_ts_utc=last_ts,
        last_signal_entry_ref=last_ref,
        last_signal_sl=last_sl,
        last_signal_tp=last_tp,
        alert_message=alert,
    )


def generate_phase8_live_signals(
    root_dir: Path,
    capital_usd: float = 100_000.0,
    fetch_live: bool = False,
) -> dict[str, Any]:
    """Compute live dynamic Phase 8 2026 portfolio state + exact per-sleeve signals."""
    from xau_factory.paper.live_data_fetcher import fetch_binance_15m_tail, fetch_yahoo_tail, merge_tail_bars

    summary_path = root_dir / "deliverables" / "phase8" / "phase8_validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    w26 = [a for a in summary["wfo_audits"] if int(a["year"]) == 2026][0]
    active_ids: list[str] = list(w26["selected"])

    fred_path = root_dir / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None

    genomes: dict[str, StrategyGenome] = {}
    by_sym: dict[str, list[str]] = {}
    for sid in active_ids:
        gp = root_dir / "deliverables" / "phase8" / "sleeves" / sid / "genome.json"
        g = StrategyGenome.from_dict(json.loads(gp.read_text(encoding="utf-8"))).finalize()
        genomes[sid] = g
        sym = str(g.risk_management["symbol"])
        by_sym.setdefault(sym, []).append(sid)

    c_res_map: dict[str, BacktestResult] = {}
    sleeve_classes: dict[str, str] = {}
    compiled_cache: dict[str, tuple[BarData, np.ndarray, np.ndarray, Any]] = {}
    live_bars_added: dict[str, int] = {}

    for sym, sids in by_sym.items():
        spec = ASSET_SPECS[sym]
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        if fetch_live:
            last_ms = int(raw["ts_ns"].iloc[-1]) // 1_000_000 + 1
            tail = fetch_binance_15m_tail(sym, last_ms) if sym in ("BTCUSDT", "ETHUSDT") else fetch_yahoo_tail(sym)
            raw, n_new = merge_tail_bars(raw, tail)
            live_bars_added[sym] = n_new
        b_ts = raw["ts_ns"].to_numpy(np.int64)
        b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64)
        b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64)
        b_v = raw["volume"].to_numpy(np.float64)
        del raw

        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        banks_cache: dict[str, Any] = {}
        for sid in sids:
            g = genomes[sid]
            tf = str(g.timeframe["entry_tf"])
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                banks_cache[tf] = build_feature_bank(
                    bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3),
                    htf_bars_map=htf_ref, min_sl_dist=spec.min_sl_dist,
                )
            bank = banks_cache[tf]
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
            sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None
            cc = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False)
            c_res_map[sid] = cc
            sleeve_classes[sid] = spec.asset_class
            compiled_cache[sid] = (bank.bars, sig, sl, params)

    daily_df = align_sleeve_daily_returns(c_res_map, mask_pre_start=False)
    starts = get_sleeve_start_days(c_res_map)
    w0 = fit_inv_vol_weights_discovery(align_sleeve_daily_returns(c_res_map, mask_pre_start=True), active_ids)
    sched = [(int(daily_df.index[0]), active_ids, w0)]

    router_res = simulate_causal_wfo_cov_exp3_p8(
        daily_df, sched, starts, fred_df, sleeve_classes,
        eta=5.0, target_ann_vol=0.285, max_scale=6.8, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
    )

    last_w = router_res["weight_history"].iloc[-1].to_dict()
    last_scale = float(router_res["scales"][-1])
    last_macro = str(router_res["macro_regime_history"][-1])
    eq_c = router_res["equity_comp"]
    pk_c = np.maximum.accumulate(eq_c)
    cur_comp_dd_pct = float((pk_c[-1] - eq_c[-1]) / max(pk_c[-1], 1e-9) * 100.0)

    signals: list[dict[str, Any]] = []
    for sid in active_ids:
        bars, sig, sl, params = compiled_cache[sid]
        s_obj = build_sleeve_signal_from_arrays(
            genomes[sid], bars, sig, sl, params,
            dynamic_weight=float(last_w.get(sid, 0.0)),
            eff_scale=last_scale,
            capital_usd=capital_usd,
        )
        signals.append(asdict(s_obj))

    signals.sort(key=lambda x: (0 if x["action"] != "FLAT" else 1, -x["dynamic_weight_pct"]))

    return {
        "mode": "PAPER_ONLY",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "capital_usd": float(capital_usd),
        "portfolio_state": {
            "router": "PHASE8_WFO_COV_EXP3",
            "macro_regime": last_macro,
            "portfolio_scale": round(last_scale, 3),
            "current_comp_dd_pct": round(cur_comp_dd_pct, 2),
            "n_active_sleeves": len(active_ids),
            "n_live_entries_now": sum(1 for s in signals if s["action"] != "FLAT"),
        },
        "signals": signals,
    }
