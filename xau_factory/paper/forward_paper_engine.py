"""Hard-locked PAPER_ONLY Forward Paper Trading & Recent Replay Tracker.

Tracks BOTH:
  - Currently open forward paper positions (`open_positions`) with live mark-to-market
    unrealized R and USD PnL, exact SL, TP, risk USD, EXP3 weight, and live quote.
  - Recent closed paper trades (`recent_closed_trades`) over the trailing window
    (`lookback_days_recent`, default 60 days) up to the newest closed live bar.
  - Active 16 Champion live signal cards (`signal_cards`) merged with Phase 11
    decay-health status (`HEALTHY`, `WATCH`, `PROBATION_DEMOTE_REVIEW`).
  - Up to 4 shadow-forward dual-OOS pilot sleeves (`SHADOW_PILOT`) from Phase 12/13.

LIVE TRADING IS PERMANENTLY BLOCKED: passing `live=True` raises `RuntimeError`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase8_wfo_engine import simulate_causal_wfo_cov_exp3_p8
from xau_factory.backtest.models import BacktestResult, CostModel
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.asset_registry import ASSET_SPECS
from xau_factory.data.splits import DISCOVERY_END_NS
from xau_factory.data.timeframes import BarData, resample_from_m1
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.paper.live_data_fetcher import (
    fetch_binance_15m_tail,
    fetch_yahoo_tail,
    merge_tail_bars,
)
from xau_factory.paper.live_signal_engine import (
    build_live_governance_and_regime_card,
    build_sleeve_signal_from_arrays,
)
from xau_factory.portfolio.prop_portfolio import (
    align_sleeve_daily_returns,
    fit_inv_vol_weights_discovery,
    get_sleeve_start_days,
)

MODE = "PAPER_ONLY"
ALLOW_LIVE_ORDERS = False
NS_PER_DAY = 86_400_000_000_000


def _ts_iso(ts_ns: int) -> str:
    return datetime.fromtimestamp(int(ts_ns) // 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _track_recent_paper_positions(
    bars: BarData,
    sig_dir: np.ndarray,
    sl_dist: np.ndarray,
    params: Any,
    cost_model: CostModel,
    sleeve_id: str,
    symbol: str,
    asset_class: str,
    timeframe: str,
    family: str,
    role: str,
    dynamic_weight: float,
    eff_scale: float,
    capital_usd: float,
    base_risk_pct: float,
    lookback_days_recent: int = 60,
    atr: np.ndarray | None = None,
    sig_exit_long: np.ndarray | None = None,
    sig_exit_short: np.ndarray | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Causal bar-by-bar forward paper position tracker honoring SL/TP/BE/ATR-Trail/Time/Signal exits."""
    n = len(bars)
    if n < 3:
        return None, []

    last_ts = int(bars.close_ts_ns[n - 1])
    warmup_cut_ns = last_ts - (lookback_days_recent + 60) * NS_PER_DAY
    display_cut_ns = last_ts - lookback_days_recent * NS_PER_DAY
    start_b = max(1, int(np.searchsorted(bars.open_ts_ns, warmup_cut_ns, side="left")))

    risk_usd_alloc = float(capital_usd * base_risk_pct * max(dynamic_weight, 0.0) * max(eff_scale, 0.0))
    if risk_usd_alloc <= 0.0:
        risk_usd_alloc = float(capital_usd * base_risk_pct * 0.05)

    pos: dict[str, Any] | None = None
    closed: list[dict[str, Any]] = []
    min_sl = float(max(params.min_sl_dist, 1e-9))
    trail_m = float(params.trail_mult)
    trail_start = float(params.trail_start_r)
    use_sig_exit = bool(params.use_signal_exit)

    for b in range(start_b, n):
        o = float(bars.open[b])
        h = float(bars.high[b])
        l = float(bars.low[b])
        c = float(bars.close[b])
        hr = int(bars.hour_utc[b])
        bts = int(bars.open_ts_ns[b])

        if pos is None:
            ds = int(sig_dir[b - 1])
            sd = float(sl_dist[b - 1]) if np.isfinite(sl_dist[b - 1]) else 0.0
            if ds != 0 and sd > 0.0:
                sd = max(sd, min_sl)
                ec = cost_model.half_spread_at_px(hr, o) + cost_model.slippage_at_px(o) + cost_model.half_comm_at_px(o)
                xc_est = cost_model.half_spread_at_px(12, o) + cost_model.slippage_at_px(o) + cost_model.half_comm_at_px(o)
                risk_unit = sd + ec + xc_est
                units = risk_usd_alloc / max(risk_unit, 1e-9)
                sl_px = o - ds * sd
                tp_px = (o + ds * float(params.tp_r) * sd) if float(params.tp_r) > 0.0 else None
                pos = {
                    "dir": ds,
                    "entry_bar": b,
                    "entry_ts_ns": bts,
                    "entry_price": o,
                    "sl_dist": sd,
                    "cur_sl": sl_px,
                    "init_sl": sl_px,
                    "tp_px": tp_px,
                    "best_px": o,
                    "risk_unit": risk_unit,
                    "risk_usd": risk_usd_alloc,
                    "units": units,
                    "entry_cost": ec * units,
                    "be_moved": False,
                    "trail_moved": False,
                }

        if pos is not None:
            d = pos["dir"]
            exit_px: float | None = None
            reason = ""
            is_sl = True

            if d > 0:
                if l <= pos["cur_sl"]:
                    exit_px = min(o, pos["cur_sl"])
                    reason = "TRAILING_STOP" if pos["trail_moved"] else ("BREAKEVEN" if pos["be_moved"] else "STOP_LOSS")
                elif pos["tp_px"] is not None and h >= pos["tp_px"]:
                    exit_px = max(o, pos["tp_px"])
                    reason = "TAKE_PROFIT"
                    is_sl = False
            else:
                if h >= pos["cur_sl"]:
                    exit_px = max(o, pos["cur_sl"])
                    reason = "TRAILING_STOP" if pos["trail_moved"] else ("BREAKEVEN" if pos["be_moved"] else "STOP_LOSS")
                elif pos["tp_px"] is not None and l <= pos["tp_px"]:
                    exit_px = min(o, pos["tp_px"])
                    reason = "TAKE_PROFIT"
                    is_sl = False

            if exit_px is None and use_sig_exit:
                if (d > 0 and sig_exit_long is not None and int(sig_exit_long[b]) != 0) or (
                    d < 0 and sig_exit_short is not None and int(sig_exit_short[b]) != 0
                ):
                    exit_px = c
                    reason = "SIGNAL_EXIT"
                    is_sl = False

            if exit_px is None and int(params.max_hold_bars) > 0 and (b - pos["entry_bar"]) >= int(params.max_hold_bars):
                exit_px = c
                reason = "TIME_EXIT"
                is_sl = False

            if exit_px is None:
                # Update favorable excursion, BE, and causal ATR trailing stop at close for next bar
                if d > 0:
                    if h > pos["best_px"]:
                        pos["best_px"] = h
                    fav = pos["best_px"] - pos["entry_price"]
                else:
                    if l < pos["best_px"]:
                        pos["best_px"] = l
                    fav = pos["entry_price"] - pos["best_px"]

                if float(params.be_trigger_r) > 0.0 and not pos["be_moved"] and fav >= float(params.be_trigger_r) * pos["sl_dist"]:
                    cand_be = pos["entry_price"] + d * float(params.be_offset_r) * pos["sl_dist"]
                    if (d > 0 and cand_be > pos["cur_sl"]) or (d < 0 and cand_be < pos["cur_sl"]):
                        pos["cur_sl"] = cand_be
                        pos["be_moved"] = True

                if trail_m > 0.0 and atr is not None and np.isfinite(atr[b]) and fav >= trail_start * pos["sl_dist"]:
                    t_dist = trail_m * float(atr[b])
                    cand_tr = (pos["best_px"] - t_dist) if d > 0 else (pos["best_px"] + t_dist)
                    if (d > 0 and cand_tr > pos["cur_sl"]) or (d < 0 and cand_tr < pos["cur_sl"]):
                        pos["cur_sl"] = cand_tr
                        pos["trail_moved"] = True

            if exit_px is not None:
                xc = (
                    cost_model.half_spread_at_px(hr, exit_px)
                    + cost_model.half_comm_at_px(exit_px)
                    + (cost_model.slippage_at_px(exit_px) if is_sl else 0.0)
                ) * pos["units"]
                tot_cost = pos["entry_cost"] + xc
                pnl = (exit_px - pos["entry_price"]) * d * pos["units"] - tot_cost
                r_val = pnl / max(pos["risk_usd"], 1e-9)
                close_ts_ns = int(bars.close_ts_ns[b])
                if close_ts_ns >= display_cut_ns:
                    closed.append({
                        "sleeve_id": sleeve_id,
                        "role": role,
                        "symbol": symbol,
                        "asset_class": asset_class,
                        "timeframe": timeframe,
                        "family": family,
                        "direction": "LONG" if d > 0 else "SHORT",
                        "entry_ts_utc": _ts_iso(pos["entry_ts_ns"]),
                        "exit_ts_utc": _ts_iso(close_ts_ns),
                        "entry_price": round(pos["entry_price"], 5),
                        "exit_price": round(exit_px, 5),
                        "stop_loss": round(pos["init_sl"], 5),
                        "take_profit": round(pos["tp_px"], 5) if pos["tp_px"] is not None else None,
                        "realized_r": round(r_val, 4),
                        "risk_usd_base": round(pos["risk_usd"], 2),
                        "net_pnl_usd_base": round(pnl, 2),
                        "exit_reason": reason,
                        "hold_bars": int(b - pos["entry_bar"]),
                        "status": "CLOSED_RECENT_PAPER",
                    })
                pos = None

    open_pos: dict[str, Any] | None = None
    if pos is not None:
        cur_px = float(bars.close[n - 1])
        d = pos["dir"]
        gross_pnl = (cur_px - pos["entry_price"]) * d * pos["units"]
        mtm_pnl = gross_pnl - pos["entry_cost"]
        mtm_r = mtm_pnl / max(pos["risk_usd"], 1e-9)
        open_pos = {
            "sleeve_id": sleeve_id,
            "role": role,
            "symbol": symbol,
            "asset_class": asset_class,
            "timeframe": timeframe,
            "family": family,
            "direction": "LONG" if d > 0 else "SHORT",
            "entry_ts_utc": _ts_iso(pos["entry_ts_ns"]),
            "current_bar_utc": _ts_iso(int(bars.close_ts_ns[n - 1])),
            "entry_price": round(pos["entry_price"], 5),
            "current_price": round(cur_px, 5),
            "stop_loss": round(pos["cur_sl"], 5),
            "take_profit": round(pos["tp_px"], 5) if pos["tp_px"] is not None else None,
            "risk_usd_base": round(pos["risk_usd"], 2),
            "units": round(pos["units"], 4),
            "dynamic_weight_pct": round(dynamic_weight * 100.0, 2),
            "unrealized_r": round(mtm_r, 4),
            "unrealized_pnl_usd_base": round(mtm_pnl, 2),
            "hold_bars": int((n - 1) - pos["entry_bar"]),
            "be_moved": bool(pos["be_moved"]),
            "trail_moved": bool(pos["trail_moved"]),
            "status": "OPEN_FORWARD",
        }

    return open_pos, closed


def _load_pilot_sleeves(repo_root: Path, max_pilots: int = 4) -> list[tuple[str, str, Path]]:
    """Select up to `max_pilots` dual-OOS-positive Phase 12/13 virgin sleeves for shadow forward tracking."""
    candidates: list[tuple[float, str, str, Path]] = []
    p12_path = repo_root / "deliverables" / "phase12" / "phase12_validation_summary.json"
    if p12_path.exists():
        p12 = json.loads(p12_path.read_text(encoding="utf-8"))
        for s in p12.get("part_a_virgin_discovery", {}).get("survivors", []):
            sp = s.get("splits", {})
            v_r = float(sp.get("virgin_val_2022_2023", {}).get("net_r", -1.0))
            h_r = float(sp.get("virgin_holdout_2024_2026", {}).get("net_r", -1.0))
            if v_r > 0.0 and h_r > 0.0:
                gp = repo_root / "deliverables" / "phase12" / "virgin_sleeves" / s["sleeve_id"] / "genome.json"
                if gp.exists():
                    candidates.append((v_r + h_r, s["sleeve_id"], "SHADOW_PILOT_P12", gp))
    p13_path = repo_root / "deliverables" / "phase13" / "vol_intel_virgin_summary.json"
    if p13_path.exists():
        p13 = json.loads(p13_path.read_text(encoding="utf-8"))
        for s in p13.get("survivors", []):
            if s.get("dual_oos_positive"):
                sp = s.get("splits", {})
                v_r = float(sp.get("virgin_val_2022_2023", {}).get("net_r", 0.0))
                h_r = float(sp.get("virgin_holdout_2024_2026", {}).get("net_r", 0.0))
                gp = repo_root / "deliverables" / "phase13" / "virgin_sleeves" / s["sleeve_id"] / "genome.json"
                if gp.exists():
                    candidates.append((v_r + h_r, s["sleeve_id"], "SHADOW_PILOT_P13_VI", gp))
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [(sid, role, gp) for _, sid, role, gp in candidates[:max_pilots]]


def _persist_ledger(ledger_db: Path, snapshot: dict[str, Any]) -> None:
    ledger_db.parent.mkdir(parents=True, exist_ok=True)
    st = snapshot["portfolio_state"]
    gov = snapshot["governance_card"]
    with sqlite3.connect(str(ledger_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS forward_heartbeats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                mode TEXT NOT NULL,
                capital_usd REAL NOT NULL,
                macro_regime TEXT NOT NULL,
                dominant_regime TEXT NOT NULL,
                portfolio_scale REAL NOT NULL,
                comp_dd_pct REAL NOT NULL,
                n_open_positions INTEGER NOT NULL,
                n_live_entries INTEGER NOT NULL,
                n_recent_closed INTEGER NOT NULL,
                kill_switch TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS forward_open_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                sleeve_id TEXT NOT NULL,
                role TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL,
                unrealized_r REAL NOT NULL,
                unrealized_pnl_usd REAL NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO forward_heartbeats (ts_utc, mode, capital_usd, macro_regime, dominant_regime, "
            "portfolio_scale, comp_dd_pct, n_open_positions, n_live_entries, n_recent_closed, kill_switch) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                snapshot["generated_utc"], MODE, snapshot["capital_usd"],
                st["macro_regime"], gov["dominant_regime"], st["portfolio_scale"],
                st["current_comp_dd_pct"], len(snapshot["open_positions"]),
                st["n_live_entries_now"], len(snapshot["recent_closed_trades"]),
                gov["kill_switch_status"],
            ),
        )
        for op in snapshot["open_positions"]:
            conn.execute(
                "INSERT INTO forward_open_snapshots (ts_utc, sleeve_id, role, symbol, direction, "
                "entry_price, current_price, stop_loss, take_profit, unrealized_r, unrealized_pnl_usd) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    snapshot["generated_utc"], op["sleeve_id"], op["role"], op["symbol"],
                    op["direction"], op["entry_price"], op["current_price"], op["stop_loss"],
                    op["take_profit"], op["unrealized_r"], op["unrealized_pnl_usd_base"],
                ),
            )


def run_forward_paper_snapshot(
    repo_root: Path,
    capital_usd: float = 100_000.0,
    base_risk_pct: float = 0.01,
    fetch_live: bool = True,
    lookback_days_recent: int = 60,
    live: bool = False,
) -> dict[str, Any]:
    """Run live/closed-bar PAPER_ONLY forward paper tracking for 16 Champions + top shadow pilots."""
    if live:
        raise RuntimeError(
            "LIVE_TRADING_BLOCKED: Real-money order transmission is permanently disabled. "
            "Project XAU runs strictly in PAPER_ONLY mode."
        )

    summary_path = repo_root / "deliverables" / "phase8" / "phase8_validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    w26 = [a for a in summary["wfo_audits"] if int(a["year"]) == 2026][0]
    active_ids: list[str] = list(w26["selected"])

    fred_path = repo_root / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_path) if fred_path.exists() else None

    reg_path = repo_root / "deliverables" / "phase11" / "champion_challenger_registry.json"
    health_map: dict[str, dict[str, Any]] = {}
    if reg_path.exists():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        ac_raw = reg.get("ACTIVE_CHAMPIONS", {})
        if isinstance(ac_raw, dict):
            for sid_k, ch in ac_raw.items():
                health_map[str(ch.get("sleeve_id", sid_k))] = ch
        elif isinstance(ac_raw, list):
            for ch in ac_raw:
                health_map[str(ch["sleeve_id"])] = ch

    pilots = _load_pilot_sleeves(repo_root, max_pilots=4)

    all_entries: list[tuple[str, str, StrategyGenome]] = []
    by_sym: dict[str, list[str]] = {}
    entry_meta: dict[str, tuple[str, StrategyGenome]] = {}

    for sid in active_ids:
        gp = repo_root / "deliverables" / "phase8" / "sleeves" / sid / "genome.json"
        if not gp.exists():
            continue
        g = StrategyGenome.from_dict(json.loads(gp.read_text(encoding="utf-8"))).finalize()
        all_entries.append((sid, "CHAMPION", g))
        entry_meta[sid] = ("CHAMPION", g)
        by_sym.setdefault(str(g.risk_management["symbol"]), []).append(sid)

    for sid, role, gp in pilots:
        if sid in entry_meta:
            continue
        g = StrategyGenome.from_dict(json.loads(gp.read_text(encoding="utf-8"))).finalize()
        all_entries.append((sid, role, g))
        entry_meta[sid] = (role, g)
        by_sym.setdefault(str(g.risk_management["symbol"]), []).append(sid)

    c_res_map: dict[str, BacktestResult] = {}
    sleeve_classes: dict[str, str] = {}
    compiled_cache: dict[str, tuple[BarData, np.ndarray, np.ndarray, Any]] = {}
    live_bars_added: dict[str, int] = {}
    latest_bar_ts_by_sym: dict[str, str] = {}

    for sym, sids in by_sym.items():
        spec = ASSET_SPECS[sym]
        if not spec.data_path.exists():
            continue
        raw = pd.read_parquet(spec.data_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        if fetch_live:
            last_ms = int(raw["ts_ns"].iloc[-1]) // 1_000_000 + 1
            tail = fetch_binance_15m_tail(sym, last_ms) if sym in ("BTCUSDT", "ETHUSDT") else fetch_yahoo_tail(sym)
            raw, n_new = merge_tail_bars(raw, tail)
            live_bars_added[sym] = n_new
        else:
            live_bars_added[sym] = 0

        b_ts = raw["ts_ns"].to_numpy(np.int64)
        b_o = raw["open"].to_numpy(np.float64)
        b_h = raw["high"].to_numpy(np.float64)
        b_l = raw["low"].to_numpy(np.float64)
        b_c = raw["close"].to_numpy(np.float64)
        b_v = raw["volume"].to_numpy(np.float64)
        latest_bar_ts_by_sym[sym] = _ts_iso(int(b_ts[-1]))
        del raw

        htf_ref = {tf: resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf) for tf in ("4H", "1D")}
        banks_cache: dict[str, Any] = {}
        for sid in sids:
            role, g = entry_meta[sid]
            tf = str(g.timeframe["entry_tf"])
            if tf not in banks_cache:
                bd = htf_ref[tf] if tf in htf_ref else resample_from_m1(b_ts, b_o, b_h, b_l, b_c, b_v, tf)
                d_e = int(np.searchsorted(bd.open_ts_ns, DISCOVERY_END_NS, side="right"))
                banks_cache[tf] = build_feature_bank(
                    bd, fred_df=fred_df, hmm_train_end_idx=max(150, d_e // 3),
                    htf_bars_map=htf_ref, fast_intraday=(tf in ("30m", "1H")), min_sl_dist=spec.min_sl_dist,
                )
            bank = banks_cache[tf]
            fam = str(g.entry_model.get("family", ""))
            # Use volatility intelligence direct compile if Phase 13 GVZ/VRP sleeve
            if fam.startswith("vi_"):
                from xau_factory.exits.stop_loss import compute_sl_distance
                from xau_factory.features.volatility_intelligence import compute_vol_intelligence_alpha
                th = float(g.entry_model.get("threshold", 1.0))
                sig, _, _ = compute_vol_intelligence_alpha(bank.bars, fam, threshold=th)
                sl_m = str(g.stop_loss_model["model"])
                sl_p = float(g.stop_loss_model["param"])
                sl_lb = int(g.stop_loss_model.get("lookback", 14))
                sl = compute_sl_distance(
                    bank.bars, sl_m, sl_p, atr_cache=bank.atr_cache,
                    regime_id=bank.regime_id, lookback=sl_lb, min_sl=spec.min_sl_dist,
                )
                ex_l = np.zeros(len(bank.bars), dtype=np.int8)
                ex_s = np.zeros(len(bank.bars), dtype=np.int8)
                reg = bank.regime_id
                _, _, _, _, _, params = compile_genome(
                    StrategyGenome.from_dict({
                        **g.canonical_dict(),
                        "entry_model": {"family": "donchian_breakout", "threshold": 1.0, "lookback": 20},
                    }).finalize(),
                    bank,
                )
            else:
                sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            compiled_cache[sid] = (bank.bars, sig, sl, params, bank.atr14, ex_l, ex_s)
            if role == "CHAMPION":
                sub_h = b_h if bank.bars.tf_minutes > spec.base_tf_minutes else None
                sub_l = b_l if bank.bars.tf_minutes > spec.base_tf_minutes else None
                cc = run_c_single(
                    bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg,
                    spec.cost_model, params, sub_h, sub_l, 0, len(bank.bars), record_trades=False,
                )
                c_res_map[sid] = cc
                sleeve_classes[sid] = spec.asset_class

    active_present = [sid for sid in active_ids if sid in c_res_map]
    daily_df = align_sleeve_daily_returns(c_res_map, mask_pre_start=False)
    starts = get_sleeve_start_days(c_res_map)
    w0 = fit_inv_vol_weights_discovery(align_sleeve_daily_returns(c_res_map, mask_pre_start=True), active_present)
    sched = [(int(daily_df.index[0]), active_present, w0)] if (not daily_df.empty and active_present) else []

    if sched:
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
    else:
        last_w = {s: 1.0 / max(len(active_present), 1) for s in active_present}
        last_scale = 1.0
        last_macro = "NEUTRAL_NORMAL"
        cur_comp_dd_pct = 0.0

    gov_card = build_live_governance_and_regime_card(daily_df, macro_df_causal=fred_df, active_sleeves=active_present)

    signal_cards: list[dict[str, Any]] = []
    open_positions: list[dict[str, Any]] = []
    recent_closed: list[dict[str, Any]] = []

    for sid, role, g in all_entries:
        if sid not in compiled_cache:
            continue
        bars, sig, sl, params, atr_arr, ex_l_arr, ex_s_arr = compiled_cache[sid]
        sym = str(g.risk_management["symbol"])
        spec = ASSET_SPECS[sym]
        dyn_w = float(last_w.get(sid, 0.0)) if role == "CHAMPION" else 0.03
        dyn_sc = last_scale if role == "CHAMPION" else 1.0

        sig_obj = build_sleeve_signal_from_arrays(
            g, bars, sig, sl, params,
            dynamic_weight=dyn_w, eff_scale=dyn_sc,
            capital_usd=capital_usd, base_risk_pct=base_risk_pct,
        )
        hm = health_map.get(sid, {})
        card = {
            "sleeve_id": sid,
            "role": role,
            "symbol": sym,
            "asset_class": spec.asset_class,
            "timeframe": sig_obj.timeframe,
            "family": sig_obj.family,
            "bar_ts_utc": sig_obj.bar_ts_utc,
            "action": sig_obj.action,
            "entry_ref_price": sig_obj.entry_ref_price,
            "stop_loss_price": sig_obj.stop_loss_price,
            "sl_distance": sig_obj.sl_distance,
            "take_profit_price": sig_obj.take_profit_price,
            "tp_r": sig_obj.tp_r,
            "trail_atr_mult": sig_obj.trail_atr_mult,
            "dynamic_weight_pct": sig_obj.dynamic_weight_pct,
            "dynamic_risk_usd": sig_obj.dynamic_risk_usd,
            "position_units": sig_obj.position_units,
            "last_signal_action": sig_obj.last_signal_action,
            "last_signal_ts_utc": sig_obj.last_signal_ts_utc,
            "last_signal_entry_ref": sig_obj.last_signal_entry_ref,
            "last_signal_sl": sig_obj.last_signal_sl,
            "last_signal_tp": sig_obj.last_signal_tp,
            "health_status": hm.get("health_status", "SHADOW_PILOT" if role != "CHAMPION" else "HEALTHY"),
            "decay_hazard": hm.get("decay_hazard", gov_card["sleeve_decay_health"].get(sid, {}).get("current_decay_hazard", 0.0)),
            "alert_message": sig_obj.alert_message,
        }
        signal_cards.append(card)

        op, cl = _track_recent_paper_positions(
            bars=bars, sig_dir=sig, sl_dist=sl, params=params, cost_model=spec.cost_model,
            sleeve_id=sid, symbol=sym, asset_class=spec.asset_class,
            timeframe=sig_obj.timeframe, family=sig_obj.family, role=role,
            dynamic_weight=dyn_w, eff_scale=dyn_sc,
            capital_usd=capital_usd, base_risk_pct=base_risk_pct,
            lookback_days_recent=lookback_days_recent,
            atr=atr_arr, sig_exit_long=ex_l_arr, sig_exit_short=ex_s_arr,
        )
        if op is not None:
            open_positions.append(op)
        recent_closed.extend(cl)

    signal_cards.sort(key=lambda x: (0 if x["role"] == "CHAMPION" else 1, 0 if x["action"] != "FLAT" else 1, -x["dynamic_weight_pct"]))
    recent_closed.sort(key=lambda x: x["exit_ts_utc"], reverse=True)

    snapshot = {
        "mode": MODE,
        "allow_live_orders": ALLOW_LIVE_ORDERS,
        "autonomous_live_mutation_allowed": False,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "capital_usd": float(capital_usd),
        "base_risk_pct": float(base_risk_pct),
        "fetch_live": bool(fetch_live),
        "lookback_days_recent": int(lookback_days_recent),
        "live_bars_added": live_bars_added,
        "latest_bar_ts_by_symbol": latest_bar_ts_by_sym,
        "portfolio_state": {
            "router": "PHASE12_RECOVERY_CC_EXP3 / PHASE8_WFO_COV_EXP3",
            "macro_regime": last_macro,
            "portfolio_scale": round(last_scale, 3),
            "current_comp_dd_pct": round(cur_comp_dd_pct, 2),
            "n_active_champions": len(active_present),
            "n_shadow_pilots": sum(1 for _, r, _ in pilots if r),
            "n_live_entries_now": sum(1 for c in signal_cards if c["role"] == "CHAMPION" and c["action"] != "FLAT"),
            "n_open_forward_positions": len(open_positions),
            "n_recent_closed_trades": len(recent_closed),
            "recent_closed_total_r": round(sum(t["realized_r"] for t in recent_closed), 3),
        },
        "governance_card": gov_card,
        "open_positions": open_positions,
        "recent_closed_trades": recent_closed[:120],
        "signal_cards": signal_cards,
    }

    out_dir = repo_root / "deliverables" / "paper_forward"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "forward_paper_state.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    _persist_ledger(repo_root / "artifacts" / "paper_forward_ledger.sqlite", snapshot)
    return snapshot
