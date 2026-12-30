"""Builds a 100% self-contained interactive Turkish HTML dashboard from real repo outputs.

Follows `generative_ui` theming & layout guidelines:
  - Only allowlisted Tailwind gstatic script (`https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js`)
  - Strictly semantic theme variables (`--background`, `--card`, `--border`, `--foreground`,
    `--muted-foreground`, `--primary`, `--success`, `--warning`, `--error`, `--chart-1`..`--chart-6`)
  - Zero hardcoded dark/light classes, zero `:root` fallback overrides
  - Canvas charts theme-synced via `getComputedStyle` & `window.addEventListener('themechange', ...)`
  - Responsive desktop & mobile layout (`min text >= 12px / text-xs`)

Outputs:
  - `deliverables/dashboard/adaptive_alpha_dashboard.html`
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase11_alpha_discovery_validation import (
    _build_wfo_schedule_from_p8,
    _load_79_exact_decimal_sleeves,
)
from xau_factory.adaptive.phase10_engine import simulate_phase10_wfo_cov_exp3
from xau_factory.adaptive.phase11_engine import (
    _simulate_phase11_naive_greedy_switcher,
    simulate_phase11_champion_challenger_exp3,
)
from xau_factory.adaptive.phase12_engine import simulate_phase12_recovery_champion_challenger

NS_PER_DAY = 86_400_000_000_000


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _did_to_date(did: int) -> str:
    return datetime.fromtimestamp(int(did) * 86400, tz=timezone.utc).strftime("%Y-%m-%d")


def _ns_to_date_time(ts_ns: int) -> str:
    return datetime.fromtimestamp(int(ts_ns) // 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _collect_equity_and_mc_data(root: Path, p12_sum: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Compute real downsampled 23-year equity/DD series and empirical daily returns for Monte Carlo."""
    p8_sum = _read_json(root / "deliverables" / "phase8" / "phase8_validation_summary.json", {})
    fred_p = root / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_p) if fred_p.exists() else None
    daily_1x, daily_15x, start_days, sleeve_classes, _, _ = _load_79_exact_decimal_sleeves()
    schedule, disc_cols, disc_w0 = _build_wfo_schedule_from_p8(daily_1x, p8_sum, start_days)
    tv = float(p12_sum.get("part_b_benchmark", {}).get("target_ann_vol_used", 0.27))

    p12_res = simulate_phase12_recovery_champion_challenger(
        daily_df=daily_1x, roster_schedule=schedule, active_start_days=start_days,
        macro_df_causal=fred_df, sleeve_classes=sleeve_classes, daily_df_cost15x=daily_15x,
        enable_intra_year_challenger_swap=True, review_step_days=252, max_corr=0.28,
        decay_weight_damp=0.08, crisis_throttle_strength=0.15,
        max_class_weight=0.32, enable_recovery_unlock=True,
        eta=5.0, target_ann_vol=tv, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
    )
    p11_res = simulate_phase11_champion_challenger_exp3(
        daily_df=daily_1x, roster_schedule=schedule, active_start_days=start_days,
        macro_df_causal=fred_df, sleeve_classes=sleeve_classes, daily_df_cost15x=daily_15x,
        enable_intra_year_challenger_swap=True, review_step_days=252, max_corr=0.28,
        decay_weight_damp=0.08, crisis_throttle_strength=0.15,
        eta=5.0, target_ann_vol=0.278, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
    )
    p10_res = simulate_phase10_wfo_cov_exp3(
        daily_df=daily_1x, roster_schedule=schedule, active_start_days=start_days,
        macro_df_causal=fred_df, sleeve_classes=sleeve_classes,
        eta=5.0, target_ann_vol=0.278, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
    )
    frozen_sched = [(int(daily_1x.index[0]), disc_cols, disc_w0)]
    frozen_res = simulate_phase11_champion_challenger_exp3(
        daily_df=daily_1x, roster_schedule=frozen_sched, active_start_days=start_days,
        macro_df_causal=fred_df, sleeve_classes=sleeve_classes, daily_df_cost15x=daily_15x,
        enable_intra_year_challenger_swap=False, review_step_days=252, max_corr=0.28,
        decay_weight_damp=0.08, crisis_throttle_strength=0.15,
        eta=5.0, target_ann_vol=0.278, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
    )
    naive_res = _simulate_phase11_naive_greedy_switcher(
        daily_df=daily_1x, active_start_days=start_days, macro_df_causal=fred_df,
        target_ann_vol=0.278, max_scale=6.5, obs_per_year_est=330.0, pause_next_day_thresh=-0.03,
    )

    dids = p12_res["day_ids"]
    step = max(1, len(dids) // 180)
    idx = np.unique(np.append(np.arange(0, len(dids), step), len(dids) - 1))

    def _dd_pct(eq_arr: np.ndarray) -> np.ndarray:
        pk = np.maximum.accumulate(np.maximum(eq_arr, 1e-6))
        return (pk - eq_arr) / pk * 100.0

    # Store fixed cumulative R-sum normalized per $1 base risk=1% so client can scale by capital & risk!
    def _pack_series(res: dict[str, Any]) -> dict[str, list[float]]:
        eq_c = res["equity_comp"] / 100_000.0
        dd = _dd_pct(res["equity_comp"])
        cum_r = np.cumsum(res["daily_returns"]) * 100.0  # in R (1% base = 1R)
        return {
            "eq": [round(float(eq_c[i]), 3) for i in idx],
            "dd": [round(float(dd[i]), 2) for i in idx],
            "cum_r": [round(float(cum_r[i]), 1) for i in idx],
        }

    equity_data = {
        "dates": [_did_to_date(int(dids[i])) for i in idx],
        "series": {
            "PHASE12": _pack_series(p12_res),
            "PHASE11": _pack_series(p11_res),
            "PHASE10": _pack_series(p10_res),
            "FROZEN": _pack_series(frozen_res),
            "NAIVE": _pack_series(naive_res),
        },
    }

    r_p12 = p12_res["daily_returns"]
    cut_2022 = int(pd.Timestamp("2022-01-01", tz="UTC").value // NS_PER_DAY)
    cut_2024 = int(pd.Timestamp("2024-01-01", tz="UTC").value // NS_PER_DAY)
    mc_pools = {
        "oos_2024_2026": [round(float(x), 4) for x in r_p12[dids >= cut_2024][::4]],
        "oos_2022_2026": [round(float(x), 4) for x in r_p12[dids >= cut_2022][::6]],
        "full_2004_2026": [round(float(x), 4) for x in r_p12[::25]],
    }
    return equity_data, mc_pools


def _collect_sleeves_and_trades(
    root: Path,
    reg: dict[str, Any],
    p12_sum: dict[str, Any],
    p13_sum: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect real sleeve leaderboard & sample real Exact Decimal trades (compact JSON)."""
    disc_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // NS_PER_DAY)
    val_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // NS_PER_DAY)

    active_champs = set(reg.get("ACTIVE_CHAMPIONS", {}).keys())
    champ_meta = reg.get("ACTIVE_CHAMPIONS", {})
    leaderboard: list[dict[str, Any]] = []
    trades_out: list[dict[str, Any]] = []

    def _split_csv(csv_p: Path) -> tuple[dict[str, float], pd.DataFrame]:
        df = pd.read_csv(csv_p)
        if df.empty:
            return {"disc_r": 0.0, "val_r": 0.0, "hold_r": 0.0, "n": 0, "wr": 0.0, "pf": 0.0}, df
        dids = df["exit_ts_ns"].to_numpy(np.int64) // NS_PER_DAY
        rr = df["realized_r"].to_numpy(np.float64)
        gp = float(np.sum(rr[rr > 0]))
        gl = float(-np.sum(rr[rr < 0]))
        return {
            "disc_r": round(float(np.sum(rr[dids <= disc_cut])), 2),
            "val_r": round(float(np.sum(rr[(dids > disc_cut) & (dids <= val_end)])), 2),
            "hold_r": round(float(np.sum(rr[dids > val_end])), 2),
            "n": int(len(df)),
            "wr": round(float(np.mean(rr > 0) * 100.0), 1),
            "pf": round(gp / gl, 2) if gl > 1e-9 else (9.9 if gp > 0 else 0.0),
        }, df

    def _push_trades(df: pd.DataFrame, sid: str, sym: str, tf: str, fam: str, grp: str, limit: int) -> None:
        if df.empty:
            return
        tail = df.tail(limit)
        for _, row in tail.iterrows():
            exit_ns = int(row["exit_ts_ns"])
            did = exit_ns // NS_PER_DAY
            period = "Discovery" if did <= disc_cut else ("Val 22-23" if did <= val_end else "Hold 24-26")
            trades_out.append({
                "sid": sid,
                "sym": sym,
                "tf": tf,
                "fam": fam,
                "grp": grp,
                "dir": "LONG" if int(row["direction"]) > 0 else "SHORT",
                "en_ts": _ns_to_date_time(int(row["entry_ts_ns"])),
                "ex_ts": _ns_to_date_time(exit_ns),
                "en_px": round(float(row["entry_price"]), 4),
                "ex_px": round(float(row["exit_price"]), 4),
                "sl": round(float(row["initial_sl"]), 4),
                "r": round(float(row["realized_r"]), 3),
                "reason": str(row["exit_reason"]),
                "period": period,
            })

    # 1. Phase 8 committed 79 Exact Decimal sleeves
    p8_dir = root / "deliverables" / "phase8" / "sleeves"
    if p8_dir.exists():
        for sdir in sorted(p8_dir.iterdir()):
            csv_p = sdir / "trades_exact_decimal.csv"
            gen_p = sdir / "genome.json"
            if not csv_p.exists() or not gen_p.exists():
                continue
            sid = sdir.name
            g = _read_json(gen_p, {})
            sym = str(g.get("risk_management", {}).get("symbol", sid.split("_")[0])).upper()
            tf = str(g.get("timeframe", {}).get("entry_tf", "4H"))
            fam = str(g.get("entry_model", {}).get("family", ""))
            is_ch = sid in active_champs
            grp = "Aktif Champion" if is_ch else "Shadow Challenger"
            st, df = _split_csv(csv_p)
            cm = champ_meta.get(sid, {})
            leaderboard.append({
                "sid": sid, "sym": sym, "tf": tf, "fam": fam, "grp": grp,
                "asset_class": cm.get("asset_class", ""),
                "w_pct": round(float(cm.get("exp3_weight", 0.0)) * 100.0, 2) if is_ch else 0.0,
                "health": cm.get("health_status", "CHALLENGER") if is_ch else "CHALLENGER",
                "hazard": round(float(cm.get("decay_hazard", 0.0)), 3) if is_ch else 0.0,
                **st,
                "dual_oos": bool(st["val_r"] > 0 and st["hold_r"] > 0),
            })
            if is_ch:
                _push_trades(df, sid, sym, tf, fam, grp, limit=10)

    # 2. Phase 12 virgin participant-behavior sleeves
    for s in p12_sum.get("part_a_virgin_discovery", {}).get("survivors", []):
        sid = s["sleeve_id"]
        csv_p = root / "deliverables" / "phase12" / "virgin_sleeves" / sid / "trades_exact_decimal.csv"
        if not csv_p.exists():
            continue
        st, df = _split_csv(csv_p)
        dual = bool(st["val_r"] > 0 and st["hold_r"] > 0)
        leaderboard.append({
            "sid": sid, "sym": s["symbol"], "tf": s["timeframe"], "fam": s["family"],
            "grp": "Bakir Phase 12", "asset_class": s["asset_class"],
            "w_pct": 0.0, "health": "DUAL_OOS_OK" if dual else "OOS_FAIL", "hazard": 0.0,
            **st, "dual_oos": dual,
        })
        _push_trades(df, sid, s["symbol"], s["timeframe"], s["family"], "Bakir Phase 12", limit=5)

    # 3. Phase 13 virgin GVZ/VRP Volatility Intelligence sleeves
    for s in p13_sum.get("survivors", []):
        sid = s["sleeve_id"]
        csv_p = root / "deliverables" / "phase13" / "virgin_sleeves" / sid / "trades_exact_decimal.csv"
        if not csv_p.exists():
            continue
        st, df = _split_csv(csv_p)
        dual = bool(st["val_r"] > 0 and st["hold_r"] > 0)
        leaderboard.append({
            "sid": sid, "sym": s["symbol"], "tf": s["timeframe"], "fam": s["family"],
            "grp": "Bakir Phase 13 GVZ/VRP", "asset_class": s["asset_class"],
            "w_pct": 0.0, "health": "DUAL_OOS_OK" if dual else "OOS_FAIL", "hazard": 0.0,
            **st, "dual_oos": dual,
        })
        _push_trades(df, sid, s["symbol"], s["timeframe"], s["family"], "Bakir Phase 13 GVZ/VRP", limit=5)

    leaderboard.sort(key=lambda x: (0 if x["grp"] == "Aktif Champion" else (1 if x["dual_oos"] else 2), -(x["val_r"] + x["hold_r"])))
    trades_out.sort(key=lambda x: x["ex_ts"], reverse=True)
    return leaderboard, trades_out


def _format_compact_json(payload: dict[str, Any]) -> str:
    """Format JSON compactly while wrapping long arrays so lines stay readable for view_file."""
    lines = ["{"]
    items = list(payload.items())
    for idx, (k, v) in enumerate(items):
        comma = "," if idx < len(items) - 1 else ""
        if isinstance(v, list) and len(v) > 4:
            lines.append(f'"{k}":[')
            for j, elem in enumerate(v):
                ec = "," if j < len(v) - 1 else ""
                lines.append(json.dumps(elem, separators=(",", ":"), default=str) + ec)
            lines.append(f"]{comma}")
        else:
            raw = json.dumps(v, separators=(",", ":"), default=str)
            lines.append(f'"{k}":{raw}{comma}')
    lines.append("}")
    return "\n".join(lines).replace("</", "<\\/")


def _build_compact_payload(
    payload: dict[str, Any],
    leaderboard: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    fwd: dict[str, Any],
    equity_data: dict[str, Any],
    mc_pools: dict[str, list[float]],
) -> dict[str, Any]:
    """Build a compact yet 100%-real payload covering all 4 leaderboard groups and 3 trade groups."""
    def _slim_lb(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "sid": r["sid"], "sym": r["sym"], "tf": r["tf"], "fam": r["fam"],
            "grp": r["grp"], "w_pct": r["w_pct"], "health": r["health"],
            "disc_r": r["disc_r"], "val_r": r["val_r"], "hold_r": r["hold_r"],
            "wr": r["wr"], "pf": r["pf"], "dual_oos": r["dual_oos"],
        }

    champs = [r for r in leaderboard if r["grp"] == "Aktif Champion"]
    shadows = sorted(
        [r for r in leaderboard if r["grp"] == "Shadow Challenger"],
        key=lambda x: -(x["val_r"] + x["hold_r"]),
    )[:12]
    p12_v = [r for r in leaderboard if r["grp"] == "Bakir Phase 12"]
    p13_v = [r for r in leaderboard if r["grp"] == "Bakir Phase 13 GVZ/VRP"]
    compact_lb = [_slim_lb(r) for r in (champs + shadows + p12_v + p13_v)]

    def _slim_tr(t: dict[str, Any]) -> dict[str, Any]:
        return {
            "sym": t["sym"], "tf": t["tf"], "fam": t["fam"], "grp": t["grp"],
            "dir": t["dir"], "ex_ts": t["ex_ts"], "en_px": t["en_px"],
            "ex_px": t["ex_px"], "r": t["r"], "reason": t["reason"], "period": t["period"],
        }

    def _pick_group_trades(grp_name: str, total: int) -> list[dict[str, Any]]:
        rows = [t for t in trades if t["grp"] == grp_name]
        picked: list[dict[str, Any]] = []
        seen: set[int] = set()
        # Ensure period diversity (Hold 24-26, Val 22-23, Discovery)
        per_p = max(1, total // 3)
        for period in ("Hold 24-26", "Val 22-23", "Discovery"):
            c = 0
            for idx, r in enumerate(rows):
                if idx in seen or r["period"] != period:
                    continue
                picked.append(r)
                seen.add(idx)
                c += 1
                if c >= per_p:
                    break
        for idx, r in enumerate(rows):
            if len(picked) >= total:
                break
            if idx not in seen:
                picked.append(r)
                seen.add(idx)
        return picked[:total]

    compact_tr = [_slim_tr(t) for t in (
        _pick_group_trades("Aktif Champion", 18)
        + _pick_group_trades("Bakir Phase 12", 16)
        + _pick_group_trades("Bakir Phase 13 GVZ/VRP", 14)
    )]
    compact_tr.sort(key=lambda x: x["ex_ts"], reverse=True)

    open_slim = [
        {
            "role": o.get("role"), "symbol": o.get("symbol"), "timeframe": o.get("timeframe"),
            "family": o.get("family"), "direction": o.get("direction"),
            "entry_price": round(float(o.get("entry_price", 0.0)), 4),
            "current_price": round(float(o.get("current_price", 0.0)), 4),
            "stop_loss": round(float(o.get("stop_loss", 0.0)), 2) if o.get("stop_loss") is not None else None,
            "take_profit": round(float(o.get("take_profit", 0.0)), 2) if o.get("take_profit") is not None else None,
            "risk_usd_base": round(float(o.get("risk_usd_base", 0.0)), 2),
            "unrealized_r": round(float(o.get("unrealized_r", 0.0)), 3),
            "unrealized_pnl_usd_base": round(float(o.get("unrealized_pnl_usd_base", 0.0)), 2),
        }
        for o in fwd.get("open_positions", [])
    ]
    closed_slim = [
        {
            "exit_ts_utc": t.get("exit_ts_utc"), "symbol": t.get("symbol"),
            "timeframe": t.get("timeframe"), "family": t.get("family"),
            "direction": t.get("direction"),
            "entry_price": round(float(t.get("entry_price", 0.0)), 4),
            "exit_price": round(float(t.get("exit_price", 0.0)), 4),
            "exit_reason": t.get("exit_reason"),
            "realized_r": round(float(t.get("realized_r", 0.0)), 3),
            "net_pnl_usd_base": round(float(t.get("net_pnl_usd_base", 0.0)), 2),
        }
        for t in fwd.get("recent_closed_trades", [])[:20]
    ]
    cards_slim = [
        {
            "role": c.get("role"), "symbol": c.get("symbol"), "timeframe": c.get("timeframe"),
            "family": c.get("family"), "action": c.get("action"),
            "entry_ref_price": round(float(c.get("entry_ref_price", 0.0)), 4),
            "dynamic_weight_pct": c.get("dynamic_weight_pct"),
            "dynamic_risk_usd": round(float(c.get("dynamic_risk_usd", 0.0)), 2),
            "last_signal_action": c.get("last_signal_action"),
            "last_signal_ts_utc": c.get("last_signal_ts_utc"),
            "health_status": c.get("health_status"),
        }
        for c in fwd.get("signal_cards", [])
    ]

    dates = equity_data.get("dates", [])
    step = 3
    e_idx = sorted(set(list(range(0, len(dates), step)) + ([len(dates) - 1] if dates else [])))
    compact_eq = {
        "dates": [dates[i] for i in e_idx],
        "series": {
            k: {"cum_r": [sr["cum_r"][i] for i in e_idx]}
            for k, sr in equity_data.get("series", {}).items()
        },
    }

    def _stride_to(arr: list[float], target: int = 65) -> list[float]:
        if len(arr) <= target:
            return arr
        s = max(1, len(arr) // target)
        return arr[::s][:target]

    compact_mc = {k: _stride_to(v, 65) for k, v in mc_pools.items()}

    comp_slim = {
        k: {
            "mean_annual_return_fixed_pct": v.get("mean_annual_return_fixed_pct", 0.0),
            "sharpe_ddof1": v.get("sharpe_ddof1", 0.0),
            "max_dd_pct_compounding": v.get("max_dd_pct_compounding", 0.0),
            "worst_day_pct": v.get("worst_day_pct", 0.0),
            "challenger_swaps": v.get("challenger_swaps", 0),
        }
        for k, v in payload.get("p12_comparison", {}).items()
    }
    edges_slim = {
        k: {"score": v.get("score", 0.0)} if isinstance(v, dict) else {"score": 0.0}
        for k, v in payload.get("p12_five_edges", {}).items()
    }
    fa = payload.get("p12_fresh_audit", {}).get("2024-01-01", {}).get("fresh_account", {})
    fresh_slim = {
        "2024-01-01": {
            "fresh_account": {
                "total_return_pct": fa.get("total_return_pct", 0.0),
                "mean_scale": fa.get("mean_scale", 0.0),
            }
        }
    }

    return {
        "generated_utc": payload["generated_utc"],
        "mode": payload["mode"],
        "cumulative_trials": payload["cumulative_trials"],
        "p12_comparison": comp_slim,
        "p12_five_edges": edges_slim,
        "p12_fresh_audit": fresh_slim,
        "p12_gates": payload["p12_gates"],
        "p13_summary": {
            "dual_oos_positive_count": payload["p13_summary"]["dual_oos_positive_count"],
            "n_survivors": payload["p13_summary"]["n_survivors"],
        },
        "registry": payload["registry"],
        "forward": {
            "generated_utc": fwd.get("generated_utc"),
            "capital_usd": fwd.get("capital_usd", 100000),
            "base_risk_pct": fwd.get("base_risk_pct", 0.01),
            "portfolio_state": fwd.get("portfolio_state", {}),
            "open_positions": open_slim,
            "recent_closed_trades": closed_slim,
            "signal_cards": cards_slim,
        },
        "equity": compact_eq,
        "mc_pools": compact_mc,
        "leaderboard": compact_lb,
        "trades": compact_tr,
    }


def build_dashboard(root: Path = ROOT, compact_out: Path | None = None) -> Path:
    p12_sum = _read_json(root / "deliverables" / "phase12" / "phase12_validation_summary.json", {})
    reg = _read_json(root / "deliverables" / "phase11" / "champion_challenger_registry.json", {})
    p13_sum = _read_json(root / "deliverables" / "phase13" / "vol_intel_virgin_summary.json", {})
    fwd = _read_json(root / "deliverables" / "paper_forward" / "forward_paper_state.json", {})
    if isinstance(fwd, dict) and isinstance(fwd.get("recent_closed_trades"), list):
        fwd = dict(fwd, recent_closed_trades=fwd["recent_closed_trades"][:40])
    vol_ab = _read_json(root / "deliverables" / "volatility_intelligence" / "volatility_ab_summary.json", {})

    equity_data, mc_pools = _collect_equity_and_mc_data(root, p12_sum)
    leaderboard, trades = _collect_sleeves_and_trades(root, reg, p12_sum, p13_sum)

    p12_b = p12_sum.get("part_b_benchmark", {})
    funnel_last = (reg.get("discovery_funnel_history") or [{}])[-1]

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "mode": "PAPER_ONLY",
        "cumulative_trials": int(p13_sum.get("cumulative_trials_total", p12_sum.get("cumulative_trials_total", 0))),
        "p12_comparison": p12_b.get("comparison_table", {}),
        "p12_metrics13": p12_b.get("institutional_13_metrics", {}),
        "p12_five_edges": p12_b.get("five_edges_scorecard", {}),
        "p12_fresh_audit": p12_b.get("fresh_account_audit", {}),
        "p12_gates": p12_b.get("gates", {}),
        "p12_splits": p12_b.get("flagship_splits", {}),
        "p12_adv_score": p12_b.get("adversarial_stress", {}).get("adversarial_survival_score", 0.0),
        "p12_c15_pct": p12_b.get("flagship_cost15x_total_return_pct", 0.0),
        "p12_part_a_counts": p12_sum.get("part_a_virgin_discovery", {}).get("stage_counts", {}),
        "p13_summary": {
            "stage_counts": p13_sum.get("stage_counts", {}),
            "dual_oos_positive_count": p13_sum.get("dual_oos_positive_count", 0),
            "n_survivors": len(p13_sum.get("survivors", [])),
            "families": p13_sum.get("families", []),
        },
        "vol_ab_headline": {
            k: vol_ab.get(k) for k in list(vol_ab.keys())[:4]
        } if isinstance(vol_ab, dict) else {},
        "registry": {
            "last_daily_regime": reg.get("last_daily_regime", {}),
            "pending_proposals": reg.get("PENDING_PROMOTION_PROPOSALS", []),
            "funnel_last": funnel_last,
            "n_champions": len(reg.get("ACTIVE_CHAMPIONS", {})),
            "n_challengers": len(reg.get("SHADOW_CHALLENGERS", {})),
            "n_retired": len(reg.get("RETIRED_ARCHIVE", {})),
        },
        "forward": fwd,
        "equity": equity_data,
        "mc_pools": mc_pools,
        "leaderboard": leaderboard,
        "trades": trades,
    }

    data_json = json.dumps(payload, separators=(",", ":"), default=str).replace("</", "<\\/")

    html = _HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    out_dir = root / "deliverables" / "dashboard"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "adaptive_alpha_dashboard.html"
    out_path.write_text(html, encoding="utf-8")

    if compact_out is not None:
        compact_payload = _build_compact_payload(payload, leaderboard, trades, fwd, equity_data, mc_pools)
        compact_json = _format_compact_json(compact_payload)
        compact_html = _HTML_TEMPLATE.replace("__DATA_JSON__", compact_json)
        compact_out.parent.mkdir(parents=True, exist_ok=True)
        compact_out.write_text(compact_html, encoding="utf-8")

    return out_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PROJECT XAU — Adaptive Alpha Kontrol Paneli (PAPER_ONLY)</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-0 m-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-5 py-4 space-y-4 min-w-0">

    <!-- Header & Safety Badge -->
    <header class="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border)] pb-3">
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-lg sm:text-xl font-semibold tracking-tight">PROJECT XAU — Adaptive Alpha Kontrol Paneli</h1>
          <span class="px-2 py-0.5 rounded-full text-xs font-medium border border-[var(--warning)] text-[var(--warning)]">PAPER_ONLY · Canlı Emir Kapalı</span>
        </div>
        <p id="subtitle" class="text-xs text-[var(--muted-foreground)] mt-1"></p>
      </div>
      <div id="regime-badge-top" class="flex flex-wrap items-center gap-2 text-xs"></div>
    </header>

    <!-- Collapsible Quick Guide -->
    <details class="bg-[var(--card)] border border-[var(--border)] rounded-xl px-3 sm:px-4 py-2 text-xs">
      <summary class="cursor-pointer font-semibold text-[var(--foreground)] select-none">📌 Her Şeyi Nereden &amp; Nasıl Takip Edeceğim? (Hızlı Rehber — Tıkla Aç/Kapat)</summary>
      <ul class="mt-2 space-y-1.5 list-disc pl-4 text-[var(--muted-foreground)]">
        <li><strong class="text-[var(--foreground)]">Sermaye &amp; Risk Barı (Üst Panel):</strong> Bütçeni (<code>$1K</code>–<code>$100K+</code>) ve işlem başı baz riskini (<code>%0.25</code>–<code>%2.00</code>) seç; tüm geçmiş, açık ve gelecek dolar hesapları anında ölçeklenir.</li>
        <li><strong class="text-[var(--foreground)]">En İyi Stratejiler (1. Genel Bakış &amp; Stratejiler):</strong> Vitrin kartlarından ve Liderlik Tablosundan 16 Aktif Şampiyon ile yeni OOS adaylarını strateji ailesi adıyla (<code>cross_horizon_tsmom_volscale</code>, <code>ema_cross</code>, <code>ichimoku_trend</code>, <code>dealer_gamma_pin_exhaustion</code> vb.) karşılaştır ve sırala.</li>
        <li><strong class="text-[var(--foreground)]">Açık &amp; Kapanan İleri Test İşlemleri (2. İleri Test):</strong> Şu an açık olan <code>PAPER_ONLY</code> pozisyonları (giriş, güncel fiyat, trailing stop, anlık R/$ PnL), canlı sinyal kartlarını ve son 60 günde kapanan paper işlemleri izle.</li>
        <li><strong class="text-[var(--foreground)]">Canlı Yenileme:</strong> Yeni mumları çekip paneli güncellemek için <code>.venv/bin/python scripts/run_forward_paper_step.py --rebuild-dashboard</code> çalıştır (veya <code>/schedule</code> ile günlük otomatikleştir).</li>
      </ul>
    </details>

    <!-- Persistent Capital & Risk Simulator Bar -->
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
      <div class="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
        <div class="md:col-span-5 space-y-1.5 min-w-0">
          <label class="text-xs font-medium text-[var(--muted-foreground)] flex items-center justify-between">
            <span>Simüle Sermaye ($)</span>
            <span id="cap-display" class="font-mono tabular-nums text-[var(--foreground)] font-semibold">$100,000</span>
          </label>
          <div class="flex flex-wrap items-center gap-1.5">
            <input id="cap-input" type="number" min="100" step="500" value="100000"
              class="w-28 px-2 py-1 text-xs rounded-lg border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)] font-mono tabular-nums" />
            <button data-cap="1000" class="cap-btn px-2 py-1 text-xs rounded-lg border border-[var(--border)] hover:border-[var(--primary)]">$1K</button>
            <button data-cap="5000" class="cap-btn px-2 py-1 text-xs rounded-lg border border-[var(--border)] hover:border-[var(--primary)]">$5K</button>
            <button data-cap="10000" class="cap-btn px-2 py-1 text-xs rounded-lg border border-[var(--border)] hover:border-[var(--primary)]">$10K</button>
            <button data-cap="25000" class="cap-btn px-2 py-1 text-xs rounded-lg border border-[var(--border)] hover:border-[var(--primary)]">$25K</button>
            <button data-cap="100000" class="cap-btn px-2 py-1 text-xs rounded-lg border border-[var(--border)] hover:border-[var(--primary)]">$100K</button>
          </div>
        </div>
        <div class="md:col-span-4 space-y-1.5 min-w-0">
          <label class="text-xs font-medium text-[var(--muted-foreground)] flex items-center justify-between">
            <span>İşlem Başı Baz Risk (%)</span>
            <span id="risk-display" class="font-mono tabular-nums text-[var(--foreground)] font-semibold">1.00% ($1,000)</span>
          </label>
          <input id="risk-slider" type="range" min="0.25" max="2.00" step="0.05" value="1.00" class="w-full accent-[var(--primary)]" />
        </div>
        <div class="md:col-span-3 space-y-1.5 min-w-0">
          <label class="text-xs font-medium text-[var(--muted-foreground)]">Risk Profili</label>
          <select id="profile-select" class="w-full px-2 py-1.5 text-xs rounded-lg border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)]">
            <option value="1.0">Phase 12 Flagship (1.0x)</option>
            <option value="0.5">Muhafazakâr (0.5x)</option>
            <option value="0.75">Dengeli (0.75x)</option>
          </select>
        </div>
      </div>

      <!-- Live KPI Cards -->
      <div class="grid grid-cols-2 lg:grid-cols-5 gap-2.5 pt-2 border-t border-[var(--border)]">
        <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)]">Ort. Yıllık (23y)</div>
          <div id="kpi-ann" class="text-sm sm:text-base font-semibold font-mono tabular-nums text-[var(--success)]">—</div>
          <div id="kpi-ann-sub" class="text-xs text-[var(--muted-foreground)]"></div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)]">Taze Hesap (24–26)</div>
          <div id="kpi-fresh24" class="text-sm sm:text-base font-semibold font-mono tabular-nums">—</div>
          <div id="kpi-fresh24-sub" class="text-xs text-[var(--muted-foreground)]"></div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)]">Maks. CompDD</div>
          <div id="kpi-dd" class="text-sm sm:text-base font-semibold font-mono tabular-nums text-[var(--warning)]">—</div>
          <div id="kpi-dd-sub" class="text-xs text-[var(--muted-foreground)]">Prop limit: %10</div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)]">En Kötü Gün</div>
          <div id="kpi-wd" class="text-sm sm:text-base font-semibold font-mono tabular-nums text-[var(--error)]">—</div>
          <div id="kpi-wd-sub" class="text-xs text-[var(--muted-foreground)]">Yapay kırpma yok</div>
        </div>
        <div class="col-span-2 lg:col-span-1 p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)]">İleri Test (Açık / Sinyal)</div>
          <div id="kpi-fwd" class="text-sm sm:text-base font-semibold font-mono tabular-nums text-[var(--primary)]">—</div>
          <div id="kpi-fwd-sub" class="text-xs text-[var(--muted-foreground)]"></div>
        </div>
      </div>
    </section>

    <!-- Tab Bar -->
    <nav class="flex gap-1.5 overflow-x-auto whitespace-nowrap border-b border-[var(--border)] pb-1">
      <button data-tab="overview" class="tab-btn px-3 py-1.5 text-xs font-medium rounded-lg">1. Genel Bakış & Stratejiler</button>
      <button data-tab="forward" class="tab-btn px-3 py-1.5 text-xs font-medium rounded-lg">2. İleri Test (Canlı Paper)</button>
      <button data-tab="trades" class="tab-btn px-3 py-1.5 text-xs font-medium rounded-lg">3. Geçmiş Trade Defteri</button>
      <button data-tab="dynamic" class="tab-btn px-3 py-1.5 text-xs font-medium rounded-lg">4. Dinamik Yenilenme & Arena</button>
      <button data-tab="montecarlo" class="tab-btn px-3 py-1.5 text-xs font-medium rounded-lg">5. Gelecek Simülatörü (MC)</button>
    </nav>

    <!-- TAB 1: OVERVIEW & STRATEGIES -->
    <section id="tab-overview" class="tab-panel space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">23 Yıllık Gerçek Makro Sermaye & Drawdown Eğrisi</h2>
          <div class="flex flex-wrap gap-1.5 text-xs">
            <button data-range="all" class="rng-btn px-2 py-1 rounded border border-[var(--border)]">2004–2026</button>
            <button data-range="disc" class="rng-btn px-2 py-1 rounded border border-[var(--border)]">Discovery (≤2021)</button>
            <button data-range="oos" class="rng-btn px-2 py-1 rounded border border-[var(--border)]">OOS (2022–2026)</button>
            <button data-range="h24" class="rng-btn px-2 py-1 rounded border border-[var(--border)]">2024–2026</button>
          </div>
        </div>
        <div class="w-full overflow-x-auto">
          <canvas id="equity-canvas" class="w-full h-72 block"></canvas>
        </div>
        <div id="eq-legend" class="flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--muted-foreground)]"></div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2 overflow-x-auto">
          <h3 class="text-sm font-semibold">Model Karşılaştırması (Gerçek 2004–2026 Makro)</h3>
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-1.5 pr-2">Model</th>
                <th class="py-1.5 px-1 text-right">R/yıl</th>
                <th class="py-1.5 px-1 text-right">Sharpe</th>
                <th class="py-1.5 px-1 text-right">CompDD</th>
                <th class="py-1.5 px-1 text-right">Swap</th>
              </tr>
            </thead>
            <tbody id="model-comp-body"></tbody>
          </table>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2">
          <h3 class="text-sm font-semibold">5 Yapısal Avantaj & Anti-Overfitting Kapıları</h3>
          <div id="edges-bars" class="space-y-2"></div>
          <div id="gates-chips" class="flex flex-wrap gap-1.5 pt-2 border-t border-[var(--border)]"></div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="text-sm font-semibold">En İyi Stratejiler Vitrini (OOS 2022–2026 Gerçek Performans Liderleri)</h3>
          <span class="text-xs text-[var(--muted-foreground)]">Dolar değerleri üstteki sermaye/risk barına göre anlık ölçeklenir</span>
        </div>
        <div id="spotlight-grid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="text-sm font-semibold">Tüm Stratejiler Lider Tablosu (Phase 8 + Phase 12 + Phase 13 GVZ/VRP)</h3>
          <div class="flex flex-wrap items-center gap-2 text-xs">
            <select id="lb-group" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)]">
              <option value="ALL">Tüm Gruplar</option>
              <option value="Aktif Champion">Aktif Champion (16)</option>
              <option value="Shadow Challenger">Shadow Challenger</option>
              <option value="Bakir Phase 12">Bakir Phase 12 (Katılımcı)</option>
              <option value="Bakir Phase 13 GVZ/VRP">Bakir Phase 13 (GVZ/VRP)</option>
            </select>
            <select id="lb-sort" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)]">
              <option value="oos">Sırala: Toplam OOS R (2022–2026)</option>
              <option value="hold">Sırala: Son Dönem R (2024–2026)</option>
              <option value="weight">Sırala: Portföy Ağırlığı (EXP3 %)</option>
              <option value="pf">Sırala: Profit Factor</option>
            </select>
            <label class="flex items-center gap-1 cursor-pointer">
              <input id="lb-dual" type="checkbox" class="accent-[var(--primary)]" /> Sadece Çift-OOS Pozitif
            </label>
          </div>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse whitespace-nowrap">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-1.5 pr-1.5">#</th>
                <th class="py-1.5 pr-2">Strateji Ailesi / Kod</th>
                <th class="py-1.5 px-1.5">Grup</th>
                <th class="py-1.5 px-1.5">Varlık/TF</th>
                <th class="py-1.5 px-1.5 text-right">EXP3 %</th>
                <th class="py-1.5 px-1.5 text-right">Disc R</th>
                <th class="py-1.5 px-1.5 text-right">Val 22–23 R</th>
                <th class="py-1.5 px-1.5 text-right">Hold 24–26 R</th>
                <th class="py-1.5 px-1.5 text-right">Toplam OOS R ($)</th>
                <th class="py-1.5 px-1.5 text-right">PF / WR%</th>
                <th class="py-1.5 pl-1.5">Sağlık</th>
              </tr>
            </thead>
            <tbody id="lb-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 2: FORWARD PAPER TRADING -->
    <section id="tab-forward" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Açık İleri Test Pozisyonları (Canlı Mark-to-Market · PAPER_ONLY)</h2>
          <span id="fwd-meta" class="text-xs text-[var(--muted-foreground)]"></span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse whitespace-nowrap">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-1.5 pr-2">Rol</th>
                <th class="py-1.5 px-1.5">Varlık/TF</th>
                <th class="py-1.5 px-1.5">Strateji</th>
                <th class="py-1.5 px-1.5">Yön</th>
                <th class="py-1.5 px-1.5 text-right">Giriş</th>
                <th class="py-1.5 px-1.5 text-right">Güncel</th>
                <th class="py-1.5 px-1.5 text-right">SL / TP</th>
                <th class="py-1.5 px-1.5 text-right">Risk ($)</th>
                <th class="py-1.5 pl-1.5 text-right">Anlık PnL (R / $)</th>
              </tr>
            </thead>
            <tbody id="fwd-open-body"></tbody>
          </table>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
        <h3 class="text-sm font-semibold">16 Aktif Champion + Shadow Pilot Canlı Sinyal Kartları</h3>
        <div id="signal-cards-grid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2">
        <h3 class="text-sm font-semibold">Son 60 Günde Kapanan İleri / Paper İşlemler</h3>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse whitespace-nowrap">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-1.5 pr-2">Kapanış (UTC)</th>
                <th class="py-1.5 px-1.5">Varlık/TF</th>
                <th class="py-1.5 px-1.5">Strateji</th>
                <th class="py-1.5 px-1.5">Yön</th>
                <th class="py-1.5 px-1.5 text-right">Giriş → Çıkış</th>
                <th class="py-1.5 px-1.5">Sebep</th>
                <th class="py-1.5 pl-1.5 text-right">Realized R / ($)</th>
              </tr>
            </thead>
            <tbody id="fwd-closed-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 3: HISTORICAL TRADES -->
    <section id="tab-trades" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Gerçek Exact Decimal Geçmiş Trade Defteri</h2>
          <div id="trade-stats" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]"></div>
        </div>
        <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
          <select id="tr-sym" class="px-2 py-1.5 rounded border border-[var(--border)] bg-[var(--background)]"><option value="ALL">Tüm Varlıklar</option></select>
          <select id="tr-grp" class="px-2 py-1.5 rounded border border-[var(--border)] bg-[var(--background)]">
            <option value="ALL">Tüm Gruplar</option>
            <option value="Aktif Champion">Aktif Champion</option>
            <option value="Bakir Phase 12">Bakir Phase 12</option>
            <option value="Bakir Phase 13 GVZ/VRP">Bakir Phase 13 GVZ/VRP</option>
          </select>
          <select id="tr-period" class="px-2 py-1.5 rounded border border-[var(--border)] bg-[var(--background)]">
            <option value="ALL">Tüm Dönemler</option>
            <option value="Discovery">Discovery (≤2021)</option>
            <option value="Val 22-23">Val 2022–2023</option>
            <option value="Hold 24-26">Holdout 2024–2026</option>
          </select>
          <select id="tr-dir" class="px-2 py-1.5 rounded border border-[var(--border)] bg-[var(--background)]">
            <option value="ALL">LONG & SHORT</option>
            <option value="LONG">Sadece LONG</option>
            <option value="SHORT">Sadece SHORT</option>
          </select>
        </div>
        <canvas id="trades-canvas" class="w-full h-44 block"></canvas>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse whitespace-nowrap">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-1.5 pr-2">Çıkış (UTC)</th>
                <th class="py-1.5 px-1.5">Dönem</th>
                <th class="py-1.5 px-1.5">Varlık/TF</th>
                <th class="py-1.5 px-1.5">Strateji</th>
                <th class="py-1.5 px-1.5">Yön</th>
                <th class="py-1.5 px-1.5 text-right">Giriş → Çıkış</th>
                <th class="py-1.5 px-1.5">Sebep</th>
                <th class="py-1.5 pl-1.5 text-right">R / Simüle ($)</th>
              </tr>
            </thead>
            <tbody id="tr-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 4: DYNAMIC SELF-RENEWAL -->
    <section id="tab-dynamic" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
          <h2 class="text-sm font-semibold">Canlı 5-Rejim Olasılık Dağılımı & Kill-Switch</h2>
          <div id="regime-bars" class="space-y-2"></div>
          <div id="ks-summary" class="text-xs text-[var(--muted-foreground)] pt-2 border-t border-[var(--border)]"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
          <h2 class="text-sm font-semibold">7-Aşamalı Keşif Hunisi (Son Haftalık Kampanya)</h2>
          <div id="funnel-bars" class="space-y-2"></div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2">
        <h3 class="text-sm font-semibold">Bekleyen Champion → Challenger Terfi Teklifleri (İnsan Onayı Gerekli)</h3>
        <div id="proposals-box" class="space-y-2"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2">
        <h3 class="text-sm font-semibold">Sistem Kendini Nasıl Dinamik Yeniliyor? (6-Katmanlı Operasyon)</h3>
        <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs">
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <div class="font-semibold text-[var(--primary)]">1. Gerçek Zamanlı</div>
            <p class="text-[var(--muted-foreground)] mt-1">Spread/slippage koruması, kill-switch kontrolü ve anlık PAPER_ONLY izleme.</p>
          </div>
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <div class="font-semibold text-[var(--primary)]">2. Saatlik</div>
            <p class="text-[var(--muted-foreground)] mt-1">Binance/Yahoo kapanan barların çekilmesi, anomali & veri tazelik kontrolü.</p>
          </div>
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <div class="font-semibold text-[var(--primary)]">3. Günlük (22:15 UTC)</div>
            <p class="text-[var(--muted-foreground)] mt-1">EXP3 ağırlık güncelleme, 5-rejim olasılıkları, Recovery Unlock ve decay hazard hesabı.</p>
          </div>
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <div class="font-semibold text-[var(--primary)]">4. Haftalık</div>
            <p class="text-[var(--muted-foreground)] mt-1">7-aşamalı keşif hunisi: yeni adayların 1.5x maliyet, OOS ve Exact Decimal testi.</p>
          </div>
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <div class="font-semibold text-[var(--primary)]">5. Aylık / Çeyreklik</div>
            <p class="text-[var(--muted-foreground)] mt-1">Champion–Challenger Arena: bozulan kolu 5 gün purge + korelasyon testiyle aday ile değiştirme önerisi.</p>
          </div>
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <div class="font-semibold text-[var(--warning)]">6. Güvenlik Kilidi</div>
            <p class="text-[var(--muted-foreground)] mt-1">Yapay zekâ canlı kodu kendi başına değiştiremez; 7 kapı + insan onayı zorunludur.</p>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 5: MONTE CARLO FORWARD SIMULATOR -->
    <section id="tab-montecarlo" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Gelecek İleri Test Simülatörü (Ampirik Block Bootstrap — 200 Yol)</h2>
          <div class="flex flex-wrap items-center gap-2 text-xs">
            <select id="mc-regime" class="px-2 py-1.5 rounded border border-[var(--border)] bg-[var(--background)]">
              <option value="oos_2024_2026">2024–2026 Gerçekçi Muhafazakâr OOS (Önerilen)</option>
              <option value="oos_2022_2026">2022–2026 Tam OOS</option>
              <option value="full_2004_2026">2004–2026 Uzun Dönem Tarihsel</option>
            </select>
            <select id="mc-horizon" class="px-2 py-1.5 rounded border border-[var(--border)] bg-[var(--background)]">
              <option value="90">3 Ay (90 gün)</option>
              <option value="180" selected>6 Ay (180 gün)</option>
              <option value="365">1 Yıl (365 gün)</option>
            </select>
            <button id="mc-run" class="px-3 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">Yeniden Simüle Et</button>
          </div>
        </div>
        <canvas id="mc-canvas" class="w-full h-72 block"></canvas>
        <div id="mc-stats" class="grid grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs"></div>
        <p class="text-xs text-[var(--muted-foreground)] border-t border-[var(--border)] pt-2">
          <strong>Dürüstlük Uyarısı:</strong> Geçmiş getiri gelecek garantisi değildir. 2004–2026 uzun dönem eğrisi eski keşif dönemini de içerir; gerçekçi beklenti için <strong>2024–2026 Muhafazakâr OOS</strong> rejimini inceleyin. Tüm canlı testler gerçek para bağlamadan önce <code>PAPER_ONLY</code> ile yürütülmelidir.
        </p>
      </div>
    </section>

    <footer class="text-xs text-[var(--muted-foreground)] border-t border-[var(--border)] pt-2 flex flex-wrap justify-between gap-2">
      <span>PROJECT XAU · Adaptive Alpha Engine · Strictly PAPER_ONLY</span>
      <span id="footer-trials"></span>
    </footer>
  </div>

  <script>
    const D = __DATA_JSON__;

    const fmtUSD = (v, dec=0) => {
      const sign = v < 0 ? '-' : '';
      return sign + '$' + Math.abs(v).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
    };
    const fmtPct = (v, dec=2) => (v >= 0 ? '+' : '') + v.toFixed(dec) + '%';
    const cssVar = (name, fb) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fb;

    const state = {
      capital: 100000,
      riskPct: 1.0,
      profileMult: 1.0,
      tab: 'overview',
      eqRange: 'all',
    };

    const mult = () => (state.riskPct / 1.0) * state.profileMult;

    function initHeader() {
      document.getElementById('subtitle').textContent =
        `Son güncelleme: ${D.generated_utc} · Kümülatif Deneme: ${(D.cumulative_trials||0).toLocaleString('en-US')} · ` +
        `Aktif Champion: ${D.registry.n_champions} · Shadow Challenger: ${D.registry.n_challengers}`;
      const lr = D.registry.last_daily_regime || {};
      const ks = lr.kill_switch_status || 'NORMAL';
      const ksCol = ks === 'NORMAL' ? 'var(--success)' : (ks === 'KILL_SWITCH_ACTIVE' ? 'var(--error)' : 'var(--warning)');
      document.getElementById('regime-badge-top').innerHTML =
        `<span class="px-2 py-0.5 rounded-full border border-[var(--border)] bg-[var(--card)]">Rejim: <strong>${lr.dominant_regime||'—'}</strong></span>` +
        `<span class="px-2 py-0.5 rounded-full border" style="border-color:${ksCol};color:${ksCol}">Kill-Switch: ${ks}</span>`;
      document.getElementById('footer-trials').textContent =
        `Kümülatif N_trials: ${(D.cumulative_trials||0).toLocaleString('en-US')} | GVZ/VRP Çift-OOS: ${D.p13_summary.dual_oos_positive_count||0}/${D.p13_summary.n_survivors||0}`;
    }

    function updateKPIs() {
      const m = mult();
      const cap = state.capital;
      const p12 = (D.p12_comparison && D.p12_comparison.PHASE12_RECOVERY_CC_EXP3) || {};
      const annPct = (p12.mean_annual_return_fixed_pct || 0) * m;
      const ddPct = (p12.max_dd_pct_compounding || 0) * m;
      const wdPct = (p12.worst_day_pct || 0) * m;
      const f24 = ((D.p12_fresh_audit || {})['2024-01-01'] || {}).fresh_account || {};
      const f24Pct = (f24.total_return_pct || 0) * m;
      const fwdSt = (D.forward || {}).portfolio_state || {};

      document.getElementById('cap-display').textContent = fmtUSD(cap);
      document.getElementById('risk-display').textContent = `${state.riskPct.toFixed(2)}% (${fmtUSD(cap * state.riskPct / 100)})`;

      document.getElementById('kpi-ann').textContent = `${fmtUSD(cap * annPct / 100)}/yıl`;
      document.getElementById('kpi-ann-sub').textContent = `${fmtPct(annPct, 1)} · Sh=${(p12.sharpe_ddof1||0).toFixed(2)}`;
      document.getElementById('kpi-fresh24').textContent = fmtUSD(cap * f24Pct / 100);
      document.getElementById('kpi-fresh24').style.color = f24Pct >= 0 ? cssVar('--success', '#16a34a') : cssVar('--error', '#dc2626');
      document.getElementById('kpi-fresh24-sub').textContent = `${fmtPct(f24Pct, 1)} (${(f24.mean_scale||0).toFixed(1)}x ölçek)`;
      document.getElementById('kpi-dd').textContent = fmtUSD(-cap * ddPct / 100);
      document.getElementById('kpi-dd-sub').textContent = `-${ddPct.toFixed(2)}% (limit %10)`;
      document.getElementById('kpi-wd').textContent = fmtUSD(cap * wdPct / 100);
      document.getElementById('kpi-fwd').textContent = `${fwdSt.n_open_forward_positions||0} açık / ${fwdSt.n_live_entries_now||0} sinyal`;
      document.getElementById('kpi-fwd-sub').textContent = `Son 60g: ${(fwdSt.recent_closed_total_r||0)>=0?'+':''}${(fwdSt.recent_closed_total_r||0).toFixed(2)}R`;
    }

    function sizeCanvas(cv) {
      const dpr = window.devicePixelRatio || 1;
      const rect = cv.getBoundingClientRect();
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(140, Math.floor(rect.height));
      cv.width = w * dpr;
      cv.height = h * dpr;
      const ctx = cv.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, w, h };
    }

    function drawEquityChart() {
      const cv = document.getElementById('equity-canvas');
      if (!cv || cv.offsetParent === null) return;
      const { ctx, w, h } = sizeCanvas(cv);
      const dates = D.equity.dates || [];
      if (!dates.length) return;

      let lo = 0;
      if (state.eqRange === 'oos') lo = dates.findIndex(d => d >= '2022-01-01');
      if (state.eqRange === 'h24') lo = dates.findIndex(d => d >= '2024-01-01');
      let hi = dates.length;
      if (state.eqRange === 'disc') { const f = dates.findIndex(d => d > '2021-12-31'); if (f > 0) hi = f; }
      if (lo < 0) lo = 0;

      const m = mult();
      const cap = state.capital;
      const cfg = [
        { k: 'PHASE12', label: 'Phase 12 Recovery', c: cssVar('--chart-1', '#059669'), lw: 2.3 },
        { k: 'PHASE11', label: 'Phase 11 CC', c: cssVar('--chart-2', '#d97706'), lw: 1.7 },
        { k: 'PHASE10', label: 'Phase 10 WFO', c: cssVar('--chart-3', '#2563eb'), lw: 1.4 },
        { k: 'FROZEN', label: 'Frozen Kontrol', c: cssVar('--muted-foreground', '#6b7280'), lw: 1.2 },
        { k: 'NAIVE', label: 'Naive Greedy', c: cssVar('--error', '#dc2626'), lw: 1.2 },
      ];

      const paths = cfg.map(item => {
        const sr = D.equity.series[item.k];
        if (!sr) return null;
        const baseR = sr.cum_r[lo] || 0;
        const vals = sr.cum_r.slice(lo, hi).map(r => cap * (1 + ((r - baseR) * 0.01 * m)));
        return { ...item, vals };
      }).filter(Boolean);

      let minV = Infinity, maxV = -Infinity;
      paths.forEach(p => p.vals.forEach(v => { if (v < minV) minV = v; if (v > maxV) maxV = v; }));
      if (!isFinite(minV)) return;
      if (minV === maxV) maxV = minV + 1;
      const padL = 68, padR = 16, padT = 16, padB = 26;
      const pw = w - padL - padR, ph = h - padT - padB;
      const sx = i => padL + (i / Math.max(1, hi - lo - 1)) * pw;
      const sy = v => padT + (1 - (v - minV) / (maxV - minV)) * ph;

      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = cssVar('--border', '#e5e7eb');
      ctx.fillStyle = cssVar('--muted-foreground', '#6b7280');
      ctx.font = '12px sans-serif';
      for (let g = 0; g <= 4; g++) {
        const v = minV + (maxV - minV) * (g / 4);
        const y = sy(v);
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillText(fmtUSD(v), 4, y + 4);
      }
      ctx.fillText(dates[lo], padL, h - 6);
      ctx.fillText(dates[hi - 1], Math.max(padL, w - padR - 72), h - 6);

      paths.forEach(p => {
        ctx.strokeStyle = p.c; ctx.lineWidth = p.lw;
        ctx.beginPath();
        p.vals.forEach((v, i) => { if (i === 0) ctx.moveTo(sx(i), sy(v)); else ctx.lineTo(sx(i), sy(v)); });
        ctx.stroke();
      });

      document.getElementById('eq-legend').innerHTML = paths.map(p =>
        `<span class="flex items-center gap-1.5"><span class="w-3 h-0.5 inline-block" style="background:${p.c}"></span>${p.label} (<strong>${fmtUSD(p.vals[p.vals.length-1])}</strong>)</span>`
      ).join('');
    }

    function renderOverview() {
      const m = mult();
      const tb = document.getElementById('model-comp-body');
      const comp = D.p12_comparison || {};
      tb.innerHTML = Object.entries(comp).map(([k, s]) =>
        `<tr class="border-b border-[var(--border)]">
          <td class="py-1.5 pr-2 font-mono">${k.replace('PHASE','P').replace('_CHAMPION_CHALLENGER_EXP3',' CC')}</td>
          <td class="py-1.5 px-1 text-right font-mono">${fmtPct((s.mean_annual_return_fixed_pct||0)*m, 1)}</td>
          <td class="py-1.5 px-1 text-right font-mono">${(s.sharpe_ddof1||0).toFixed(2)}</td>
          <td class="py-1.5 px-1 text-right font-mono">${((s.max_dd_pct_compounding||0)*m).toFixed(1)}%</td>
          <td class="py-1.5 px-1 text-right font-mono">${s.challenger_swaps||0}</td>
        </tr>`
      ).join('');

      const edges = D.p12_five_edges || {};
      const eItems = [
        ['Bilgi Avantajı', edges.information_edge],
        ['Analitik Avantaj', edges.analytical_edge],
        ['Yapısal Avantaj', edges.structural_edge],
        ['Kapasite Avantajı', edges.capacity_edge],
        ['Adaptif Avantaj', edges.adaptive_edge],
      ];
      document.getElementById('edges-bars').innerHTML = eItems.map(([lbl, obj]) => {
        const sc = obj ? obj.score : 0;
        return `<div class="space-y-0.5">
          <div class="flex justify-between text-xs"><span>${lbl}</span><span class="font-mono font-semibold">${sc.toFixed(1)}/100</span></div>
          <div class="w-full h-2 rounded bg-[var(--background)] border border-[var(--border)] overflow-hidden">
            <div class="h-full" style="width:${Math.min(100,sc)}%;background:var(--primary)"></div>
          </div>
        </div>`;
      }).join('');

      const gates = D.p12_gates || {};
      document.getElementById('gates-chips').innerHTML = Object.entries(gates).map(([k, ok]) =>
        `<span class="px-2 py-0.5 rounded-full text-xs border" style="border-color:${ok?'var(--success)':'var(--error)'};color:${ok?'var(--success)':'var(--error)'}">${ok?'✓':'✗'} ${k}</span>`
      ).join('');

      renderSpotlight();
      renderLeaderboard();
    }

    function renderSpotlight() {
      const box = document.getElementById('spotlight-grid');
      if (!box) return;
      const baseRiskUSD = state.capital * (state.riskPct / 100) * state.profileMult;
      const lb = D.leaderboard || [];
      const champs = lb.filter(r => r.grp === 'Aktif Champion')
        .sort((a, b) => (b.val_r + b.hold_r) - (a.val_r + a.hold_r))
        .slice(0, 3);
      const topNew = lb.filter(r => r.grp !== 'Aktif Champion' && r.dual_oos)
        .sort((a, b) => (b.val_r + b.hold_r) - (a.val_r + a.hold_r))
        .slice(0, 1);

      const picks = [
        ...champs.map((r, i) => ({ r, badge: `#${i + 1} Aktif Şampiyon`, col: 'var(--primary)' })),
        ...topNew.map(r => ({ r, badge: 'En Güçlü Yeni Aday', col: 'var(--success)' })),
      ];
      box.innerHTML = picks.map(({ r, badge, col }) => {
        const oosR = (r.val_r || 0) + (r.hold_r || 0);
        const holdR = r.hold_r || 0;
        const wText = r.w_pct > 0 ? `EXP3 Ağırlık: ${r.w_pct.toFixed(1)}%` : r.grp;
        return `<div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] space-y-1 text-xs min-w-0">
          <div class="flex items-center justify-between gap-1">
            <span class="px-1.5 py-0.5 rounded border font-medium" style="border-color:${col};color:${col}">${badge}</span>
            <span class="font-semibold">${r.sym} · ${r.tf}</span>
          </div>
          <div class="font-mono font-semibold text-[var(--foreground)] truncate" title="${r.fam || r.sid}">${r.fam || r.sid}</div>
          <div class="font-mono font-semibold" style="color:${oosR >= 0 ? 'var(--success)' : 'var(--error)'}">
            Toplam OOS: ${oosR >= 0 ? '+' : ''}${oosR.toFixed(1)}R (${fmtUSD(oosR * baseRiskUSD)})
          </div>
          <div class="text-[var(--muted-foreground)] font-mono">2024–26: ${holdR >= 0 ? '+' : ''}${holdR.toFixed(1)}R · PF ${(r.pf || 0).toFixed(2)}</div>
          <div class="text-[var(--muted-foreground)] truncate">${wText} · ${r.health}</div>
        </div>`;
      }).join('');
    }

    function renderLeaderboard() {
      const grp = document.getElementById('lb-group').value;
      const sortBy = (document.getElementById('lb-sort') && document.getElementById('lb-sort').value) || 'oos';
      const dualOnly = document.getElementById('lb-dual').checked;
      const baseRiskUSD = state.capital * (state.riskPct / 100) * state.profileMult;
      const rows = (D.leaderboard || []).filter(r => (grp === 'ALL' || r.grp === grp) && (!dualOnly || r.dual_oos)).slice();
      rows.sort((a, b) => {
        if (sortBy === 'hold') return (b.hold_r || 0) - (a.hold_r || 0);
        if (sortBy === 'weight') return (b.w_pct || 0) - (a.w_pct || 0);
        if (sortBy === 'pf') return (b.pf || 0) - (a.pf || 0);
        return ((b.val_r || 0) + (b.hold_r || 0)) - ((a.val_r || 0) + (a.hold_r || 0));
      });
      const tb = document.getElementById('lb-body');
      tb.innerHTML = rows.slice(0, 100).map((r, i) => {
        const oosR = (r.val_r || 0) + (r.hold_r || 0);
        const hCol = r.health === 'HEALTHY' || r.health === 'DUAL_OOS_OK' ? 'var(--success)'
                   : (r.health === 'WATCH' ? 'var(--warning)' : (r.health.includes('FAIL') || r.health.includes('PROBATION') ? 'var(--error)' : 'var(--muted-foreground)'));
        return `<tr class="border-b border-[var(--border)]">
          <td class="py-1.5 pr-1.5 font-mono text-[var(--muted-foreground)]">${i + 1}</td>
          <td class="py-1.5 pr-2"><div class="font-semibold font-mono">${r.fam || r.sid}</div><div class="text-[var(--muted-foreground)] font-mono">${r.sid.slice(0,22)}</div></td>
          <td class="py-1.5 px-1.5">${r.grp}</td>
          <td class="py-1.5 px-1.5">${r.sym} ${r.tf}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${r.w_pct>0?r.w_pct.toFixed(1)+'%':'—'}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${r.disc_r>=0?'+':''}${r.disc_r.toFixed(1)}</td>
          <td class="py-1.5 px-1.5 text-right font-mono" style="color:${r.val_r>=0?'var(--success)':'var(--error)'}">${r.val_r>=0?'+':''}${r.val_r.toFixed(1)}</td>
          <td class="py-1.5 px-1.5 text-right font-mono" style="color:${r.hold_r>=0?'var(--success)':'var(--error)'}">${r.hold_r>=0?'+':''}${r.hold_r.toFixed(1)}</td>
          <td class="py-1.5 px-1.5 text-right font-mono font-semibold" style="color:${oosR>=0?'var(--success)':'var(--error)'}">${oosR>=0?'+':''}${oosR.toFixed(1)}R (${fmtUSD(oosR * baseRiskUSD)})</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${r.pf.toFixed(2)} / ${r.wr.toFixed(0)}%</td>
          <td class="py-1.5 pl-1.5" style="color:${hCol}">${r.health}</td>
        </tr>`;
      }).join('') || `<tr><td colspan="11" class="py-4 text-center text-[var(--muted-foreground)]">Bu filtrede strateji yok.</td></tr>`;
    }

    function renderForward() {
      const fwd = D.forward || {};
      const scaleFactor = (state.capital / (fwd.capital_usd || 100000)) * (state.riskPct / ((fwd.base_risk_pct || 0.01) * 100)) * state.profileMult;
      const st = fwd.portfolio_state || {};
      document.getElementById('fwd-meta').textContent =
        `Güncelleme: ${fwd.generated_utc || '—'} · Ölçek: ${st.portfolio_scale || 1}x · Makro: ${st.macro_regime || '—'}`;

      const ops = fwd.open_positions || [];
      document.getElementById('fwd-open-body').innerHTML = ops.length ? ops.map(o => {
        const pnl = o.unrealized_pnl_usd_base * scaleFactor;
        const rsk = o.risk_usd_base * scaleFactor;
        const pCol = pnl >= 0 ? 'var(--success)' : 'var(--error)';
        return `<tr class="border-b border-[var(--border)]">
          <td class="py-1.5 pr-2">${o.role}</td>
          <td class="py-1.5 px-1.5 font-semibold">${o.symbol} ${o.timeframe}</td>
          <td class="py-1.5 px-1.5 font-mono">${o.family}</td>
          <td class="py-1.5 px-1.5 font-semibold" style="color:${o.direction==='LONG'?'var(--success)':'var(--error)'}">${o.direction}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${o.entry_price}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${o.current_price}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${o.stop_loss} / ${o.take_profit ?? 'Trail'}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${fmtUSD(rsk, 0)}</td>
          <td class="py-1.5 pl-1.5 text-right font-mono font-semibold" style="color:${pCol}">${o.unrealized_r>=0?'+':''}${o.unrealized_r.toFixed(2)}R (${fmtUSD(pnl, 0)})</td>
        </tr>`;
      }).join('') : `<tr><td colspan="9" class="py-4 text-center text-[var(--muted-foreground)]">Son kapanan barda açık paper pozisyon yok (nakit beklemede).</td></tr>`;

      const cards = fwd.signal_cards || [];
      document.getElementById('signal-cards-grid').innerHTML = cards.map(c => {
        const actCol = c.action === 'LONG' ? 'var(--success)' : (c.action === 'SHORT' ? 'var(--error)' : 'var(--muted-foreground)');
        const rsk = c.dynamic_risk_usd * scaleFactor;
        return `<div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] space-y-1 text-xs">
          <div class="flex items-center justify-between gap-1">
            <span class="font-semibold">${c.symbol} · ${c.timeframe}</span>
            <span class="font-semibold px-1.5 py-0.5 rounded border" style="border-color:${actCol};color:${actCol}">${c.action}</span>
          </div>
          <div class="font-mono text-[var(--muted-foreground)] truncate">${c.family}</div>
          <div class="flex justify-between"><span>Ağırlık: <strong>${c.dynamic_weight_pct}%</strong></span><span>Risk: <strong class="font-mono">${fmtUSD(rsk, 0)}</strong></span></div>
          <div class="text-[var(--muted-foreground)]">Ref: <span class="font-mono">${c.entry_ref_price}</span> · Rol: ${c.role==='CHAMPION'?'Champion':'Pilot'}</div>
          <div class="text-[var(--muted-foreground)]">Son: ${c.last_signal_action} (${(c.last_signal_ts_utc||'').slice(0,10)}) · ${c.health_status}</div>
        </div>`;
      }).join('');

      const cl = fwd.recent_closed_trades || [];
      document.getElementById('fwd-closed-body').innerHTML = cl.length ? cl.slice(0, 60).map(t => {
        const pnl = t.net_pnl_usd_base * scaleFactor;
        const pCol = t.realized_r >= 0 ? 'var(--success)' : 'var(--error)';
        return `<tr class="border-b border-[var(--border)]">
          <td class="py-1.5 pr-2 font-mono">${t.exit_ts_utc}</td>
          <td class="py-1.5 px-1.5">${t.symbol} ${t.timeframe}</td>
          <td class="py-1.5 px-1.5 font-mono">${t.family}</td>
          <td class="py-1.5 px-1.5">${t.direction}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${t.entry_price} → ${t.exit_price}</td>
          <td class="py-1.5 px-1.5">${t.exit_reason}</td>
          <td class="py-1.5 pl-1.5 text-right font-mono" style="color:${pCol}">${t.realized_r>=0?'+':''}${t.realized_r.toFixed(2)}R (${fmtUSD(pnl, 0)})</td>
        </tr>`;
      }).join('') : `<tr><td colspan="7" class="py-4 text-center text-[var(--muted-foreground)]">Son 60 günde kapanan paper işlem bulunamadı.</td></tr>`;
    }

    function initTradeFilters() {
      const syms = [...new Set((D.trades || []).map(t => t.sym))].sort();
      const sel = document.getElementById('tr-sym');
      syms.forEach(s => { const o = document.createElement('option'); o.value = s; o.textContent = s; sel.appendChild(o); });
    }

    function renderTrades() {
      const sym = document.getElementById('tr-sym').value;
      const grp = document.getElementById('tr-grp').value;
      const per = document.getElementById('tr-period').value;
      const dir = document.getElementById('tr-dir').value;
      const baseRiskUSD = state.capital * (state.riskPct / 100) * state.profileMult;

      const list = (D.trades || []).filter(t =>
        (sym === 'ALL' || t.sym === sym) && (grp === 'ALL' || t.grp === grp) &&
        (per === 'ALL' || t.period === per) && (dir === 'ALL' || t.dir === dir)
      );
      const totR = list.reduce((a, b) => a + b.r, 0);
      const wins = list.filter(t => t.r > 0).length;
      document.getElementById('trade-stats').textContent =
        `${list.length} işlem | Win: ${list.length?(wins/list.length*100).toFixed(1):0}% | Toplam: ${totR>=0?'+':''}${totR.toFixed(2)}R (${fmtUSD(totR * baseRiskUSD)})`;

      document.getElementById('tr-body').innerHTML = list.slice(0, 120).map(t => {
        const col = t.r >= 0 ? 'var(--success)' : 'var(--error)';
        return `<tr class="border-b border-[var(--border)]">
          <td class="py-1.5 pr-2 font-mono">${t.ex_ts}</td>
          <td class="py-1.5 px-1.5">${t.period}</td>
          <td class="py-1.5 px-1.5">${t.sym} ${t.tf}</td>
          <td class="py-1.5 px-1.5 font-mono">${t.fam}</td>
          <td class="py-1.5 px-1.5">${t.dir}</td>
          <td class="py-1.5 px-1.5 text-right font-mono">${t.en_px} → ${t.ex_px}</td>
          <td class="py-1.5 px-1.5">${t.reason}</td>
          <td class="py-1.5 pl-1.5 text-right font-mono" style="color:${col}">${t.r>=0?'+':''}${t.r.toFixed(2)}R (${fmtUSD(t.r * baseRiskUSD)})</td>
        </tr>`;
      }).join('');

      // Mini cumulative R curve
      const cv = document.getElementById('trades-canvas');
      if (!cv || cv.offsetParent === null) return;
      const { ctx, w, h } = sizeCanvas(cv);
      ctx.clearRect(0, 0, w, h);
      if (list.length < 2) return;
      const chron = list.slice().reverse();
      let acc = 0;
      const pts = chron.map(t => { acc += t.r; return acc; });
      const mn = Math.min(0, ...pts), mx = Math.max(0.1, ...pts);
      const padL = 52, padR = 12, padT = 12, padB = 20;
      const sx = i => padL + (i / (pts.length - 1)) * (w - padL - padR);
      const sy = v => padT + (1 - (v - mn) / (mx - mn || 1)) * (h - padT - padB);
      ctx.strokeStyle = cssVar('--border', '#e5e7eb');
      ctx.beginPath(); ctx.moveTo(padL, sy(0)); ctx.lineTo(w - padR, sy(0)); ctx.stroke();
      ctx.fillStyle = cssVar('--muted-foreground', '#6b7280'); ctx.font = '12px sans-serif';
      ctx.fillText(mx.toFixed(1) + 'R', 4, padT + 10);
      ctx.fillText(mn.toFixed(1) + 'R', 4, h - padB);
      ctx.strokeStyle = acc >= 0 ? cssVar('--success', '#16a34a') : cssVar('--error', '#dc2626');
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((v, i) => { if (i === 0) ctx.moveTo(sx(i), sy(v)); else ctx.lineTo(sx(i), sy(v)); });
      ctx.stroke();
    }

    function renderDynamic() {
      const lr = D.registry.last_daily_regime || {};
      const probs = lr.regime_probs || {};
      const colors = ['var(--chart-1)', 'var(--chart-5)', 'var(--chart-3)', 'var(--warning)', 'var(--error)'];
      document.getElementById('regime-bars').innerHTML = Object.entries(probs).map(([k, v], i) =>
        `<div class="space-y-0.5 text-xs">
          <div class="flex justify-between"><span>${k}</span><span class="font-mono font-semibold">${(v*100).toFixed(1)}%</span></div>
          <div class="w-full h-2.5 rounded bg-[var(--background)] border border-[var(--border)] overflow-hidden">
            <div class="h-full" style="width:${(v*100).toFixed(1)}%;background:${colors[i%colors.length]}"></div>
          </div>
        </div>`
      ).join('');
      document.getElementById('ks-summary').textContent =
        `Baskın: ${lr.dominant_regime||'—'} · Kill-Switch: ${lr.kill_switch_status||'NORMAL'} · Risk Throttle: ${lr.risk_throttle??1.0} · CompDD: ${lr.current_comp_dd_pct??0}% · İzleme (Watch): ${lr.n_watch??0} · İnceleme (Probation): ${lr.n_probation_demote_review??0}`;

      const stg = ((D.registry.funnel_last || {}).stages) || {};
      const maxS = Math.max(1, ...Object.values(stg));
      document.getElementById('funnel-bars').innerHTML = Object.entries(stg).map(([k, v]) =>
        `<div class="space-y-0.5 text-xs">
          <div class="flex justify-between"><span class="font-mono">${k}</span><span class="font-mono font-semibold">${v}</span></div>
          <div class="w-full h-2 rounded bg-[var(--background)] border border-[var(--border)] overflow-hidden">
            <div class="h-full" style="width:${(v/maxS*100).toFixed(1)}%;background:var(--primary)"></div>
          </div>
        </div>`
      ).join('');

      const props = D.registry.pending_proposals || [];
      document.getElementById('proposals-box').innerHTML = props.length ? props.map(p =>
        `<div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs space-y-1">
          <div class="flex flex-wrap justify-between gap-2">
            <span class="font-semibold">Teklif <code class="font-mono">${p.proposal_id}</code>: <span style="color:var(--error)">${p.demoted_champion}</span> → <span style="color:var(--success)">${p.promoted_challenger}</span></span>
            <span class="px-2 py-0.5 rounded-full border border-[var(--warning)] text-[var(--warning)]">${p.status}</span>
          </div>
          <div class="text-[var(--muted-foreground)]">Eski Hazard: <strong>${p.champion_decay_hazard}</strong> (t126 Sh=${p.champion_t126_sharpe}) · Aday t63 Sh=<strong>${p.challenger_t63_sharpe}</strong> · Corr=${p.challenger_max_corr} · Cost1.5x=${p.challenger_cost15_ok?'PASS':'FAIL'}</div>
          <div class="text-[var(--muted-foreground)]">İnsan Onayı: <strong>${p.human_approved?'ONAYLI':'BEKLİYOR'}</strong> — ${p.notes}</div>
        </div>`
      ).join('') : `<div class="text-xs text-[var(--muted-foreground)]">Bekleyen terfi teklifi yok.</div>`;
    }

    function runMonteCarlo() {
      const cv = document.getElementById('mc-canvas');
      if (!cv || cv.offsetParent === null) return;
      const poolKey = document.getElementById('mc-regime').value;
      const horizon = parseInt(document.getElementById('mc-horizon').value, 10) || 180;
      const pool = (D.mc_pools || {})[poolKey] || [];
      if (pool.length < 10) return;

      const m = mult();
      const cap = state.capital;
      const nPaths = 200;
      const blockLen = 10;
      const paths = [];
      const maxDDs = [];
      let hitP10 = 0, hitM10 = 0;

      for (let p = 0; p < nPaths; p++) {
        let eq = cap, pk = cap, mdd = 0, b10 = false, f10 = false;
        const arr = [eq];
        let idx = Math.floor(Math.random() * pool.length);
        for (let d = 0; d < horizon; d++) {
          if (d % blockLen === 0) idx = Math.floor(Math.random() * pool.length);
          const r = pool[(idx + (d % blockLen)) % pool.length] * m;
          eq *= Math.max(0.01, 1 + r);
          if (eq > pk) pk = eq;
          const dd = (pk - eq) / pk;
          if (dd > mdd) mdd = dd;
          if (!b10 && eq >= cap * 1.10) b10 = true;
          if (!f10 && dd >= 0.10) f10 = true;
          arr.push(eq);
        }
        paths.push(arr);
        maxDDs.push(mdd * 100);
        if (b10 && !f10) hitP10++;
        if (f10) hitM10++;
      }

      const pct = (vals, q) => { const s = vals.slice().sort((a,b)=>a-b); return s[Math.floor((s.length-1)*q)]; };
      const p10 = [], p50 = [], p90 = [];
      for (let d = 0; d <= horizon; d++) {
        const col = paths.map(pa => pa[d]);
        p10.push(pct(col, 0.10)); p50.push(pct(col, 0.50)); p90.push(pct(col, 0.90));
      }

      const { ctx, w, h } = sizeCanvas(cv);
      const minV = Math.min(...p10) * 0.98, maxV = Math.max(...p90) * 1.02;
      const padL = 68, padR = 16, padT = 16, padB = 26;
      const sx = i => padL + (i / horizon) * (w - padL - padR);
      const sy = v => padT + (1 - (v - minV) / (maxV - minV || 1)) * (h - padT - padB);

      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = cssVar('--border', '#e5e7eb'); ctx.fillStyle = cssVar('--muted-foreground', '#6b7280'); ctx.font = '12px sans-serif';
      for (let g = 0; g <= 4; g++) {
        const v = minV + (maxV - minV) * (g / 4);
        const y = sy(v);
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillText(fmtUSD(v), 4, y + 4);
      }
      ctx.fillText('Bugün', padL, h - 6);
      ctx.fillText(`+${horizon} gün`, w - padR - 58, h - 6);

      // Shade P10-P90
      ctx.fillStyle = cssVar('--primary', '#2563eb') + '22';
      ctx.beginPath();
      p90.forEach((v, i) => { if (i === 0) ctx.moveTo(sx(i), sy(v)); else ctx.lineTo(sx(i), sy(v)); });
      for (let i = horizon; i >= 0; i--) ctx.lineTo(sx(i), sy(p10[i]));
      ctx.closePath(); ctx.fill();

      const line = (arr, col, lw) => { ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); arr.forEach((v,i)=>{ if(i===0)ctx.moveTo(sx(i),sy(v));else ctx.lineTo(sx(i),sy(v));}); ctx.stroke(); };
      line(p90, cssVar('--success', '#16a34a'), 1.6);
      line(p50, cssVar('--primary', '#2563eb'), 2.4);
      line(p10, cssVar('--error', '#dc2626'), 1.6);

      const medDD = pct(maxDDs, 0.50);
      document.getElementById('mc-stats').innerHTML =
        `<div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Kötümser (P10)</div><div class="font-mono font-semibold" style="color:var(--error)">${fmtUSD(p10[horizon])}</div></div>` +
        `<div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Medyan (P50)</div><div class="font-mono font-semibold" style="color:var(--primary)">${fmtUSD(p50[horizon])}</div></div>` +
        `<div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">İyimser (P90)</div><div class="font-mono font-semibold" style="color:var(--success)">${fmtUSD(p90[horizon])}</div></div>` +
        `<div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Medyan MaksDD / +%10</div><div class="font-mono font-semibold">-${medDD.toFixed(1)}% · ${(hitP10/nPaths*100).toFixed(0)}%</div></div>`;
    }

    function setTab(t) {
      state.tab = t;
      document.querySelectorAll('.tab-panel').forEach(el => el.classList.add('hidden'));
      document.getElementById('tab-' + t).classList.remove('hidden');
      document.querySelectorAll('.tab-btn').forEach(b => {
        const active = b.dataset.tab === t;
        b.style.background = active ? cssVar('--primary', '#2563eb') : 'transparent';
        b.style.color = active ? cssVar('--primary-foreground', '#ffffff') : cssVar('--foreground', '#111827');
      });
      if (t === 'overview') drawEquityChart();
      if (t === 'trades') renderTrades();
      if (t === 'montecarlo') runMonteCarlo();
    }

    function redrawAll() {
      updateKPIs();
      renderOverview();
      renderForward();
      renderTrades();
      renderDynamic();
      setTab(state.tab);
    }

    // Event bindings
    document.querySelectorAll('.tab-btn').forEach(b => b.addEventListener('click', () => setTab(b.dataset.tab)));
    document.querySelectorAll('.cap-btn').forEach(b => b.addEventListener('click', () => {
      state.capital = parseFloat(b.dataset.cap);
      document.getElementById('cap-input').value = state.capital;
      redrawAll();
    }));
    document.getElementById('cap-input').addEventListener('input', e => {
      const v = parseFloat(e.target.value);
      if (v >= 100) { state.capital = v; redrawAll(); }
    });
    document.getElementById('risk-slider').addEventListener('input', e => {
      state.riskPct = parseFloat(e.target.value); redrawAll();
    });
    document.getElementById('profile-select').addEventListener('change', e => {
      state.profileMult = parseFloat(e.target.value); redrawAll();
    });
    document.querySelectorAll('.rng-btn').forEach(b => b.addEventListener('click', () => {
      state.eqRange = b.dataset.range; drawEquityChart();
    }));
    document.getElementById('lb-group').addEventListener('change', renderLeaderboard);
    document.getElementById('lb-sort').addEventListener('change', renderLeaderboard);
    document.getElementById('lb-dual').addEventListener('change', renderLeaderboard);
    ['tr-sym', 'tr-grp', 'tr-period', 'tr-dir'].forEach(id => document.getElementById(id).addEventListener('change', renderTrades));
    document.getElementById('mc-regime').addEventListener('change', runMonteCarlo);
    document.getElementById('mc-horizon').addEventListener('change', runMonteCarlo);
    document.getElementById('mc-run').addEventListener('click', runMonteCarlo);
    window.addEventListener('themechange', redrawAll);
    window.addEventListener('resize', () => { if (state.tab === 'overview') drawEquityChart(); if (state.tab === 'trades') renderTrades(); if (state.tab === 'montecarlo') runMonteCarlo(); });

    initHeader();
    initTradeFilters();
    redrawAll();
  </script>
</body>
</html>
"""


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build interactive Turkish HTML dashboard")
    ap.add_argument("--compact-out", type=Path, default=None, help="Optional output path for compact artifact HTML")
    args = ap.parse_args()
    out_html = build_dashboard(ROOT, compact_out=args.compact_out)
    print(f"Built interactive dashboard: {out_html} ({out_html.stat().st_size:,} bytes)")
    if args.compact_out is not None and args.compact_out.exists():
        print(f"Built compact dashboard: {args.compact_out} ({args.compact_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
