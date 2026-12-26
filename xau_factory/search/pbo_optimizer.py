"""Discovery-Only Durability Auditing & Iterative CPCV PBO-Minimizing Sleeve Selector.

Strictly operates inside Discovery (<= 2021-12-31 UTC) — ZERO peeking at 2022–2026!
Addresses Phase 2 (PBO=0.9286) and Phase 3 (PBO=0.5857) by evaluating multi-era &
historical stress-year durability and iteratively pruning/swapping high-PBO sleeves
using leave-one-out CPCV strictly on Discovery returns.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.backtest.models import TradeRecord
from xau_factory.validation.scientific_suite import cpcv_pbo

HISTORICAL_STRESS_YEARS: tuple[int, ...] = (2008, 2013, 2014, 2015, 2018, 2020)


def evaluate_discovery_durability(
    trades: list[TradeRecord],
    disc_end_year: int = 2021,
) -> dict[str, Any]:
    """Compute annual, 3-era, worst-year, and historical stress-era durability in Discovery."""
    d_tr = [t for t in trades if t.exit_year <= disc_end_year]
    if not d_tr:
        return {
            "n_disc_trades": 0,
            "annual_r": {},
            "era_r": [0.0, 0.0, 0.0],
            "era_pos_count": 0,
            "era_stability": 0.0,
            "worst_disc_year_r": 0.0,
            "stress_era_r": 0.0,
            "stress_years_covered": 0,
            "yrs_pos": 0,
            "yrs_total": 0,
        }

    annual_r: dict[int, float] = {}
    for t in d_tr:
        yr = int(t.exit_year)
        annual_r[yr] = annual_r.get(yr, 0.0) + float(t.realized_r)
    y_min = min(annual_r.keys())
    y_max = disc_end_year
    full_yrs = list(range(y_min, y_max + 1))
    yr_vals = [annual_r.get(y, 0.0) for y in full_yrs]

    chunks = [c for c in np.array_split(np.arange(len(full_yrs)), 3) if len(c) > 0]
    era_r = [float(sum(yr_vals[int(i)] for i in ch)) for ch in chunks]
    era_pos_count = int(sum(1 for e in era_r if e > 0.0))
    mean_era = float(np.mean(era_r)) if era_r else 0.0
    era_stab = float(min(era_r) / max(mean_era, 1e-6)) if mean_era > 0.0 else 0.0

    stress_covered = [y for y in HISTORICAL_STRESS_YEARS if y_min <= y <= y_max]
    stress_r = float(sum(annual_r.get(y, 0.0) for y in stress_covered))

    return {
        "n_disc_trades": len(d_tr),
        "annual_r": {int(k): round(float(v), 3) for k, v in sorted(annual_r.items())},
        "era_r": [round(e, 3) for e in era_r],
        "era_pos_count": era_pos_count,
        "era_stability": round(era_stab, 4),
        "worst_disc_year_r": round(float(min(yr_vals)), 3),
        "stress_era_r": round(stress_r, 3),
        "stress_years_covered": len(stress_covered),
        "yrs_pos": int(sum(1 for v in yr_vals if v > 0.0)),
        "yrs_total": len(full_yrs),
    }


def _eval_long_and_overlap_pbo(
    disc_daily_active: pd.DataFrame,
    selected: list[str],
    active_start_days: dict[str, int],
    long_cut_day: int,
    overlap_start_day: int,
) -> tuple[float, float, float]:
    """Return `(pbo_long, mean_oos_sr_long, pbo_overlap)` strictly inside Discovery."""
    long_cols = [c for c in selected if active_start_days.get(c, 10**9) <= long_cut_day]
    if len(long_cols) >= 2:
        mat_l = disc_daily_active[long_cols].fillna(0.0).to_numpy(np.float64)
        res_l = cpcv_pbo(mat_l, n_splits=8, purge_days=5)
        pbo_l = float(res_l.get("pbo", 1.0))
        oos_sr_l = float(res_l.get("mean_oos_sharpe", 0.0))
    else:
        pbo_l, oos_sr_l = 1.0, 0.0

    ov_df = disc_daily_active.loc[disc_daily_active.index >= overlap_start_day, selected].fillna(0.0)
    if len(selected) >= 2 and len(ov_df) >= 120:
        res_ov = cpcv_pbo(ov_df.to_numpy(np.float64), n_splits=6, purge_days=5)
        pbo_ov = float(res_ov.get("pbo", 1.0))
    else:
        pbo_ov = 1.0
    return pbo_l, oos_sr_l, pbo_ov


def select_low_pbo_sleeves_discovery(
    disc_daily_active: pd.DataFrame,
    sleeve_scores: dict[str, float],
    sleeve_assets: dict[str, str],
    active_start_days: dict[str, int],
    max_corr: float = 0.30,
    max_sleeves: int = 14,
    max_per_asset: int = 2,
    target_pbo: float = 0.30,
) -> tuple[list[str], dict[str, Any]]:
    """Select uncorrelated sleeves and iteratively prune/swap to minimize Discovery CPCV PBO.

    Strictly uses Discovery daily returns (`<= 2021-12-31`).
    """
    long_cut = int(pd.Timestamp("2006-01-01", tz="UTC").value // 86_400_000_000_000)
    overlap_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // 86_400_000_000_000)

    ranked = sorted(
        [c for c in disc_daily_active.columns if c in sleeve_scores and disc_daily_active[c].dropna().std(ddof=1) > 1e-12],
        key=lambda c: sleeve_scores[c],
        reverse=True,
    )
    corr = disc_daily_active[ranked].corr(min_periods=60).fillna(0.0)

    selected: list[str] = []
    asset_cnt: dict[str, int] = {}
    reserves: list[str] = []
    for cand in ranked:
        asset = sleeve_assets.get(cand, cand.split("_")[0])
        if asset_cnt.get(asset, 0) >= max_per_asset or len(selected) >= max_sleeves:
            reserves.append(cand)
            continue
        if any(abs(float(corr.loc[cand, sel])) >= max_corr for sel in selected):
            reserves.append(cand)
            continue
        selected.append(cand)
        asset_cnt[asset] = asset_cnt.get(asset, 0) + 1

    init_pbo_l, init_oos_sr, init_pbo_ov = _eval_long_and_overlap_pbo(
        disc_daily_active, selected, active_start_days, long_cut, overlap_start,
    )
    audit_steps: list[dict[str, Any]] = [{
        "step": 0,
        "action": "INIT",
        "pbo_long": round(init_pbo_l, 4),
        "pbo_overlap": round(init_pbo_ov, 4),
        "mean_oos_sr_long": round(init_oos_sr, 4),
        "n_selected": len(selected),
    }]

    cur_pbo_l, cur_oos_sr, cur_pbo_ov = init_pbo_l, init_oos_sr, init_pbo_ov
    step_num = 0
    max_iters = 16

    while cur_pbo_l > target_pbo and step_num < max_iters:
        long_cols = [c for c in selected if active_start_days.get(c, 10**9) <= long_cut]
        if len(long_cols) <= 4:
            break

        best_move: tuple[float, float, float, str, list[str], dict[str, Any]] | None = None
        # Try (a) swapping each long-history sleeve with uncorrelated long-history reserves
        long_reserves = [
            r for r in reserves
            if r not in selected and active_start_days.get(r, 10**9) <= long_cut
        ][:20]

        for drop_c in long_cols:
            # Drop option (only if we keep >= 4 long sleeves)
            cand_drop = [x for x in selected if x != drop_c]
            if len(long_cols) - 1 >= 4 and len(cand_drop) >= 4:
                pl, sr, pov = _eval_long_and_overlap_pbo(
                    disc_daily_active, cand_drop, active_start_days, long_cut, overlap_start,
                )
                if (pl < cur_pbo_l - 1e-4) and sr > 0.45:
                    score_key = (pl, pov, -sr)
                    if best_move is None or score_key < best_move[:3]:
                        best_move = (
                            pl, pov, -sr, "DROP", cand_drop,
                            {"action": f"DROP {drop_c}", "pbo_long": round(pl, 4), "pbo_overlap": round(pov, 4), "mean_oos_sr_long": round(sr, 4), "n_selected": len(cand_drop)},
                        )

            # Swap option
            base_wo = [x for x in selected if x != drop_c]
            ac_wo: dict[str, int] = {}
            for x in base_wo:
                ax = sleeve_assets.get(x, x.split("_")[0])
                ac_wo[ax] = ac_wo.get(ax, 0) + 1
            for res_c in long_reserves:
                ar = sleeve_assets.get(res_c, res_c.split("_")[0])
                if ac_wo.get(ar, 0) >= max_per_asset:
                    continue
                if any(abs(float(corr.loc[res_c, x])) >= max_corr for x in base_wo):
                    continue
                cand_swap = base_wo + [res_c]
                pl, sr, pov = _eval_long_and_overlap_pbo(
                    disc_daily_active, cand_swap, active_start_days, long_cut, overlap_start,
                )
                if (pl < cur_pbo_l - 1e-4) and sr > 0.45:
                    score_key = (pl, pov, -sr)
                    if best_move is None or score_key < best_move[:3]:
                        best_move = (
                            pl, pov, -sr, "SWAP", cand_swap,
                            {"action": f"SWAP {drop_c} -> {res_c}", "pbo_long": round(pl, 4), "pbo_overlap": round(pov, 4), "mean_oos_sr_long": round(sr, 4), "n_selected": len(cand_swap)},
                        )

        if best_move is None:
            break
        cur_pbo_l, cur_pbo_ov, neg_sr, _, selected, info = best_move
        cur_oos_sr = -neg_sr
        step_num += 1
        info["step"] = step_num
        audit_steps.append(info)

    return selected, {
        "target_pbo": target_pbo,
        "initial_pbo_long": round(init_pbo_l, 4),
        "final_pbo_long": round(cur_pbo_l, 4),
        "initial_pbo_overlap": round(init_pbo_ov, 4),
        "final_pbo_overlap": round(cur_pbo_ov, 4),
        "final_mean_oos_sr_long": round(cur_oos_sr, 4),
        "n_final_long_sleeves": sum(1 for c in selected if active_start_days.get(c, 10**9) <= long_cut),
        "steps": audit_steps,
    }


def evaluate_long_short_balance_discovery(
    trades: list[TradeRecord],
    disc_end_year: int = 2021,
) -> dict[str, Any]:
    """Compute Discovery-only long vs short trade counts, net R, and balance score (0..1)."""
    d_tr = [t for t in trades if t.exit_year <= disc_end_year]
    l_rs = [float(t.realized_r) for t in d_tr if int(t.direction) == 1]
    s_rs = [float(t.realized_r) for t in d_tr if int(t.direction) == -1]
    l_r = float(sum(l_rs))
    s_r = float(sum(s_rs))
    if l_r > 0.0 and s_r > 0.0:
        bal = min(l_r, s_r) / max(l_r, s_r)
    else:
        bal = 0.0
    return {
        "n_long": len(l_rs),
        "n_short": len(s_rs),
        "long_r": round(l_r, 3),
        "short_r": round(s_r, 3),
        "both_sides_positive": bool(l_r > 0.0 and s_r > 0.0),
        "ls_balance_score": round(float(bal), 4),
    }


def select_balanced_low_pbo_sleeves_discovery(
    disc_daily_active: pd.DataFrame,
    sleeve_scores: dict[str, float],
    sleeve_assets: dict[str, str],
    sleeve_classes: dict[str, str],
    active_start_days: dict[str, int],
    max_corr: float = 0.28,
    max_sleeves: int = 16,
    max_per_asset: int = 2,
    target_pbo: float = 0.25,
    preferred_classes: tuple[str, ...] = ("FX_Major", "Metals", "FX_Carry", "US_Index", "Energy", "Crypto"),
) -> tuple[list[str], dict[str, Any]]:
    """Seed up to 1 best durable sleeve per asset class, fill uncorrelated sleeves, then LOO-CPCV prune.

    Strictly operates inside Discovery (`<= 2021-12-31 UTC`).
    """
    long_cut = int(pd.Timestamp("2006-01-01", tz="UTC").value // 86_400_000_000_000)
    overlap_start = int(pd.Timestamp("2017-08-18", tz="UTC").value // 86_400_000_000_000)

    ranked = sorted(
        [c for c in disc_daily_active.columns if c in sleeve_scores and disc_daily_active[c].dropna().std(ddof=1) > 1e-12],
        key=lambda c: sleeve_scores[c],
        reverse=True,
    )
    corr = disc_daily_active[ranked].corr(min_periods=60).fillna(0.0)

    selected: list[str] = []
    asset_cnt: dict[str, int] = {}

    # Stage A: seed 1 best uncorrelated sleeve per asset class (ensures FX_Major/Metals/Energy crisis ballast)
    for cls in preferred_classes:
        for cand in ranked:
            if cand in selected or sleeve_classes.get(cand) != cls:
                continue
            asset = sleeve_assets.get(cand, cand.split("_")[0])
            if asset_cnt.get(asset, 0) >= max_per_asset or len(selected) >= max_sleeves:
                continue
            if any(abs(float(corr.loc[cand, sel])) >= max_corr for sel in selected):
                continue
            selected.append(cand)
            asset_cnt[asset] = asset_cnt.get(asset, 0) + 1
            break

    # Stage B: fill remaining slots greedily under strict correlation & asset caps
    reserves: list[str] = []
    for cand in ranked:
        if cand in selected:
            continue
        asset = sleeve_assets.get(cand, cand.split("_")[0])
        if asset_cnt.get(asset, 0) >= max_per_asset or len(selected) >= max_sleeves:
            reserves.append(cand)
            continue
        if any(abs(float(corr.loc[cand, sel])) >= max_corr for sel in selected):
            reserves.append(cand)
            continue
        selected.append(cand)
        asset_cnt[asset] = asset_cnt.get(asset, 0) + 1

    init_pbo_l, init_oos_sr, init_pbo_ov = _eval_long_and_overlap_pbo(
        disc_daily_active, selected, active_start_days, long_cut, overlap_start,
    )
    audit_steps: list[dict[str, Any]] = [{
        "step": 0,
        "action": "BALANCED_INIT",
        "pbo_long": round(init_pbo_l, 4),
        "pbo_overlap": round(init_pbo_ov, 4),
        "mean_oos_sr_long": round(init_oos_sr, 4),
        "n_selected": len(selected),
    }]

    cur_pbo_l, cur_oos_sr, cur_pbo_ov = init_pbo_l, init_oos_sr, init_pbo_ov
    step_num = 0
    max_iters = 18

    while cur_pbo_l > target_pbo and step_num < max_iters:
        long_cols = [c for c in selected if active_start_days.get(c, 10**9) <= long_cut]
        if len(long_cols) <= 5:
            break

        best_move: tuple[float, float, float, str, list[str], dict[str, Any]] | None = None
        long_reserves = [
            r for r in reserves
            if r not in selected and active_start_days.get(r, 10**9) <= long_cut
        ][:24]

        for drop_c in long_cols:
            cand_drop = [x for x in selected if x != drop_c]
            if len(long_cols) - 1 >= 5 and len(cand_drop) >= 5:
                pl, sr, pov = _eval_long_and_overlap_pbo(
                    disc_daily_active, cand_drop, active_start_days, long_cut, overlap_start,
                )
                if (pl < cur_pbo_l - 1e-4) and sr > 0.50:
                    score_key = (pl, pov, -sr)
                    if best_move is None or score_key < best_move[:3]:
                        best_move = (
                            pl, pov, -sr, "DROP", cand_drop,
                            {"action": f"DROP {drop_c}", "pbo_long": round(pl, 4), "pbo_overlap": round(pov, 4), "mean_oos_sr_long": round(sr, 4), "n_selected": len(cand_drop)},
                        )

            base_wo = [x for x in selected if x != drop_c]
            ac_wo: dict[str, int] = {}
            for x in base_wo:
                ax = sleeve_assets.get(x, x.split("_")[0])
                ac_wo[ax] = ac_wo.get(ax, 0) + 1
            for res_c in long_reserves:
                ar = sleeve_assets.get(res_c, res_c.split("_")[0])
                if ac_wo.get(ar, 0) >= max_per_asset:
                    continue
                if any(abs(float(corr.loc[res_c, x])) >= max_corr for x in base_wo):
                    continue
                cand_swap = base_wo + [res_c]
                pl, sr, pov = _eval_long_and_overlap_pbo(
                    disc_daily_active, cand_swap, active_start_days, long_cut, overlap_start,
                )
                if (pl < cur_pbo_l - 1e-4) and sr > 0.50:
                    score_key = (pl, pov, -sr)
                    if best_move is None or score_key < best_move[:3]:
                        best_move = (
                            pl, pov, -sr, "SWAP", cand_swap,
                            {"action": f"SWAP {drop_c} -> {res_c}", "pbo_long": round(pl, 4), "pbo_overlap": round(pov, 4), "mean_oos_sr_long": round(sr, 4), "n_selected": len(cand_swap)},
                        )

        if best_move is None:
            break
        cur_pbo_l, cur_pbo_ov, neg_sr, _, selected, info = best_move
        cur_oos_sr = -neg_sr
        step_num += 1
        info["step"] = step_num
        audit_steps.append(info)

    class_dist: dict[str, int] = {}
    for c in selected:
        cl = sleeve_classes.get(c, "Other")
        class_dist[cl] = class_dist.get(cl, 0) + 1

    return selected, {
        "target_pbo": target_pbo,
        "initial_pbo_long": round(init_pbo_l, 4),
        "final_pbo_long": round(cur_pbo_l, 4),
        "initial_pbo_overlap": round(init_pbo_ov, 4),
        "final_pbo_overlap": round(cur_pbo_ov, 4),
        "final_mean_oos_sr_long": round(cur_oos_sr, 4),
        "n_final_long_sleeves": sum(1 for c in selected if active_start_days.get(c, 10**9) <= long_cut),
        "class_distribution": class_dist,
        "steps": audit_steps,
    }
