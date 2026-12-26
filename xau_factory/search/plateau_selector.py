"""2D Parameter Plateau & 3-Era Consistency Selector (Anti-Overfitting Engine).

Replaces single-point argmax selection (which produced PBO=0.9286 in Phase 2)
with structured continuous (SL x Exit) neighborhood plateau auditing strictly
inside Discovery (<= 2021-12-31 UTC).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from xau_factory.backtest.models import SimParams
from xau_factory.data.asset_registry import AssetSpec
from xau_factory.exits.stop_loss import compute_sl_distance
from xau_factory.exits.take_profit import ExitPreset
from xau_factory.genome.compiler import FeatureBank


def build_plateau_sl_bank(
    bank: FeatureBank,
    spec: AssetSpec,
    compact: bool = False,
) -> tuple[np.ndarray, list[tuple[str, float, int]], list[int]]:
    """Build ordered SL matrix grouped into contiguous parameter families.

    Returns `(sl_mat, sl_specs, sl_group_ids)`:
      - Full (20 entries): atr(10), fixed_pct(4), volatility_gk(3), donchian_hh_ll(3).
      - Compact (9 entries, for ultra-scalp 2m..12m): atr(6), volatility_gk(3).
    """
    specs: list[tuple[str, float, int]] = []
    groups: list[int] = []

    if compact:
        for m in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            specs.append(("atr", m, 14))
            groups.append(0)
        for w in (1.0, 1.75, 2.5):
            specs.append(("volatility_gk", w, 20))
            groups.append(1)
    else:
        for m in (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0):
            specs.append(("atr", m, 14))
            groups.append(0)
        pcts = (1.0, 1.8, 2.8, 4.0) if spec.asset_class == "Crypto" else (0.3, 0.5, 0.8, 1.2)
        for p in pcts:
            specs.append(("fixed_pct", p, 14))
            groups.append(1)
        for w in (1.0, 1.75, 2.5):
            specs.append(("volatility_gk", w, 20))
            groups.append(2)
        for w in (1.0, 1.75, 2.5):
            specs.append(("donchian_hh_ll", w, 20))
            groups.append(3)

    rows = [
        compute_sl_distance(
            bank.bars, mod, par,
            atr_cache=bank.atr_cache,
            regime_id=bank.regime_id,
            lookback=lb,
            min_sl=spec.min_sl_dist,
        )
        for mod, par, lb in specs
    ]
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float64), specs, groups


def build_plateau_exit_grid(compact: bool = False) -> tuple[list[ExitPreset], list[int]]:
    """Build ordered ExitPreset list grouped into contiguous exit families.

    Full (42 entries):
      - Group 0 (Fixed R, 14): 0.7..6.0
      - Group 1 (Break-Even + TP, 8): be=1.0 x 4, be=1.5 x 4
      - Group 2 (Partial TP + Runner, 6): trail runners + fixed TP runners
      - Group 3 (ATR Trailing, 8): trail_mult=1.5..4.5
      - Group 4 (Time & Signal/Regime, 6): time_16/32/48, sig_exit, regime_exit
    Compact (18 entries, for ultra-scalp 2m..12m):
      - Group 0 (Fixed R, 6): 1.0, 1.5, 2.0, 2.5, 3.0, 4.0
      - Group 1 (Break-Even + TP, 4): (1.0, 2.0/3.0), (1.5, 3.0/4.0)
      - Group 2 (ATR Trailing, 4): 2.0, 2.5, 3.0, 4.0 (start_r=0.5)
      - Group 3 (Time/Signal, 4): time_12/24/48_tp3R, sig_exit_tp3R
    """
    presets: list[ExitPreset] = []
    groups: list[int] = []

    if compact:
        for r in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            presets.append(ExitPreset(f"fixed_{r}R", SimParams(tp_r=r)))
            groups.append(0)
        for be, tp in ((1.0, 2.0), (1.0, 3.0), (1.5, 3.0), (1.5, 4.0)):
            presets.append(ExitPreset(f"be{be}_{tp}R", SimParams(tp_r=tp, be_trigger_r=be, be_offset_r=0.05)))
            groups.append(1)
        for tm in (2.0, 2.5, 3.0, 4.0):
            presets.append(ExitPreset(f"trail_{tm}_s0.5", SimParams(tp_r=0.0, trail_mult=tm, trail_start_r=0.5)))
            groups.append(2)
        for mh in (12, 24, 48):
            presets.append(ExitPreset(f"time_{mh}_tp3R", SimParams(tp_r=3.0, max_hold_bars=mh)))
            groups.append(3)
        presets.append(ExitPreset("sig_exit_tp3R", SimParams(tp_r=3.0, use_signal_exit=1)))
        groups.append(3)
        return presets, groups

    # Group 0: Fixed R (14)
    for r in (0.7, 0.9, 1.0, 1.2, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        presets.append(ExitPreset(f"fixed_{r}R", SimParams(tp_r=r)))
        groups.append(0)
    # Group 1: Break-Even + TP (8)
    for tp in (2.0, 2.5, 3.0, 4.0):
        presets.append(ExitPreset(f"be1.0_{tp}R", SimParams(tp_r=tp, be_trigger_r=1.0, be_offset_r=0.05)))
        groups.append(1)
    for tp in (2.5, 3.0, 4.0, 5.0):
        presets.append(ExitPreset(f"be1.5_{tp}R", SimParams(tp_r=tp, be_trigger_r=1.5, be_offset_r=0.05)))
        groups.append(1)
    # Group 2: Partial TP + Runner (6)
    for ptp in (0.8, 1.0, 1.2, 1.5):
        presets.append(ExitPreset(
            f"ptp{ptp}_50_trail",
            SimParams(tp_r=0.0, partial_tp_r=ptp, partial_tp_frac=0.5, be_on_partial=1, be_offset_r=0.05, trail_mult=2.5),
        ))
        groups.append(2)
    for ptp, tp in ((1.2, 3.0), (1.5, 4.0)):
        presets.append(ExitPreset(
            f"ptp{ptp}_50_{tp}R",
            SimParams(tp_r=tp, partial_tp_r=ptp, partial_tp_frac=0.5, be_on_partial=1, be_offset_r=0.05),
        ))
        groups.append(2)
    # Group 3: ATR Trailing (8)
    for tm in (1.5, 2.0, 2.5, 3.0, 3.5, 4.5):
        presets.append(ExitPreset(f"trail_{tm}_s0.5", SimParams(tp_r=0.0, trail_mult=tm, trail_start_r=0.5)))
        groups.append(3)
    for tm in (2.0, 3.0):
        presets.append(ExitPreset(f"trail_{tm}_s1.0", SimParams(tp_r=0.0, trail_mult=tm, trail_start_r=1.0)))
        groups.append(3)
    # Group 4: Time & Signal/Regime Exits (6)
    for mh in (16, 32, 48):
        presets.append(ExitPreset(f"time_{mh}_tp3R", SimParams(tp_r=3.0, max_hold_bars=mh)))
        groups.append(4)
    presets.append(ExitPreset("sig_exit_tp4R", SimParams(tp_r=4.0, use_signal_exit=1)))
    groups.append(4)
    presets.append(ExitPreset("regime_exit_tp3R", SimParams(tp_r=3.0, use_regime_exit=1)))
    groups.append(4)
    presets.append(ExitPreset("regime_exit_trail2.5", SimParams(tp_r=0.0, trail_mult=2.5, use_regime_exit=1)))
    groups.append(4)
    return presets, groups


def select_best_plateau_config(
    net_r: np.ndarray,
    mdd: np.ndarray,
    trades: np.ndarray,
    ann_mat: np.ndarray | None,
    n_sl: int,
    n_exit: int,
    sl_group_ids: list[int],
    exit_group_ids: list[int],
    disc_years: float,
    min_trades: int,
    min_pos_frac: float = 0.75,
    min_era_pos: int = 2,
    min_neighbors: int = 3,
) -> dict[str, Any] | None:
    """Select the strongest broad-plateau (SL, Exit) configuration inside Discovery.

    Rejects isolated needle-spike argmax winners unless >= `min_pos_frac` of same-family
    3x3 neighbors are positive, neighbor Q25 annual R > 0, and >= `min_era_pos`/3
    sequential Discovery sub-eras are positive.
    """
    dy = max(float(disc_years), 1.0)
    total = n_sl * n_exit
    if total == 0 or len(net_r) != total:
        return None

    nr_2d = np.asarray(net_r, dtype=np.float64).reshape(n_sl, n_exit)
    ann_r_2d = nr_2d / dy
    mdd_2d = np.asarray(mdd, dtype=np.float64).reshape(n_sl, n_exit)
    tr_2d = np.asarray(trades, dtype=np.int64).reshape(n_sl, n_exit)

    if ann_mat is not None and ann_mat.shape[0] == total and ann_mat.shape[1] >= 3:
        n_y = ann_mat.shape[1]
        era_chunks = [c for c in np.array_split(np.arange(n_y), 3) if len(c) > 0]
        era_sums = np.column_stack([np.sum(ann_mat[:, c], axis=1) for c in era_chunks])
        era_pos_2d = np.sum(era_sums > 0.0, axis=1).reshape(n_sl, n_exit)
        min_era_2d = np.min(era_sums, axis=1).reshape(n_sl, n_exit)
        yrs_pos_2d = np.sum(ann_mat > 0.0, axis=1).reshape(n_sl, n_exit)
    else:
        era_pos_2d = np.where(nr_2d > 0.0, 3, 0)
        min_era_2d = ann_r_2d
        yrs_pos_2d = np.where(nr_2d > 0.0, int(round(dy)), 0)

    best: dict[str, Any] | None = None
    best_sc = -1e18

    valid_cells = np.argwhere((tr_2d >= min_trades) & (nr_2d > 0.0) & (era_pos_2d >= min_era_pos))
    for si_raw, ei_raw in valid_cells:
        si = int(si_raw)
        ei = int(ei_raw)
        sg = sl_group_ids[si]
        eg = exit_group_ids[ei]
        nb_vals: list[float] = []
        for ds in (-1, 0, 1):
            ns = si + ds
            if ns < 0 or ns >= n_sl or sl_group_ids[ns] != sg:
                continue
            for de in (-1, 0, 1):
                ne = ei + de
                if ne < 0 or ne >= n_exit or exit_group_ids[ne] != eg:
                    continue
                if tr_2d[ns, ne] >= max(5, min_trades // 2):
                    nb_vals.append(float(ann_r_2d[ns, ne]))
        if len(nb_vals) < min_neighbors:
            continue
        arr = np.asarray(nb_vals, dtype=np.float64)
        pos_frac = float(np.mean(arr > 0.0))
        q25 = float(np.quantile(arr, 0.25))
        med = float(np.median(arr))
        if pos_frac < min_pos_frac or q25 <= 0.0:
            continue

        ep = int(era_pos_2d[si, ei])
        cons = float(yrs_pos_2d[si, ei]) / dy
        era_mult = 1.15 if ep == 3 else 0.75
        sc = q25 * pos_frac * (0.35 + 0.65 * cons) * era_mult / (1.0 + float(mdd_2d[si, ei]) / 12.0)
        if sc > best_sc:
            best_sc = sc
            best = {
                "flat_idx": si * n_exit + ei,
                "si": si,
                "ei": ei,
                "plateau_score": float(sc),
                "center_net_r": float(nr_2d[si, ei]),
                "center_ann_r": float(ann_r_2d[si, ei]),
                "center_mdd_r": float(mdd_2d[si, ei]),
                "center_trades": int(tr_2d[si, ei]),
                "yrs_pos": int(yrs_pos_2d[si, ei]),
                "plateau_median_ann_r": round(med, 4),
                "plateau_q25_ann_r": round(q25, 4),
                "plateau_pos_frac": round(pos_frac, 4),
                "n_neighbors": int(len(nb_vals)),
                "era_pos_count": ep,
                "min_era_r": round(float(min_era_2d[si, ei]), 3),
            }
    return best
