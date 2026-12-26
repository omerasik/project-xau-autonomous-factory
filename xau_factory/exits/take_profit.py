"""Take Profit & Dynamic Exit Discovery Engine.

Covers fine-grid fixed R ratios (0.5R .. 10.0R including 2.1R, 2.5R, 2.6R, etc.)
and all 9 dynamic / hybrid exit modes:
  1. Trailing stop (ATR / Chandelier)
  2. Dynamic TP (regime/vol scaled via SimParams)
  3. Partial TP (scale-out + optional BE move)
  4. Break-even stop
  5. Mathematical exit signal
  6. Time-based exit
  7. Regime change exit
  8. Probability-based exit (First Passage Time threshold)
  9. Opposite signal exit
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xau_factory.backtest.models import ORDER_LIMIT, ORDER_MARKET, ORDER_STOP, SimParams
from xau_factory.features.math_features import first_passage_prob_up

FINE_FIXED_TP_GRID: tuple[float, ...] = (
    0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.1, 2.25, 2.5, 2.6, 2.75, 3.0,
    3.5, 4.0, 5.0, 6.0, 8.0, 10.0,
)


@dataclass(frozen=True, slots=True)
class ExitPreset:
    name: str
    params: SimParams


def build_discovery_exit_grid() -> list[ExitPreset]:
    """Curated diverse grid covering fixed R, hybrids, BE, partial TP, trailing, time, and signal exits."""
    presets: list[ExitPreset] = []
    # 1. Pure fixed R ratios (including 2.1, 2.5, 2.6, up to 10R)
    for r in (0.5, 1.0, 1.5, 2.0, 2.1, 2.5, 2.6, 3.0, 4.0, 5.0, 6.0, 10.0):
        presets.append(ExitPreset(f"fixed_{r}R", SimParams(tp_r=r)))
    # 2. Break-even + Fixed R
    for be in (1.0, 1.5):
        for r in (2.0, 3.0, 5.0):
            presets.append(ExitPreset(f"be{be}_{r}R", SimParams(tp_r=r, be_trigger_r=be, be_offset_r=0.05)))
    # 3. Partial TP + Runner (with BE on partial)
    for r in (3.0, 5.0, 0.0):
        presets.append(ExitPreset(
            f"ptp1.2_50pct_be_{'trail' if r==0 else f'{r}R'}",
            SimParams(
                tp_r=r,
                partial_tp_r=1.2,
                partial_tp_frac=0.5,
                be_on_partial=1,
                be_offset_r=0.05,
                trail_mult=2.5 if r == 0 else 0.0,
            ),
        ))
    # 4. Trailing Stop only & Hybrid TP + Trailing
    for tm in (1.5, 2.5, 3.5):
        presets.append(ExitPreset(f"trail_{tm}atr", SimParams(tp_r=0.0, trail_mult=tm)))
    for tm in (2.0, 3.0):
        presets.append(ExitPreset(f"hybrid_4R_trail_{tm}", SimParams(tp_r=4.0, trail_mult=tm, trail_start_r=1.0)))
    # 5. Time-based exits
    for mh in (16, 48):
        presets.append(ExitPreset(f"time_{mh}_tp3R", SimParams(tp_r=3.0, max_hold_bars=mh)))
        presets.append(ExitPreset(f"time_{mh}_notp", SimParams(tp_r=0.0, max_hold_bars=mh)))
    # 6. Opposite/Math signal exit & Regime exit
    presets.append(ExitPreset("sig_exit_notp", SimParams(tp_r=0.0, use_signal_exit=1)))
    presets.append(ExitPreset("sig_exit_tp4R", SimParams(tp_r=4.0, use_signal_exit=1)))
    presets.append(ExitPreset("regime_exit_tp3R", SimParams(tp_r=3.0, use_regime_exit=1)))
    presets.append(ExitPreset("regime_exit_trail2.5", SimParams(tp_r=0.0, trail_mult=2.5, use_regime_exit=1)))
    return presets


def build_fine_micro_exit_grid() -> list[ExitPreset]:
    """Expanded 108-variant fine micro-exit grid for ultra-fast CompactBar sweeps."""
    presets: list[ExitPreset] = []
    # 1. Fine fixed R (21 ratios)
    for r in (0.5, 0.7, 0.9, 1.0, 1.2, 1.4, 1.5, 1.75, 2.0, 2.1, 2.25, 2.5, 2.6, 2.8, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0):
        presets.append(ExitPreset(f"fixed_{r}R", SimParams(tp_r=r)))
    # 2. Break-Even triggers x TP (15)
    for be in (0.7, 1.0, 1.25, 1.5, 2.0):
        for r in (2.0, 3.0, 5.0):
            presets.append(ExitPreset(f"be{be}_{r}R", SimParams(tp_r=r, be_trigger_r=be, be_offset_r=0.05)))
    # 3. Partial TP x frac x runner (12)
    for ptp, frac in ((0.8, 0.5), (1.0, 0.5), (1.2, 0.3), (1.2, 0.5), (1.5, 0.5), (1.5, 0.7)):
        for r in (3.0, 0.0):
            presets.append(ExitPreset(
                f"ptp{ptp}_{int(frac*100)}_{'trail' if r==0 else f'{r}R'}",
                SimParams(tp_r=r, partial_tp_r=ptp, partial_tp_frac=frac, be_on_partial=1, be_offset_r=0.05, trail_mult=2.5 if r == 0 else 0.0),
            ))
    # 4. Fine ATR Trailing x activation R (16)
    for tm in (1.25, 1.75, 2.25, 2.75, 3.5, 4.5):
        presets.append(ExitPreset(f"trail_{tm}_s0", SimParams(tp_r=0.0, trail_mult=tm, trail_start_r=0.0)))
    for tm in (1.5, 2.0, 2.5, 3.5):
        presets.append(ExitPreset(f"trail_{tm}_s1", SimParams(tp_r=0.0, trail_mult=tm, trail_start_r=1.0)))
    for tm in (2.0, 3.0):
        for r in (3.0, 5.0, 8.0):
            presets.append(ExitPreset(f"hyb_{r}R_tr{tm}", SimParams(tp_r=r, trail_mult=tm, trail_start_r=0.75)))
    # 5. Fine Time Exits (10)
    for mh in (8, 16, 24, 36, 48, 72, 96):
        presets.append(ExitPreset(f"time_{mh}_tp3R", SimParams(tp_r=3.0, max_hold_bars=mh)))
    for mh in (16, 36, 72):
        presets.append(ExitPreset(f"time_{mh}_notp", SimParams(tp_r=0.0, max_hold_bars=mh)))
    # 6. Signal & Regime exits (6)
    presets.append(ExitPreset("sig_notp", SimParams(tp_r=0.0, use_signal_exit=1)))
    presets.append(ExitPreset("sig_tp3R", SimParams(tp_r=3.0, use_signal_exit=1)))
    presets.append(ExitPreset("sig_tp5R", SimParams(tp_r=5.0, use_signal_exit=1)))
    presets.append(ExitPreset("reg_tp2.5R", SimParams(tp_r=2.5, use_regime_exit=1)))
    presets.append(ExitPreset("reg_tp4R", SimParams(tp_r=4.0, use_regime_exit=1)))
    presets.append(ExitPreset("reg_trail2.5", SimParams(tp_r=0.0, trail_mult=2.5, use_regime_exit=1)))
    # 7. Cooldowns & Order Types (LIMIT/STOP) & Direction Asymmetry (BOTH/LONG/SHORT) (22)
    for cd in (2, 4):
        presets.append(ExitPreset(f"cd{cd}_2.5R", SimParams(tp_r=2.5, cooldown_bars=cd)))
        presets.append(ExitPreset(f"cd{cd}_4R", SimParams(tp_r=4.0, cooldown_bars=cd)))
    for off in (0.15, 0.30, 0.50):
        presets.append(ExitPreset(f"lim_{off}_2.5R", SimParams(order_type=ORDER_LIMIT, order_offset_atr=off, tp_r=2.5)))
        presets.append(ExitPreset(f"stp_{off}_2.5R", SimParams(order_type=ORDER_STOP, order_offset_atr=off, tp_r=2.5)))
    for r in (1.5, 2.5, 4.0, 6.0):
        presets.append(ExitPreset(f"long_only_{r}R", SimParams(tp_r=r, allow_long=1, allow_short=0)))
        presets.append(ExitPreset(f"short_only_{r}R", SimParams(tp_r=r, allow_long=0, allow_short=1)))
    for r in (0.0, 3.0):
        presets.append(ExitPreset(f"long_tr2.5_{r}R", SimParams(tp_r=r, trail_mult=2.5, allow_long=1, allow_short=0)))
        presets.append(ExitPreset(f"short_tr2.5_{r}R", SimParams(tp_r=r, trail_mult=2.5, allow_long=0, allow_short=1)))
    return presets


def build_probability_exit_signals(close: np.ndarray, w: int = 40, exit_thresh: float = 0.28) -> tuple[np.ndarray, np.ndarray]:
    """Causal First-Passage-Time probability exit: close long when P(up before down) drops low."""
    p_up = first_passage_prob_up(close, w=w, tp_mult=2.0, sl_mult=1.0)
    exit_long = (p_up < exit_thresh).astype(np.int8)
    exit_short = (p_up > (1.0 - exit_thresh)).astype(np.int8)
    return exit_long, exit_short
