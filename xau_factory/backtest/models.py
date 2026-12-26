"""Core data structures, cost model, and execution constants for Project XAU backtesting."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Final

import numpy as np

# Order types
ORDER_MARKET: Final = 0
ORDER_LIMIT: Final = 1
ORDER_STOP: Final = 2

# Exit reason codes (shared across Exact Decimal, Numba, C, and Rust engines)
EXIT_NONE: Final = 0
EXIT_STOP: Final = 1
EXIT_TARGET: Final = 2
EXIT_PARTIAL_AND_STOP: Final = 3
EXIT_PARTIAL_AND_TARGET: Final = 4
EXIT_TRAILING: Final = 5
EXIT_BREAKEVEN: Final = 6
EXIT_TIME: Final = 7
EXIT_SIGNAL: Final = 8
EXIT_REGIME: Final = 9
EXIT_GAP: Final = 10
EXIT_WINDOW_END: Final = 11
EXIT_RUIN: Final = 12

EXIT_NAMES: Final[dict[int, str]] = {
    EXIT_STOP: "STOP_LOSS",
    EXIT_TARGET: "TAKE_PROFIT",
    EXIT_PARTIAL_AND_STOP: "PARTIAL_TP_THEN_SL",
    EXIT_PARTIAL_AND_TARGET: "PARTIAL_TP_THEN_TP",
    EXIT_TRAILING: "TRAILING_STOP",
    EXIT_BREAKEVEN: "BREAK_EVEN",
    EXIT_TIME: "TIME_EXIT",
    EXIT_SIGNAL: "SIGNAL_EXIT",
    EXIT_REGIME: "REGIME_EXIT",
    EXIT_GAP: "DATA_GAP",
    EXIT_WINDOW_END: "WINDOW_END",
    EXIT_RUIN: "ACCOUNT_RUIN",
}

TIE_TOLERANCE: Final = 1e-9


@dataclass(frozen=True, slots=True)
class CostModel:
    """Realistic XAU/USD spot/CFD execution cost model.

    All spreads/slippage/commissions are in USD per troy ounce (1 oz contract unit).
    Swap rates are annualized decimals (e.g. -0.055 = -5.5%/yr charged on notional).
    """

    base_spread_usd: float = 0.30          # full bid-ask spread during liquid hours
    rollover_spread_usd: float = 0.75      # full bid-ask spread during 21:00-23:00 UTC
    slippage_per_side_usd: float = 0.15    # per-side market/stop slippage
    commission_rt_usd: float = 0.07        # round-trip commission per oz (~$7/100oz lot)
    swap_annual_long: float = -0.055       # conservative long carry (-5.5%/yr)
    swap_annual_short: float = 0.0         # conservative short carry (0% — no assumed free income!)
    cost_multiplier: float = 1.0           # stress multiplier (1.0, 1.5, 2.0, 3.0)
    cost_in_bps: int = 0                   # 0=absolute quote units/unit, 1=basis points of price (1e-4 * px)

    def half_spread(self, hour_utc: int) -> float:
        sp = self.rollover_spread_usd if (hour_utc == 21 or hour_utc == 22) else self.base_spread_usd
        return 0.5 * sp * self.cost_multiplier

    def slippage(self) -> float:
        return self.slippage_per_side_usd * self.cost_multiplier

    def half_comm(self) -> float:
        return 0.5 * self.commission_rt_usd * self.cost_multiplier

    def half_spread_at_px(self, hour_utc: int, px: float) -> float:
        v = self.half_spread(hour_utc)
        return v * px * 1e-4 if self.cost_in_bps else v

    def slippage_at_px(self, px: float) -> float:
        v = self.slippage()
        return v * px * 1e-4 if self.cost_in_bps else v

    def half_comm_at_px(self, px: float) -> float:
        v = self.half_comm()
        return v * px * 1e-4 if self.cost_in_bps else v

    def base_round_trip_cost_per_oz(self) -> float:
        return (
            self.base_spread_usd
            + 2.0 * self.slippage_per_side_usd
            + self.commission_rt_usd
        ) * self.cost_multiplier

    def daily_swap_rate(self, direction: int) -> float:
        ann = self.swap_annual_long if direction > 0 else self.swap_annual_short
        # Stress increases negative swap magnitude, never turns positive
        rate = ann / 365.0
        if rate < 0:
            rate *= self.cost_multiplier
        return rate


@dataclass(frozen=True, slots=True)
class SimParams:
    """Flat numeric execution & exit parameters shared across Python/C/Rust/Numba."""

    initial_capital: float = 100_000.0
    risk_pct: float = 0.01
    leverage: float = 30.0
    order_type: int = ORDER_MARKET         # 0=market, 1=limit, 2=stop
    order_offset_atr: float = 0.0          # limit/stop offset in ATR units
    tp_r: float = 2.0                      # 0.0 = no fixed TP
    partial_tp_r: float = 0.0              # 0.0 = disabled
    partial_tp_frac: float = 0.0           # fraction closed at partial_tp_r (0..1)
    be_trigger_r: float = 0.0              # 0.0 = disabled
    be_offset_r: float = 0.05              # SL moved to entry + dir * be_offset_r * sl_dist
    be_on_partial: int = 0                 # 1 = move SL to entry+be_offset on partial TP
    trail_mult: float = 0.0                # 0.0 = disabled; trailing dist = trail_mult * atr
    trail_start_r: float = 0.0             # only activate trailing after reaching trail_start_r
    max_hold_bars: int = 0                 # 0 = disabled
    use_signal_exit: int = 0               # 1 = exit on exit_long / exit_short arrays
    use_regime_exit: int = 0               # 1 = exit when regime_id changes from entry
    cooldown_bars: int = 0                 # bars to wait after exit before next entry
    allow_long: int = 1
    allow_short: int = 1
    latency_bars: int = 0                  # extra whole-bar entry delay (0 or 1 for stress)
    min_sl_dist: float = 0.10              # floor stop distance ($/oz)


@dataclass(slots=True)
class TradeRecord:
    trade_id: int
    direction: int
    entry_bar: int
    exit_bar: int
    entry_ts_ns: int
    exit_ts_ns: int
    entry_year: int
    exit_year: int
    entry_price: float
    exit_price: float
    initial_sl: float
    initial_sl_dist: float
    units_oz: float
    initial_risk_usd: float
    gross_pnl_usd: float
    cost_usd: float
    swap_usd: float
    net_pnl_usd: float
    realized_r: float
    partial_taken: bool
    exit_reason: str
    hold_bars: int
    ambiguous_bar: bool
    entry_regime: int


@dataclass(slots=True)
class BacktestResult:
    engine_name: str
    n_trades: int
    n_wins: int
    n_losses: int
    ambiguous_bars: int
    total_net_r: float
    profit_factor: float
    max_dd_r: float
    max_dd_fixed_pct: float
    max_dd_comp_pct: float
    final_equity_fixed: float
    final_equity_comp: float
    annual_r: dict[int, float] = field(default_factory=dict)
    annual_trades: dict[int, int] = field(default_factory=dict)
    daily_returns_fixed: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    daily_returns_comp: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    daily_day_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    trades: list[TradeRecord] = field(default_factory=list)
