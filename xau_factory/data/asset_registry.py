"""Multi-Asset Prop-Firm Registry for Project XAU v2 (11 real assets across 5 asset classes).

Every asset defines conservative raw-ECN / prop-CFD / exchange transaction costs
with zero assumed free positive swap income.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from xau_factory.backtest.models import CostModel

ROOT = Path(__file__).resolve().parents[2]
MULTI_SEALED_DIR = ROOT / "data" / "sealed" / "multi_asset"


@dataclass(frozen=True, slots=True)
class AssetSpec:
    symbol: str
    asset_class: str              # Metals | FX_Carry | FX_Major | US_Index | Energy | Crypto
    source: str                   # xau_sealed | histdata_m1 | binance_15m
    base_tf_minutes: int          # 1 for M1 HistData/XAU, 15 for Binance spot 15m
    histdata_slug: str            # lowercase slug for HistData (unused for binance/xau)
    start_year: int
    cost_model: CostModel
    min_sl_dist: float
    leverage: float
    sessions_for_sweep: tuple[str, ...]
    timeframes_for_sweep: tuple[str, ...]
    data_path: Path


ASSET_SPECS: Final[dict[str, AssetSpec]] = {
    "XAUUSD": AssetSpec(
        symbol="XAUUSD",
        asset_class="Metals",
        source="xau_sealed",
        base_tf_minutes=1,
        histdata_slug="xauusd",
        start_year=2004,
        cost_model=CostModel(
            base_spread_usd=0.30, rollover_spread_usd=0.75, slippage_per_side_usd=0.15,
            commission_rt_usd=0.07, swap_annual_long=-0.055, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=0,
        ),
        min_sl_dist=0.10,
        leverage=30.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "LONDON", "NY", "LIQUID_LONDON_NY", "NO_FRIDAY_LATE"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H", "45m", "30m"),
        data_path=ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet",
    ),
    "USDJPY": AssetSpec(
        symbol="USDJPY",
        asset_class="FX_Carry",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="usdjpy",
        start_year=2004,
        cost_model=CostModel(
            base_spread_usd=0.007, rollover_spread_usd=0.035, slippage_per_side_usd=0.004,
            commission_rt_usd=0.010, swap_annual_long=0.0, swap_annual_short=-0.045,
            cost_multiplier=1.0, cost_in_bps=0,
        ),
        min_sl_dist=0.05,
        leverage=30.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "ASIA", "LONDON", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "USDJPY_m1_utc.parquet",
    ),
    "GBPJPY": AssetSpec(
        symbol="GBPJPY",
        asset_class="FX_Carry",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="gbpjpy",
        start_year=2004,
        cost_model=CostModel(
            base_spread_usd=0.015, rollover_spread_usd=0.060, slippage_per_side_usd=0.008,
            commission_rt_usd=0.010, swap_annual_long=0.0, swap_annual_short=-0.045,
            cost_multiplier=1.0, cost_in_bps=0,
        ),
        min_sl_dist=0.08,
        leverage=30.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "LONDON", "LIQUID_LONDON_NY", "NO_FRIDAY_LATE"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "GBPJPY_m1_utc.parquet",
    ),
    "AUDJPY": AssetSpec(
        symbol="AUDJPY",
        asset_class="FX_Carry",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="audjpy",
        start_year=2004,
        cost_model=CostModel(
            base_spread_usd=0.011, rollover_spread_usd=0.045, slippage_per_side_usd=0.006,
            commission_rt_usd=0.010, swap_annual_long=0.0, swap_annual_short=-0.040,
            cost_multiplier=1.0, cost_in_bps=0,
        ),
        min_sl_dist=0.05,
        leverage=30.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "ASIA", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "AUDJPY_m1_utc.parquet",
    ),
    "EURUSD": AssetSpec(
        symbol="EURUSD",
        asset_class="FX_Major",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="eurusd",
        start_year=2004,
        cost_model=CostModel(
            base_spread_usd=0.00005, rollover_spread_usd=0.00025, slippage_per_side_usd=0.00003,
            commission_rt_usd=0.00007, swap_annual_long=-0.025, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=0,
        ),
        min_sl_dist=0.0005,
        leverage=30.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "LONDON", "LONDON_NY_OVERLAP", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "EURUSD_m1_utc.parquet",
    ),
    "USDCAD": AssetSpec(
        symbol="USDCAD",
        asset_class="FX_Major",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="usdcad",
        start_year=2004,
        cost_model=CostModel(
            base_spread_usd=0.00010, rollover_spread_usd=0.00035, slippage_per_side_usd=0.00004,
            commission_rt_usd=0.00009, swap_annual_long=-0.010, swap_annual_short=-0.020,
            cost_multiplier=1.0, cost_in_bps=0,
        ),
        min_sl_dist=0.0005,
        leverage=30.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "NY", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "USDCAD_m1_utc.parquet",
    ),
    "SPXUSD": AssetSpec(
        symbol="SPXUSD",
        asset_class="US_Index",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="spxusd",
        start_year=2010,
        cost_model=CostModel(
            base_spread_usd=1.5, rollover_spread_usd=4.0, slippage_per_side_usd=1.0,
            commission_rt_usd=0.5, swap_annual_long=-0.055, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=1,
        ),
        min_sl_dist=1.0,
        leverage=20.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "NY", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "SPXUSD_m1_utc.parquet",
    ),
    "NSXUSD": AssetSpec(
        symbol="NSXUSD",
        asset_class="US_Index",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="nsxusd",
        start_year=2010,
        cost_model=CostModel(
            base_spread_usd=2.0, rollover_spread_usd=5.0, slippage_per_side_usd=1.5,
            commission_rt_usd=0.5, swap_annual_long=-0.055, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=1,
        ),
        min_sl_dist=2.0,
        leverage=20.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "NY", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "NSXUSD_m1_utc.parquet",
    ),
    "BCOUSD": AssetSpec(
        symbol="BCOUSD",
        asset_class="Energy",
        source="histdata_m1",
        base_tf_minutes=1,
        histdata_slug="bcousd",
        start_year=2010,
        cost_model=CostModel(
            base_spread_usd=4.0, rollover_spread_usd=10.0, slippage_per_side_usd=2.5,
            commission_rt_usd=1.0, swap_annual_long=-0.040, swap_annual_short=-0.020,
            cost_multiplier=1.0, cost_in_bps=1,
        ),
        min_sl_dist=0.10,
        leverage=20.0,
        sessions_for_sweep=("ALL_NON_ROLLOVER", "LONDON", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H"),
        data_path=MULTI_SEALED_DIR / "BCOUSD_m1_utc.parquet",
    ),
    "BTCUSDT": AssetSpec(
        symbol="BTCUSDT",
        asset_class="Crypto",
        source="binance_15m",
        base_tf_minutes=15,
        histdata_slug="btcusdt",
        start_year=2017,
        cost_model=CostModel(
            base_spread_usd=3.0, rollover_spread_usd=3.0, slippage_per_side_usd=3.0,
            commission_rt_usd=8.0, swap_annual_long=-0.10, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=1,
        ),
        min_sl_dist=5.0,
        leverage=5.0,
        sessions_for_sweep=("ALL_HOURS", "ALL_NON_ROLLOVER", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H", "30m"),
        data_path=MULTI_SEALED_DIR / "BTCUSDT_15m_utc.parquet",
    ),
    "ETHUSDT": AssetSpec(
        symbol="ETHUSDT",
        asset_class="Crypto",
        source="binance_15m",
        base_tf_minutes=15,
        histdata_slug="ethusdt",
        start_year=2017,
        cost_model=CostModel(
            base_spread_usd=3.5, rollover_spread_usd=3.5, slippage_per_side_usd=3.0,
            commission_rt_usd=8.0, swap_annual_long=-0.10, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=1,
        ),
        min_sl_dist=0.50,
        leverage=5.0,
        sessions_for_sweep=("ALL_HOURS", "ALL_NON_ROLLOVER", "LIQUID_LONDON_NY"),
        timeframes_for_sweep=("1D", "12H", "8H", "6H", "4H", "3H", "2H", "1H", "30m"),
        data_path=MULTI_SEALED_DIR / "ETHUSDT_15m_utc.parquet",
    ),
}

ALL_SYMBOLS: Final[tuple[str, ...]] = tuple(ASSET_SPECS.keys())
NEW_SYMBOLS: Final[tuple[str, ...]] = tuple(s for s in ALL_SYMBOLS if s != "XAUUSD")
