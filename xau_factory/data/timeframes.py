"""Causal resampling into all 19 timeframes with exact M1 index mapping for intrabar tie-breaking.

Every bar stores:
  - open_ts_ns: UTC ns start of bar bucket (inclusive)
  - close_ts_ns: UTC ns end of bar bucket (exclusive = next bucket open, strictly when bar is CLOSED)
  - open, high, low, close, volume, has_volume
  - m1_start_idx, m1_end_idx: half-open slice [start, end) into canonical M1 UTC arrays
  - gap_before: 1 if gap from previous bar exceeds expected bar interval * 4 (e.g. weekend/holiday)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

NS_MIN: Final = 60 * 1_000_000_000

ALL_TIMEFRAMES: Final[dict[str, int]] = {
    "1m": 1,
    "2m": 2,
    "3m": 3,
    "4m": 4,
    "5m": 5,
    "6m": 6,
    "7m": 7,
    "8m": 8,
    "9m": 9,
    "10m": 10,
    "11m": 11,
    "12m": 12,
    "15m": 15,
    "20m": 20,
    "25m": 25,
    "30m": 30,
    "45m": 45,
    "1H": 60,
    "2H": 120,
    "3H": 180,
    "4H": 240,
    "6H": 360,
    "8H": 480,
    "12H": 720,
    "1D": 1440,
}

# Approximate bars per trading year (252 trading days * ~23h FX/gold session)
def bars_per_year(tf: str) -> float:
    mins = ALL_TIMEFRAMES[tf]
    if tf == "1D":
        return 252.0
    return 252.0 * (23.0 * 60.0 / mins)


@dataclass(slots=True)
class BarData:
    timeframe: str
    tf_minutes: int
    open_ts_ns: np.ndarray
    close_ts_ns: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    m1_start_idx: np.ndarray
    m1_end_idx: np.ndarray
    gap_before: np.ndarray
    year: np.ndarray
    dow: np.ndarray          # 0=Mon..6=Sun (UTC)
    hour_utc: np.ndarray     # 0..23
    minute_utc: np.ndarray   # 0..59
    day_id: np.ndarray       # UTC epoch day int64

    def __len__(self) -> int:
        return int(len(self.close))

    def slice_mask(self, mask: np.ndarray) -> "BarData":
        return BarData(
            timeframe=self.timeframe,
            tf_minutes=self.tf_minutes,
            open_ts_ns=self.open_ts_ns[mask].copy(),
            close_ts_ns=self.close_ts_ns[mask].copy(),
            open=self.open[mask].copy(),
            high=self.high[mask].copy(),
            low=self.low[mask].copy(),
            close=self.close[mask].copy(),
            volume=self.volume[mask].copy(),
            m1_start_idx=self.m1_start_idx[mask].copy(),
            m1_end_idx=self.m1_end_idx[mask].copy(),
            gap_before=self.gap_before[mask].copy(),
            year=self.year[mask].copy(),
            dow=self.dow[mask].copy(),
            hour_utc=self.hour_utc[mask].copy(),
            minute_utc=self.minute_utc[mask].copy(),
            day_id=self.day_id[mask].copy(),
        )


def resample_from_m1(
    m1_ts_ns: np.ndarray,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_vol: np.ndarray,
    timeframe: str,
) -> BarData:
    """Fast vectorized OHLCV resampling anchored to Unix epoch UTC buckets."""
    if timeframe not in ALL_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    tf_min = ALL_TIMEFRAMES[timeframe]
    bucket_ns = np.int64(tf_min) * NS_MIN

    if tf_min == 1:
        n = len(m1_ts_ns)
        open_ts = m1_ts_ns.copy()
        close_ts = m1_ts_ns + bucket_ns
        idx = np.arange(n, dtype=np.int64)
        m1_s = idx
        m1_e = idx + 1
        o, h, l, c, v = (
            m1_open.copy(),
            m1_high.copy(),
            m1_low.copy(),
            m1_close.copy(),
            m1_vol.copy(),
        )
    else:
        bucket_id = m1_ts_ns // bucket_ns
        # Find bucket boundaries (m1_ts_ns is strictly increasing)
        change = np.empty(len(bucket_id), dtype=bool)
        change[0] = True
        change[1:] = bucket_id[1:] != bucket_id[:-1]
        starts = np.flatnonzero(change).astype(np.int64)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(bucket_id)

        open_ts = bucket_id[starts] * bucket_ns
        close_ts = open_ts + bucket_ns
        o = m1_open[starts].astype(np.float64, copy=True)
        c = m1_close[ends - 1].astype(np.float64, copy=True)
        h = np.maximum.reduceat(m1_high, starts).astype(np.float64, copy=False)
        l = np.minimum.reduceat(m1_low, starts).astype(np.float64, copy=False)
        v = np.add.reduceat(m1_vol, starts).astype(np.float64, copy=False)
        m1_s = starts
        m1_e = ends

    gap_before = np.zeros(len(open_ts), dtype=np.int8)
    if len(open_ts) > 1:
        gap_thresh = bucket_ns * (3 if tf_min >= 1440 else 4)
        # Weekend or extended holiday gap (also check >24h for intraday)
        dt_diff = open_ts[1:] - open_ts[:-1]
        gap_before[1:] = (dt_diff > max(gap_thresh, 18 * 60 * NS_MIN if tf_min < 240 else gap_thresh)).astype(np.int8)

    dt = pd.to_datetime(open_ts, unit="ns", utc=True)
    return BarData(
        timeframe=timeframe,
        tf_minutes=tf_min,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        open=np.ascontiguousarray(o, dtype=np.float64),
        high=np.ascontiguousarray(h, dtype=np.float64),
        low=np.ascontiguousarray(l, dtype=np.float64),
        close=np.ascontiguousarray(c, dtype=np.float64),
        volume=np.ascontiguousarray(v, dtype=np.float64),
        m1_start_idx=np.ascontiguousarray(m1_s, dtype=np.int64),
        m1_end_idx=np.ascontiguousarray(m1_e, dtype=np.int64),
        gap_before=np.ascontiguousarray(gap_before, dtype=np.int8),
        year=np.ascontiguousarray(dt.year.to_numpy(), dtype=np.int32),
        dow=np.ascontiguousarray(dt.day_of_week.to_numpy(), dtype=np.int8),
        hour_utc=np.ascontiguousarray(dt.hour.to_numpy(), dtype=np.int8),
        minute_utc=np.ascontiguousarray(dt.minute.to_numpy(), dtype=np.int8),
        day_id=np.ascontiguousarray(open_ts // (86400 * 1_000_000_000), dtype=np.int64),
    )


def align_htf_causal(
    base_close_ts_ns: np.ndarray,
    htf_close_ts_ns: np.ndarray,
    htf_values: np.ndarray,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Strictly causal HTF alignment: base bar sees ONLY completed HTF bars.

    A higher-timeframe bar with close_ts_ns == T is closed strictly when base bar's
    close_ts_ns >= T. Because we evaluate signals at base bar close and enter at base
    bar i+1 open, `searchsorted(htf_close_ts, base_close_ts, side='right') - 1` guarantees
    zero peek at the still-forming HTF candle.
    """
    idx = np.searchsorted(htf_close_ts_ns, base_close_ts_ns, side="right") - 1
    out = np.full(len(base_close_ts_ns), fill_value, dtype=np.float64)
    valid = idx >= 0
    out[valid] = htf_values[idx[valid]]
    return out


def align_htf_causal_int(
    base_close_ts_ns: np.ndarray,
    htf_close_ts_ns: np.ndarray,
    htf_values: np.ndarray,
    fill_value: int = -1,
) -> np.ndarray:
    idx = np.searchsorted(htf_close_ts_ns, base_close_ts_ns, side="right") - 1
    out = np.full(len(base_close_ts_ns), fill_value, dtype=htf_values.dtype)
    valid = idx >= 0
    out[valid] = htf_values[idx[valid]]
    return out
