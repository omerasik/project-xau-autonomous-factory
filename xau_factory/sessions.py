"""DST-accurate trading session filters for XAU/USD using zoneinfo.

Properly tracks Europe/London (GMT/BST), America/New_York (EST/EDT), and Asia/Tokyo (JST, no DST)
historical daylight-saving transitions across 2004-2026!
Computes offsets per unique calendar date (fast: ~7,500 lookups vs millions of bars).
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TZ_LONDON = ZoneInfo("Europe/London")
TZ_NY = ZoneInfo("America/New_York")
TZ_TOKYO = ZoneInfo("Asia/Tokyo")

SESSION_NAMES: tuple[str, ...] = (
    "ALL_NON_ROLLOVER",
    "ALL_HOURS",
    "ASIA",
    "LONDON",
    "NY",
    "LONDON_NY_OVERLAP",
    "ASIA_LONDON_OVERLAP",
    "LONDON_OPEN_2H",
    "NY_OPEN_2H",
    "LONDON_FIX_WINDOW",
    "LIQUID_LONDON_NY",
    "MIDWEEK_ONLY",
    "NO_FRIDAY_LATE",
    "DYNAMIC_VOL_ACTIVE",
)


def _local_hour_for_bars(open_ts_ns: np.ndarray, tz: ZoneInfo) -> np.ndarray:
    """Fast DST-exact local hour-of-day (0..23) for UTC ns timestamps."""
    # Map unique UTC dates to exact UTC offset at 12:00 UTC (DST transitions happen 01:00/02:00 UTC;
    # re-check exact bar offsets on transition dates!)
    day_ids = open_ts_ns // (86400 * 1_000_000_000)
    uniq_days, inv = np.unique(day_ids, return_inverse=True)
    day_offs_s = np.zeros(len(uniq_days), dtype=np.int64)
    for i, d in enumerate(uniq_days):
        dt = datetime.fromtimestamp(int(d) * 86400 + 12 * 3600, tz=timezone.utc).astimezone(tz)
        off = dt.utcoffset()
        day_offs_s[i] = int(off.total_seconds()) if off is not None else 0

    sec = open_ts_ns // 1_000_000_000
    local_sec = sec + day_offs_s[inv]

    # Exact bar-level fix on DST transition days (roughly 2 days per year = ~45 days over 22 years)
    trans = np.where(np.diff(day_offs_s) != 0)[0]
    for ti in trans:
        for d in (uniq_days[ti], uniq_days[ti + 1]):
            mask = np.flatnonzero(day_ids == d)
            for idx in mask:
                dt = datetime.fromtimestamp(int(sec[idx]), tz=timezone.utc).astimezone(tz)
                off = dt.utcoffset()
                local_sec[idx] = sec[idx] + (int(off.total_seconds()) if off is not None else 0)

    return ((local_sec % 86400) // 3600).astype(np.int8)


def compute_session_masks(open_ts_ns: np.ndarray, dow_utc: np.ndarray, hour_utc: np.ndarray, atr: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Compute dictionary of boolean DST-accurate session masks aligned with bars."""
    hr_lon = _local_hour_for_bars(open_ts_ns, TZ_LONDON)
    hr_ny = _local_hour_for_bars(open_ts_ns, TZ_NY)
    hr_tok = _local_hour_for_bars(open_ts_ns, TZ_TOKYO)

    asia = (hr_tok >= 9) & (hr_tok < 18)          # 09:00-18:00 JST
    london = (hr_lon >= 8) & (hr_lon < 17)        # 08:00-17:00 London local
    ny = (hr_ny >= 8) & (hr_ny < 17)              # 08:00-17:00 NY local
    no_rollover = (hour_utc != 21) & (hour_utc != 22)

    masks: dict[str, np.ndarray] = {
        "ALL_HOURS": np.ones(len(open_ts_ns), dtype=bool),
        "ALL_NON_ROLLOVER": no_rollover,
        "ASIA": asia & no_rollover,
        "LONDON": london,
        "NY": ny,
        "LONDON_NY_OVERLAP": london & ny,
        "ASIA_LONDON_OVERLAP": asia & london,
        "LONDON_OPEN_2H": (hr_lon >= 8) & (hr_lon < 10),
        "NY_OPEN_2H": (hr_ny >= 8) & (hr_ny < 10),
        "LONDON_FIX_WINDOW": ((hr_lon >= 10) & (hr_lon < 11)) | ((hr_lon >= 15) & (hr_lon < 16)),
        "LIQUID_LONDON_NY": (london | ny) & no_rollover,
        "MIDWEEK_ONLY": (dow_utc >= 1) & (dow_utc <= 3) & no_rollover,
        "NO_FRIDAY_LATE": (~((dow_utc == 4) & (hour_utc >= 18))) & no_rollover,
    }
    if atr is not None and len(atr) > 100:
        # Causal rolling ATR threshold (strictly current vs expanding/rolling median of ATR)
        med = pd.Series(atr).rolling(200, min_periods=20).median().to_numpy()
        masks["DYNAMIC_VOL_ACTIVE"] = np.isfinite(atr) & np.isfinite(med) & (atr >= 0.85 * med) & no_rollover
    else:
        masks["DYNAMIC_VOL_ACTIVE"] = no_rollover
    return masks
