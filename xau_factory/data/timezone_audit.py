"""Empirical timezone audit and canonical sealed XAU/USD M1 UTC dataset builder.

1. Verifies HistData EST->UTC (+5h) conversion by checking peak minute-of-day range
   during US macro releases (expected: 13:30 UTC in Jan winter, 12:30 UTC in Jul summer).
2. Cross-correlates 1-minute returns of ZombitX64 against UTC-aligned HistData in
   winter (Jan) and summer (Jul) across 2012, 2018, and 2023 for offsets -12h..+12h.
   Determines ZombitX64's exact timezone/DST convention (UTC, fixed offset, US DST, or EET/EEST).
3. Splices verified UTC-aligned ZombitX64 (2004-06..2008-12) with HistData (2009-01..2026)
   only if alignment median absolute diff < 0.25%. Attaches ZombitX64 tick volume where
   timestamps match HistData cleanly while keeping an honest `has_volume` flag.
4. Cleans corrupted bars (OHLC <= 0, low > high, extreme single-bar glitches >15% with
   immediate full reversal), enforces strictly increasing UTC timestamps, and seals
   with SHA-256 hash in manifest.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NS_MIN = 60 * 1_000_000_000
NS_HOUR = 3600 * 1_000_000_000


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_histdata_us_macro_spikes(hd_df: pd.DataFrame) -> dict:
    """Check average bar range by UTC minute-of-day in Jan (winter) vs Jul (summer).

    On US NFP / CPI days, 8:30 AM ET falls at:
      - 13:30 UTC in January (EST = UTC-5)
      - 12:30 UTC in July (EDT = UTC-4)
    """
    dt = pd.to_datetime(hd_df["ts_ns"], unit="ns", utc=True)
    months = dt.dt.month.to_numpy()
    mod = (dt.dt.hour * 60 + dt.dt.minute).to_numpy()
    rng = ((hd_df["high"] - hd_df["low"]) / np.maximum(hd_df["close"], 1e-9)).to_numpy()
    out: dict[str, dict] = {}
    for label, m_val, expected_mod in [("jan_winter", 1, 13 * 60 + 30), ("jul_summer", 7, 12 * 60 + 30)]:
        mask = (months == m_val) & (mod >= 11 * 60) & (mod <= 15 * 60)
        sub_mod = mod[mask]
        sub_rng = rng[mask]
        # Aggregate mean range per minute
        s = pd.Series(sub_rng).groupby(sub_mod).mean()
        if s.empty:
            out[label] = {"status": "NO_DATA"}
            continue
        top5 = s.nlargest(5)
        peak_min = int(top5.index[0])
        out[label] = {
            "expected_utc": f"{expected_mod // 60:02d}:{expected_mod % 60:02d}",
            "peak_utc": f"{peak_min // 60:02d}:{peak_min % 60:02d}",
            "peak_minus_expected_min": int(peak_min - expected_mod),
            "top5_utc": [f"{int(k) // 60:02d}:{int(k) % 60:02d}" for k in top5.index],
            "ok": abs(peak_min - expected_mod) <= 5,
        }
    return out


def _best_hour_offset(
    hd_slice: pd.DataFrame, hf_slice: pd.DataFrame
) -> tuple[int, float, float]:
    """Find integer hour offset H such that (hf.ts_raw_ns - H*3600s) best matches hd.ts_ns."""
    # Map HistData returns by minute index
    hd_min = (hd_slice["ts_ns"].to_numpy(dtype=np.int64) // NS_MIN)
    hd_ret = np.zeros(len(hd_slice), dtype=np.float64)
    c_hd = hd_slice["close"].to_numpy(dtype=np.float64)
    hd_ret[1:] = np.log(np.maximum(c_hd[1:], 1e-9) / np.maximum(c_hd[:-1], 1e-9))
    hd_map = pd.DataFrame({"m": hd_min, "ret_hd": hd_ret, "close_hd": c_hd})

    hf_min_raw = (hf_slice["ts_raw_ns"].to_numpy(dtype=np.int64) // NS_MIN)
    hf_ret = np.zeros(len(hf_slice), dtype=np.float64)
    c_hf = hf_slice["close"].to_numpy(dtype=np.float64)
    hf_ret[1:] = np.log(np.maximum(c_hf[1:], 1e-9) / np.maximum(c_hf[:-1], 1e-9))

    best_off = 0
    best_corr = -1.0
    best_med_pct = 999.0
    for off in range(-6, 13):
        shifted = hf_min_raw - off * 60
        hf_map = pd.DataFrame({"m": shifted, "ret_hf": hf_ret, "close_hf": c_hf})
        merged = hd_map.merge(hf_map, on="m", how="inner")
        if len(merged) < 500:
            continue
        r1 = merged["ret_hd"].to_numpy()
        r2 = merged["ret_hf"].to_numpy()
        if np.std(r1) < 1e-12 or np.std(r2) < 1e-12:
            continue
        corr = float(np.corrcoef(r1, r2)[0, 1])
        med_pct = float(
            np.median(np.abs(merged["close_hd"] - merged["close_hf"]) / merged["close_hd"]) * 100.0
        )
        if corr > best_corr:
            best_corr = corr
            best_off = off
            best_med_pct = med_pct
    return best_off, best_corr, best_med_pct


def audit_hf_offset_rule(hd_df: pd.DataFrame, hf_df: pd.DataFrame) -> dict:
    """Measure best hour offset (HF_local - UTC) in Jan & Jul for 2012, 2018, 2023."""
    hd_dt = pd.to_datetime(hd_df["ts_ns"], unit="ns", utc=True)
    hf_dt = pd.to_datetime(hf_df["ts_raw_ns"], unit="ns")
    results: dict[str, dict] = {}
    winter_offs: list[int] = []
    summer_offs: list[int] = []
    for yr in (2012, 2018, 2023):
        for mo, label in ((1, "jan"), (7, "jul")):
            hd_s = hd_df.loc[(hd_dt.dt.year == yr) & (hd_dt.dt.month == mo)]
            hf_s = hf_df.loc[(hf_dt.dt.year == yr) & (hf_dt.dt.month == mo)]
            if len(hd_s) < 1000 or len(hf_s) < 1000:
                continue
            off, corr, med_pct = _best_hour_offset(hd_s, hf_s)
            key = f"{yr}_{label}"
            results[key] = {
                "offset_hf_minus_utc_hours": off,
                "return_corr": round(corr, 6),
                "median_abs_diff_pct": round(med_pct, 6),
            }
            if mo == 1:
                winter_offs.append(off)
            else:
                summer_offs.append(off)

    w_mode = max(set(winter_offs), key=winter_offs.count) if winter_offs else 0
    s_mode = max(set(summer_offs), key=summer_offs.count) if summer_offs else 0
    if w_mode == 0 and s_mode == 0:
        rule = "UTC"
    elif w_mode == s_mode:
        rule = f"FIXED_{w_mode:+d}"
    elif w_mode == 2 and s_mode == 3:
        rule = "EET_EEST"
    elif w_mode == -5 and s_mode == -4:
        rule = "US_EASTERN"
    elif w_mode == 0 and s_mode == 1:
        rule = "EUROPE_LONDON"
    else:
        rule = f"DST_W{w_mode:+d}_S{s_mode:+d}"
    return {
        "probes": results,
        "winter_offset_hours": w_mode,
        "summer_offset_hours": s_mode,
        "detected_rule": rule,
    }


def convert_hf_timestamps_to_utc(ts_raw_ns: np.ndarray, rule: str, winter_off: int, summer_off: int) -> np.ndarray:
    """Convert raw naive HF timestamps (ns) to UTC (ns) using detected timezone rule."""
    if rule == "UTC":
        return ts_raw_ns.copy()
    if rule.startswith("FIXED_"):
        off_h = int(rule.split("_")[1])
        return ts_raw_ns - off_h * NS_HOUR
    if rule in ("EET_EEST", "EET_US_DST"):
        # MetaTrader XAU/USD servers typically track NY local clock + 7 hours (UTC+2 winter / UTC+3 summer with US DST dates)
        return convert_hf_timestamps_to_utc(ts_raw_ns - 7 * NS_HOUR, "US_EASTERN", -5, -4)

    # DST-aware conversion using vectorized UTC-offset lookup on unique local dates
    dt_naive = pd.to_datetime(ts_raw_ns, unit="ns")
    if rule == "US_EASTERN":
        tz = ZoneInfo("America/New_York")
    elif rule == "EUROPE_LONDON":
        tz = ZoneInfo("Europe/London")
    else:
        months = dt_naive.month.to_numpy()
        is_summer = (months >= 4) & (months <= 10)
        offs = np.where(is_summer, summer_off, winter_off).astype(np.int64)
        return ts_raw_ns - offs * NS_HOUR

    # Compute exact UTC offset for every unique calendar date (fast, ~7,500 dates vs 6M rows)
    day_keys = (ts_raw_ns // (86400 * 1_000_000_000)).astype(np.int64)
    uniq_days, inv = np.unique(day_keys, return_inverse=True)
    day_offs = np.zeros(len(uniq_days), dtype=np.int64)
    for i, dk in enumerate(uniq_days):
        ts_noon = pd.Timestamp(int(dk) * 86400 * 1_000_000_000 + 12 * NS_HOUR).tz_localize(
            tz, nonexistent="shift_forward", ambiguous=False
        )
        day_offs[i] = int(ts_noon.utcoffset().total_seconds()) * 1_000_000_000
    utc_ns = ts_raw_ns - day_offs[inv]
    trans_idx = np.where(np.diff(day_offs) != 0)[0] + 1
    for ti in trans_idx:
        dk = uniq_days[ti]
        mask = day_keys == dk
        sub_local = pd.to_datetime(ts_raw_ns[mask], unit="ns").tz_localize(
            tz, nonexistent="shift_forward", ambiguous="NaT"
        )
        valid_mask = np.asarray(sub_local.notna(), dtype=bool)
        if valid_mask.any():
            utc_sub = np.empty(int(mask.sum()), dtype=np.int64)
            utc_sub[valid_mask] = sub_local[valid_mask].tz_convert("UTC").tz_localize(None).as_unit("ns").astype("int64").to_numpy()
            if (~valid_mask).any():
                utc_sub[~valid_mask] = ts_raw_ns[mask][~valid_mask] - day_offs[ti - 1]
            utc_ns[mask] = utc_sub
    return utc_ns


def clean_m1_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Enforce OHLC validity, strictly increasing ts_ns, and drop obvious single-bar glitches."""
    n_start = int(len(df))
    df = df.sort_values("ts_ns").drop_duplicates("ts_ns", keep="last").reset_index(drop=True)
    n_dedup = n_start - int(len(df))

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    finite = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    positive = (o > 0) & (h > 0) & (l > 0) & (c > 0)
    ohlc_ok = (h >= l) & (h >= np.minimum(o, c) - 1e-6) & (l <= np.maximum(o, c) + 1e-6)
    keep = finite & positive & ohlc_ok
    n_bad_ohlc = int((~keep).sum())
    df = df.loc[keep].reset_index(drop=True)

    df["high"] = np.maximum.reduce([df["high"].to_numpy(), df["open"].to_numpy(), df["close"].to_numpy()])
    df["low"] = np.minimum.reduce([df["low"].to_numpy(), df["open"].to_numpy(), df["close"].to_numpy()])

    c2 = df["close"].to_numpy(dtype=np.float64)
    glitch = np.zeros(len(df), dtype=bool)
    if len(c2) > 2:
        prev_jump = np.abs(c2[1:-1] - c2[:-2]) / c2[:-2]
        next_jump = np.abs(c2[1:-1] - c2[2:]) / c2[2:]
        rev_diff = np.abs(c2[2:] - c2[:-2]) / c2[:-2]
        glitch[1:-1] = (prev_jump > 0.15) & (next_jump > 0.15) & (rev_diff < 0.03)
    n_glitches = int(glitch.sum())
    glitch_ts = (
        [str(pd.Timestamp(int(t), tz="UTC")) for t in df["ts_ns"].to_numpy()[glitch][:20]]
        if n_glitches > 0
        else []
    )
    if n_glitches > 0:
        df = df.loc[~glitch].reset_index(drop=True)

    return df, {
        "rows_in": n_start,
        "duplicates_dropped": n_dedup,
        "bad_ohlc_dropped": n_bad_ohlc,
        "single_bar_glitches_dropped": n_glitches,
        "sample_glitch_timestamps": glitch_ts,
        "rows_out": int(len(df)),
    }


def build_sealed_xau_dataset(
    hd_parquet: Path,
    hf_parquet: Path | None,
    sealed_out: Path,
    audit_out: Path,
    manifest_out: Path,
) -> dict:
    """Run timezone audit, splice verified HF 2004-2008 + HistData 2009-2026, seal Parquet."""
    print("[Audit] Loading HistData M1 and applying empirical America/New_York DST -> UTC...")
    hd_df = pd.read_parquet(hd_parquet)
    # Recover raw HistData timestamp (ingest_histdata added fixed +5h) and convert with true US DST!
    ts_raw_ny = hd_df["ts_ns"].to_numpy(dtype=np.int64) - 5 * NS_HOUR
    hd_df["ts_ns"] = convert_hf_timestamps_to_utc(ts_raw_ny, "US_EASTERN", -5, -4)
    hd_df = hd_df.sort_values("ts_ns").drop_duplicates("ts_ns", keep="last").reset_index(drop=True)
    hd_macro_audit = verify_histdata_us_macro_spikes(hd_df)
    print(f"[Audit] HistData macro spikes (NY-DST corrected): {json.dumps(hd_macro_audit)}")

    hf_audit: dict = {"status": "NOT_PROVIDED"}
    spliced_pre2009 = False
    hf_pre_df: pd.DataFrame | None = None
    overlap_stats: dict = {}

    if hf_parquet is not None and hf_parquet.exists():
        print("[Audit] Loading HuggingFace ZombitX64 M1...")
        hf_df = pd.read_parquet(hf_parquet)
        hf_audit = audit_hf_offset_rule(hd_df, hf_df)
        print(f"[Audit] HF offset rule: {json.dumps(hf_audit)}")

        utc_ns = convert_hf_timestamps_to_utc(
            hf_df["ts_raw_ns"].to_numpy(dtype=np.int64),
            hf_audit["detected_rule"],
            hf_audit["winter_offset_hours"],
            hf_audit["summer_offset_hours"],
        )
        hf_df["ts_ns"] = utc_ns
        hf_df = hf_df.sort_values("ts_ns").drop_duplicates("ts_ns", keep="last").reset_index(drop=True)

        # Verify overall overlap median diff and correlation
        hd_min = hd_df[["ts_ns", "close"]].copy()
        hd_min["m"] = hd_min["ts_ns"].to_numpy(dtype=np.int64) // NS_MIN
        hf_min = hf_df[["ts_ns", "close", "volume"]].copy()
        hf_min["m"] = hf_min["ts_ns"].to_numpy(dtype=np.int64) // NS_MIN
        ov = hd_min.merge(hf_min, on="m", suffixes=("_hd", "_hf"), how="inner")
        if len(ov) > 10_000:
            diff_pct = np.abs(ov["close_hd"] - ov["close_hf"]) / ov["close_hd"] * 100.0
            med_diff = float(np.median(diff_pct))
            p95_diff = float(np.percentile(diff_pct, 95))
            # Check correlation across overlap
            ret_hd = np.diff(np.log(ov["close_hd"].to_numpy()))
            ret_hf = np.diff(np.log(ov["close_hf"].to_numpy()))
            # Filter adjacent minute gaps
            adj = np.diff(ov["m"].to_numpy()) == 1
            corr = float(np.corrcoef(ret_hd[adj], ret_hf[adj])[0, 1]) if adj.sum() > 1000 else 0.0
            overlap_stats = {
                "overlap_bars": int(len(ov)),
                "median_abs_diff_pct": round(med_diff, 6),
                "p95_abs_diff_pct": round(p95_diff, 6),
                "adjacent_1m_return_corr": round(corr, 6),
            }
            print(f"[Audit] Overlap stats: {json.dumps(overlap_stats)}")

            # Attach tick volume to HistData where HF aligns cleanly (< 0.5% price diff)
            vol_map = pd.DataFrame(
                {
                    "ts_ns": ov["ts_ns_hd"].to_numpy(dtype=np.int64),
                    "hf_vol": ov["volume"].to_numpy(dtype=np.float64),
                    "good": (diff_pct < 0.5).to_numpy(),
                }
            )
            vol_map = vol_map.loc[vol_map["good"], ["ts_ns", "hf_vol"]].drop_duplicates("ts_ns")
            hd_df = hd_df.merge(vol_map, on="ts_ns", how="left")
            hd_df["volume"] = np.where(hd_df["hf_vol"].notna(), hd_df["hf_vol"], hd_df["volume"])
            hd_df["has_volume"] = (hd_df["volume"] > 0).astype(np.int8)
            hd_df = hd_df.drop(columns=["hf_vol"])

            # Splice pre-2009 HF only if alignment audit passes (< 0.25% median diff)
            hd_start_ns = int(hd_df["ts_ns"].iloc[0])
            if med_diff < 0.25 and corr > 0.70:
                pre = hf_df.loc[hf_df["ts_ns"] < hd_start_ns, ["ts_ns", "open", "high", "low", "close", "volume"]].copy()
                pre["source"] = "hf_zombitx64"
                pre["has_volume"] = (pre["volume"] > 0).astype(np.int8)
                hf_pre_df = pre
                spliced_pre2009 = True
                print(f"[Audit] Splicing {len(pre):,} verified HF pre-2009 M1 bars!")
            else:
                print(f"[Audit] WARNING: HF alignment did not meet <0.25% & corr>0.70 threshold; using HistData only.")
        else:
            hd_df["has_volume"] = (hd_df["volume"] > 0).astype(np.int8)
    else:
        hd_df["has_volume"] = (hd_df["volume"] > 0).astype(np.int8)

    cols = ["ts_ns", "open", "high", "low", "close", "volume", "has_volume", "source"]
    if hf_pre_df is not None:
        combined = pd.concat([hf_pre_df[cols], hd_df[cols]], ignore_index=True)
    else:
        combined = hd_df[cols].copy()

    combined, clean_stats = clean_m1_bars(combined)
    sealed_out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(sealed_out, index=False, compression="snappy")

    # Compute calendar year coverage
    years = pd.to_datetime(combined["ts_ns"], unit="ns", utc=True).dt.year
    year_counts = {str(int(y)): int(cnt) for y, cnt in years.value_counts().sort_index().items()}

    # Assert strictly increasing
    ts_arr = combined["ts_ns"].to_numpy(dtype=np.int64)
    assert np.all(ts_arr[1:] > ts_arr[:-1]), "Timestamps are not strictly increasing!"

    digest = sha256_file(sealed_out)
    audit = {
        "histdata_us_macro_spike_audit": hd_macro_audit,
        "hf_timezone_audit": hf_audit,
        "hf_histdata_overlap": overlap_stats,
        "spliced_hf_pre2009": spliced_pre2009,
        "cleaning": clean_stats,
        "bars_per_year": year_counts,
    }
    manifest = {
        "dataset_id": "xauusd-m1-utc-sealed-v1",
        "path": str(sealed_out),
        "sha256": digest,
        "size_bytes": int(sealed_out.stat().st_size),
        "total_bars": int(len(combined)),
        "min_utc": str(pd.Timestamp(int(ts_arr[0]), tz="UTC")),
        "max_utc": str(pd.Timestamp(int(ts_arr[-1]), tz="UTC")),
        "calendar_years_count": len(year_counts),
        "spliced_hf_pre2009": spliced_pre2009,
        "volume_coverage_pct": round(float(combined["has_volume"].mean() * 100.0), 2),
        "price_min": round(float(combined["low"].min()), 4),
        "price_max": round(float(combined["high"].max()), 4),
        "strictly_increasing_utc": True,
    }
    audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Sealed] Wrote {sealed_out} ({manifest['total_bars']:,} bars, {manifest['min_utc']} .. {manifest['max_utc']}, sha256={digest[:16]}...)")
    return manifest
