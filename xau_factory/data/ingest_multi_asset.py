"""Generalized real multi-asset data ingestion for Project XAU v2.

Supports:
  - HistData ASCII M1 quotes (FX majors/crosses, US indices, Brent oil) with empirical
    America/New_York DST vs fixed EST macro-spike audit (Jan 13:30 UTC, Jul 12:30 UTC).
  - Binance Spot API 15m klines (BTCUSDT, ETHUSDT) with native UTC timestamps and real volume.
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from xau_factory.data.asset_registry import AssetSpec, MULTI_SEALED_DIR, ROOT
from xau_factory.data.ingest_histdata import HISTDATA_BASE, USER_AGENT, _extract_form_fields
from xau_factory.data.timezone_audit import sha256_file, verify_histdata_us_macro_spikes


def _download_histdata_symbol_zip(
    slug: str,
    year: int,
    raw_dir: Path,
    month: int | None = None,
    retries: int = 3,
    pause_sec: float = 0.25,
) -> Path | None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if month is None:
        tag = f"{year}"
        page_url = f"{HISTDATA_BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{slug}/{year}"
    else:
        tag = f"{year}_{month:02d}"
        page_url = f"{HISTDATA_BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{slug}/{year}/{month}"

    out_path = raw_dir / f"HISTDATA_COM_ASCII_{slug.upper()}_M1_{tag}.zip"
    if out_path.exists() and out_path.stat().st_size > 2_000:
        if zipfile.is_zipfile(out_path):
            return out_path
        out_path.unlink(missing_ok=True)

    sess = requests.Session()
    for attempt in range(1, retries + 1):
        try:
            r_page = sess.get(page_url, headers={"User-Agent": USER_AGENT}, timeout=25)
            if r_page.status_code == 404:
                return None
            r_page.raise_for_status()
            if "file_down" not in r_page.text:
                return None
            fields = _extract_form_fields(r_page.text)
            time.sleep(0.15)
            r_zip = sess.post(
                f"{HISTDATA_BASE}/get.php",
                data=fields,
                headers={"User-Agent": USER_AGENT, "Referer": page_url, "Origin": HISTDATA_BASE},
                timeout=90,
            )
            r_zip.raise_for_status()
            content = r_zip.content
            if len(content) < 1_000 or content[:2] != b"PK":
                raise ValueError(f"Non-zip response len={len(content)} head={content[:40]!r}")
            out_path.write_bytes(content)
            if not zipfile.is_zipfile(out_path):
                out_path.unlink(missing_ok=True)
                raise ValueError("Corrupted zip")
            time.sleep(pause_sec)
            return out_path
        except Exception as exc:
            if attempt == retries:
                print(f"[HistData:{slug.upper()}] WARN failed {tag}: {exc}")
                return None
            time.sleep(1.2 * attempt)
    return None


def _parse_histdata_raw_df(zip_path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        for name in csv_names:
            with zf.open(name) as f:
                df = pd.read_csv(
                    f, sep=";", header=None,
                    names=["dt_str", "open", "high", "low", "close", "volume"],
                    dtype={"dt_str": str, "open": np.float64, "high": np.float64, "low": np.float64, "close": np.float64, "volume": np.float64},
                )
                frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["ts_raw_ns", "open", "high", "low", "close", "volume"])
    all_df = pd.concat(frames, ignore_index=True)
    dt = pd.to_datetime(all_df["dt_str"], format="%Y%m%d %H%M%S", errors="coerce")
    valid = dt.notna()
    all_df = all_df.loc[valid]
    ts_raw_ns = dt.loc[valid].dt.as_unit("ns").astype("int64").to_numpy()
    return pd.DataFrame({
        "ts_raw_ns": ts_raw_ns,
        "open": all_df["open"].to_numpy(np.float64),
        "high": all_df["high"].to_numpy(np.float64),
        "low": all_df["low"].to_numpy(np.float64),
        "close": all_df["close"].to_numpy(np.float64),
        "volume": all_df["volume"].to_numpy(np.float64),
    })


def _convert_raw_ny_or_est(df_raw: pd.DataFrame, use_ny_dst: bool) -> np.ndarray:
    ts_raw = df_raw["ts_raw_ns"].to_numpy(np.int64)
    if not use_ny_dst:
        return ts_raw + 5 * 3600 * 1_000_000_000
    dt = pd.to_datetime(ts_raw, unit="ns")
    dt_utc = dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)
    return dt_utc.as_unit("ns").astype("int64").to_numpy()


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    # Filter invalid OHLC rows
    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    l = df["low"].to_numpy(np.float64)
    c = df["close"].to_numpy(np.float64)
    ok = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        & (o > 0) & (h > 0) & (l > 0) & (c > 0)
        & (h >= l) & (h >= np.maximum(o, c) - 1e-12) & (l <= np.minimum(o, c) + 1e-12)
    )
    out = df.loc[ok].copy()
    out = out.sort_values("ts_ns", kind="mergesort").drop_duplicates("ts_ns", keep="last").reset_index(drop=True)
    # Remove extreme single-bar inverted spike glitches (>20% jump + immediate reversal)
    cc = out["close"].to_numpy(np.float64)
    if len(cc) > 5:
        r_prev = np.zeros(len(cc))
        r_next = np.zeros(len(cc))
        r_prev[1:] = np.abs(cc[1:] - cc[:-1]) / np.maximum(cc[:-1], 1e-12)
        r_next[:-1] = np.abs(cc[1:] - cc[:-1]) / np.maximum(cc[:-1], 1e-12)
        r_skip = np.zeros(len(cc))
        r_skip[1:-1] = np.abs(cc[2:] - cc[:-2]) / np.maximum(cc[:-2], 1e-12)
        glitch = (r_prev > 0.20) & (r_next > 0.20) & (r_skip < 0.03)
        if np.any(glitch):
            out = out.loc[~glitch].reset_index(drop=True)
    # Enforce strictly increasing timestamps
    out["volume"] = np.nan_to_num(out["volume"].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def ingest_histdata_asset(spec: AssetSpec, force: bool = False) -> dict[str, Any]:
    if spec.data_path.exists() and not force:
        info = json.loads((MULTI_SEALED_DIR / f"{spec.symbol}_audit.json").read_text()) if (MULTI_SEALED_DIR / f"{spec.symbol}_audit.json").exists() else {}
        if info:
            print(f"[SKIP cached] {spec.symbol} ({info.get('total_bars', 0):,} bars)")
            return info

    raw_dir = ROOT / "data" / "raw" / "histdata_multi" / spec.histdata_slug
    jobs: list[tuple[int, int | None]] = [(y, None) for y in range(spec.start_year, 2026)]
    for m in range(1, 13):
        jobs.append((2026, m))

    zips: list[Path] = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_download_histdata_symbol_zip, spec.histdata_slug, y, raw_dir, m): (y, m) for y, m in jobs}
        for f in as_completed(futs):
            zp = f.result()
            if zp is not None:
                zips.append(zp)
    zips.sort()
    if len(zips) < 5:
        raise RuntimeError(f"Insufficient zips downloaded for {spec.symbol}: {len(zips)}")
    print(f"[HistData:{spec.symbol}] Downloaded/cached {len(zips)} zip files. Parsing...")

    parts = [_parse_histdata_raw_df(zp) for zp in zips]
    raw_df = pd.concat(parts, ignore_index=True)
    del parts

    # Empirically test FIXED EST vs America/New_York (US DST) using US NFP/CPI spikes!
    ts_est = _convert_raw_ny_or_est(raw_df, use_ny_dst=False)
    df_est_probe = raw_df.assign(ts_ns=ts_est).iloc[:: max(1, len(raw_df) // 1_500_000)]
    aud_est = verify_histdata_us_macro_spikes(df_est_probe)

    ts_ny = _convert_raw_ny_or_est(raw_df, use_ny_dst=True)
    df_ny_probe = raw_df.assign(ts_ns=ts_ny).iloc[:: max(1, len(raw_df) // 1_500_000)]
    aud_ny = verify_histdata_us_macro_spikes(df_ny_probe)

    def _err_sum(aud: dict) -> int:
        tot = 0
        for k in ("jan_winter", "jul_summer"):
            if k in aud and "peak_minus_expected_min" in aud[k]:
                tot += abs(int(aud[k]["peak_minus_expected_min"]))
            else:
                tot += 999
        return tot

    err_est = _err_sum(aud_est)
    err_ny = _err_sum(aud_ny)
    use_ny = err_ny <= err_est
    chosen_rule = "America/New_York_US_DST" if use_ny else "FIXED_EST_UTC-5"
    chosen_aud = aud_ny if use_ny else aud_est
    ts_ns = ts_ny if use_ny else ts_est

    df = pd.DataFrame({
        "ts_ns": ts_ns,
        "open": raw_df["open"].to_numpy(np.float64),
        "high": raw_df["high"].to_numpy(np.float64),
        "low": raw_df["low"].to_numpy(np.float64),
        "close": raw_df["close"].to_numpy(np.float64),
        "volume": raw_df["volume"].to_numpy(np.float64),
    })
    del raw_df
    df = _clean_ohlcv(df)

    spec.data_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, spec.data_path, compression="zstd", compression_level=3)

    ts_arr = df["ts_ns"].to_numpy(np.int64)
    dt_min = str(pd.Timestamp(int(ts_arr[0]), unit="ns", tz="UTC"))
    dt_max = str(pd.Timestamp(int(ts_arr[-1]), unit="ns", tz="UTC"))
    yrs = pd.to_datetime(ts_arr, unit="ns", utc=True).year
    audit = {
        "symbol": spec.symbol,
        "asset_class": spec.asset_class,
        "source": spec.source,
        "base_tf_minutes": spec.base_tf_minutes,
        "path": str(spec.data_path),
        "sha256": sha256_file(spec.data_path),
        "size_bytes": int(spec.data_path.stat().st_size),
        "total_bars": int(len(df)),
        "min_utc": dt_min,
        "max_utc": dt_max,
        "calendar_years_count": int(yrs.nunique()),
        "price_min": float(df["low"].min()),
        "price_max": float(df["high"].max()),
        "strictly_increasing_utc": bool(np.all(np.diff(ts_arr) > 0)),
        "tz_rule_chosen": chosen_rule,
        "macro_spike_audit": chosen_aud,
        "est_err_min": err_est,
        "ny_dst_err_min": err_ny,
    }
    (MULTI_SEALED_DIR / f"{spec.symbol}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[SEALED:{spec.symbol}] {audit['total_bars']:,} bars | {dt_min[:10]}..{dt_max[:10]} ({audit['calendar_years_count']} yrs) | rule={chosen_rule} | jan={chosen_aud.get('jan_winter',{}).get('peak_utc')} jul={chosen_aud.get('jul_summer',{}).get('peak_utc')}")
    return audit


def ingest_binance_15m_asset(spec: AssetSpec, force: bool = False) -> dict[str, Any]:
    if spec.data_path.exists() and not force:
        aud_p = MULTI_SEALED_DIR / f"{spec.symbol}_audit.json"
        if aud_p.exists():
            info = json.loads(aud_p.read_text())
            print(f"[SKIP cached] {spec.symbol} ({info.get('total_bars', 0):,} bars)")
            return info

    url = "https://api.binance.com/api/v3/klines"
    start_ms = int(pd.Timestamp(f"{spec.start_year}-08-17 00:00:00", tz="UTC").value // 1_000_000)
    end_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    sess = requests.Session()
    rows: list[tuple[int, float, float, float, float, float]] = []
    cur = start_ms
    step_ms = 15 * 60 * 1000
    t0 = time.perf_counter()
    reqs = 0
    while cur < end_ms:
        for attempt in range(4):
            try:
                r = sess.get(
                    url,
                    params={"symbol": spec.symbol, "interval": "15m", "startTime": cur, "limit": 1000},
                    timeout=20,
                )
                r.raise_for_status()
                batch = r.json()
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Binance {spec.symbol} failed at {cur}: {exc}")
                time.sleep(1.5 * (attempt + 1))
        if not batch:
            break
        for k in batch:
            rows.append((int(k[0]) * 1_000_000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])))
        last_open_ms = int(batch[-1][0])
        nxt = last_open_ms + step_ms
        if nxt <= cur:
            break
        cur = nxt
        reqs += 1
        if len(batch) < 1000:
            break
        if reqs % 50 == 0:
            time.sleep(0.1)

    df = pd.DataFrame(rows, columns=["ts_ns", "open", "high", "low", "close", "volume"])
    # Drop final potentially incomplete bar
    if len(df) > 1:
        df = df.iloc[:-1].copy()
    df = _clean_ohlcv(df)

    spec.data_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), spec.data_path, compression="zstd", compression_level=3)
    ts_arr = df["ts_ns"].to_numpy(np.int64)
    dt_min = str(pd.Timestamp(int(ts_arr[0]), unit="ns", tz="UTC"))
    dt_max = str(pd.Timestamp(int(ts_arr[-1]), unit="ns", tz="UTC"))
    yrs = pd.to_datetime(ts_arr, unit="ns", utc=True).year
    audit = {
        "symbol": spec.symbol,
        "asset_class": spec.asset_class,
        "source": spec.source,
        "base_tf_minutes": spec.base_tf_minutes,
        "path": str(spec.data_path),
        "sha256": sha256_file(spec.data_path),
        "size_bytes": int(spec.data_path.stat().st_size),
        "total_bars": int(len(df)),
        "min_utc": dt_min,
        "max_utc": dt_max,
        "calendar_years_count": int(yrs.nunique()),
        "price_min": float(df["low"].min()),
        "price_max": float(df["high"].max()),
        "strictly_increasing_utc": bool(np.all(np.diff(ts_arr) > 0)),
        "tz_rule_chosen": "NATIVE_UTC_BINANCE",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (MULTI_SEALED_DIR / f"{spec.symbol}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[SEALED:{spec.symbol}] {audit['total_bars']:,} 15m bars | {dt_min[:10]}..{dt_max[:10]} ({audit['calendar_years_count']} yrs) in {audit['elapsed_sec']}s")
    return audit
