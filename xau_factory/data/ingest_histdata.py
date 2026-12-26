"""Download and parse HistData ASCII 1-minute XAU/USD quotes (2009-2026).

HistData ASCII M1 timestamps are fixed EST (UTC-5 without DST).
We convert them to UTC (+5 hours) and verify empirically in timezone_audit.py.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

HISTDATA_BASE = "https://www.histdata.com"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _extract_form_fields(html: str) -> dict[str, str]:
    """Extract hidden input fields from the HistData file_down form."""
    m = re.search(r'<form[^>]*id="file_down"[^>]*>(.*?)</form>', html, re.S | re.I)
    if not m:
        raise ValueError("HistData file_down form not found")
    block = m.group(1)
    fields: dict[str, str] = {}
    for inp in re.finditer(
        r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', block, re.I
    ):
        fields[inp.group(1)] = inp.group(2)
    if "tk" not in fields or not fields["tk"]:
        raise ValueError("HistData token 'tk' missing from form")
    return fields


def download_histdata_zip(
    session: requests.Session,
    year: int,
    raw_dir: Path,
    month: int | None = None,
    retries: int = 3,
    pause_sec: float = 0.8,
) -> Path | None:
    """Download one annual or monthly HistData XAUUSD M1 ASCII zip file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if month is None:
        tag = f"{year}"
        page_url = f"{HISTDATA_BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/xauusd/{year}"
    else:
        tag = f"{year}_{month:02d}"
        page_url = f"{HISTDATA_BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/xauusd/{year}/{month}"

    out_path = raw_dir / f"HISTDATA_COM_ASCII_XAUUSD_M1_{tag}.zip"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        if zipfile.is_zipfile(out_path):
            return out_path
        out_path.unlink(missing_ok=True)

    for attempt in range(1, retries + 1):
        try:
            r_page = session.get(
                page_url,
                headers={"User-Agent": USER_AGENT},
                timeout=25,
            )
            if r_page.status_code == 404:
                return None
            r_page.raise_for_status()
            if "file_down" not in r_page.text:
                # Monthly file not published yet (e.g., future month in 2026)
                return None
            fields = _extract_form_fields(r_page.text)
            time.sleep(0.3)
            r_zip = session.post(
                f"{HISTDATA_BASE}/get.php",
                data=fields,
                headers={
                    "User-Agent": USER_AGENT,
                    "Referer": page_url,
                    "Origin": HISTDATA_BASE,
                },
                timeout=90,
            )
            r_zip.raise_for_status()
            content = r_zip.content
            if len(content) < 5_000 or not content[:2] == b"PK":
                raise ValueError(
                    f"Unexpected response for {tag}: len={len(content)} head={content[:40]!r}"
                )
            out_path.write_bytes(content)
            if not zipfile.is_zipfile(out_path):
                out_path.unlink(missing_ok=True)
                raise ValueError(f"Downloaded file for {tag} is not a valid zip")
            time.sleep(pause_sec)
            return out_path
        except Exception as exc:
            if attempt == retries:
                print(f"[HistData] FAILED {tag} after {retries} attempts: {exc}")
                return None
            time.sleep(1.5 * attempt)
    return None


def parse_histdata_zip(zip_path: Path) -> pd.DataFrame:
    """Parse one HistData M1 ASCII zip into a DataFrame with UTC timestamps (ns)."""
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV inside {zip_path}")
        for name in csv_names:
            with zf.open(name) as f:
                df = pd.read_csv(
                    f,
                    sep=";",
                    header=None,
                    names=["dt_str", "open", "high", "low", "close", "volume"],
                    dtype={
                        "dt_str": str,
                        "open": np.float64,
                        "high": np.float64,
                        "low": np.float64,
                        "close": np.float64,
                        "volume": np.float64,
                    },
                )
                frames.append(df)
    if not frames:
        return pd.DataFrame(
            columns=["ts_ns", "open", "high", "low", "close", "volume", "source"]
        )
    all_df = pd.concat(frames, ignore_index=True)
    # HistData timestamps are YYYYMMDD HHMMSS in fixed EST (UTC-5, NO DST)
    dt_est = pd.to_datetime(all_df["dt_str"], format="%Y%m%d %H%M%S", errors="coerce")
    valid = dt_est.notna()
    all_df = all_df.loc[valid].copy()
    dt_utc = dt_est.loc[valid] + pd.Timedelta(hours=5)
    ts_ns = dt_utc.dt.as_unit("ns").astype("int64").to_numpy()
    out = pd.DataFrame(
        {
            "ts_ns": ts_ns,
            "open": all_df["open"].to_numpy(dtype=np.float64),
            "high": all_df["high"].to_numpy(dtype=np.float64),
            "low": all_df["low"].to_numpy(dtype=np.float64),
            "close": all_df["close"].to_numpy(dtype=np.float64),
            "volume": all_df["volume"].to_numpy(dtype=np.float64),
            "source": np.full(len(all_df), "histdata", dtype=object),
        }
    )
    return out


def fetch_and_build_histdata_parquet(
    raw_dir: Path,
    out_parquet: Path,
    years: Iterable[int] = range(2009, 2026),
    include_2026_months: bool = True,
) -> dict:
    """Download all requested HistData zips and write combined UTC Parquet."""
    session = requests.Session()
    downloaded: list[Path] = []
    missing: list[str] = []

    for y in years:
        zp = download_histdata_zip(session, y, raw_dir)
        if zp is not None:
            print(f"[HistData] {y}: OK ({zp.stat().st_size / 1024:.1f} KB)")
            downloaded.append(zp)
        else:
            print(f"[HistData] {y}: MISSING")
            missing.append(str(y))

    if include_2026_months:
        for m in range(1, 13):
            zp = download_histdata_zip(session, 2026, raw_dir, month=m)
            if zp is not None:
                print(f"[HistData] 2026-{m:02d}: OK ({zp.stat().st_size / 1024:.1f} KB)")
                downloaded.append(zp)
            else:
                # Stop once we hit unpublished month after getting at least one
                if m >= 11:
                    break

    if not downloaded:
        raise RuntimeError("No HistData zip files downloaded")

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    min_ts = None
    max_ts = None
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if out_parquet.exists():
        out_parquet.unlink()

    try:
        for zp in sorted(downloaded):
            df = parse_histdata_zip(zp)
            if df.empty:
                continue
            df = df.sort_values("ts_ns").drop_duplicates("ts_ns", keep="last")
            t0, t1 = int(df["ts_ns"].iloc[0]), int(df["ts_ns"].iloc[-1])
            min_ts = t0 if min_ts is None else min(min_ts, t0)
            max_ts = t1 if max_ts is None else max(max_ts, t1)
            total_rows += len(df)
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_parquet, table.schema, compression="snappy")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    return {
        "files_downloaded": len(downloaded),
        "missing_years": missing,
        "total_rows": total_rows,
        "min_utc": str(pd.Timestamp(min_ts, tz="UTC")) if min_ts is not None else None,
        "max_utc": str(pd.Timestamp(max_ts, tz="UTC")) if max_ts is not None else None,
        "out_parquet": str(out_parquet),
    }
