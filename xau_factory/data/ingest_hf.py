"""Stream-download and chunk-parse ZombitX64 XAU/USD M1 JSONL (2004-2025) from HuggingFace.

Avoids loading the full multi-hundred-MB JSONL into RAM at once.
Timestamps are stored RAW (ts_raw_ns) until timezone_audit.py empirically determines
the exact UTC offset / DST rule against HistData on overlapping years.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

HF_XAU_1M_URL = (
    "https://huggingface.co/datasets/"
    "ZombitX64/xauusd-gold-price-historical-data-2004-2025/"
    "resolve/main/XAU_1m_data.jsonl"
)


def download_hf_jsonl(out_path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> Path:
    """Stream-download XAU_1m_data.jsonl if not already cached locally."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 100_000_000:
        print(f"[HF] Using cached {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        return out_path

    tmp_path = out_path.with_suffix(".jsonl.part")
    print(f"[HF] Downloading {HF_XAU_1M_URL} ...")
    with requests.get(HF_XAU_1M_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        written = 0
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_bytes):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
                    if total > 0 and written % (64 * 1024 * 1024) < chunk_bytes:
                        print(f"[HF]   {written / 1e6:.1f} / {total / 1e6:.1f} MB")
    tmp_path.replace(out_path)
    print(f"[HF] Downloaded {out_path.stat().st_size / 1e6:.1f} MB")
    return out_path


def parse_hf_jsonl_to_parquet(
    jsonl_path: Path, out_parquet: Path, batch_size: int = 250_000
) -> dict:
    """Parse XAU_1m_data.jsonl incrementally into Parquet with raw naive timestamps."""
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if out_parquet.exists():
        out_parquet.unlink()

    dates: list[str] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    bad_lines = 0
    min_raw = None
    max_raw = None

    def flush() -> None:
        nonlocal writer, total_rows, min_raw, max_raw
        if not dates:
            return
        dt = pd.to_datetime(dates, format="%Y.%m.%d %H:%M", errors="coerce")
        valid = np.asarray(dt.notna(), dtype=bool)
        if valid.any():
            ts_ns = dt[valid].as_unit("ns").astype("int64").to_numpy()
            df = pd.DataFrame(
                {
                    "ts_raw_ns": ts_ns,
                    "open": np.asarray(opens, dtype=np.float64)[valid],
                    "high": np.asarray(highs, dtype=np.float64)[valid],
                    "low": np.asarray(lows, dtype=np.float64)[valid],
                    "close": np.asarray(closes, dtype=np.float64)[valid],
                    "volume": np.asarray(vols, dtype=np.float64)[valid],
                }
            )
            t0, t1 = int(df["ts_raw_ns"].min()), int(df["ts_raw_ns"].max())
            min_raw = t0 if min_raw is None else min(min_raw, t0)
            max_raw = t1 if max_raw is None else max(max_raw, t1)
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_parquet, table.schema, compression="snappy")
            writer.write_table(table)
            total_rows += len(df)
        dates.clear()
        opens.clear()
        highs.clear()
        lows.clear()
        closes.clear()
        vols.clear()

    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    dates.append(obj["Date"])
                    opens.append(float(obj["Open"]))
                    highs.append(float(obj["High"]))
                    lows.append(float(obj["Low"]))
                    closes.append(float(obj["Close"]))
                    vols.append(float(obj.get("Volume", 0.0)))
                except Exception:
                    bad_lines += 1
                    continue
                if len(dates) >= batch_size:
                    flush()
        flush()
    finally:
        if writer is not None:
            writer.close()

    return {
        "total_rows": total_rows,
        "bad_lines": bad_lines,
        "min_raw": str(pd.Timestamp(min_raw)) if min_raw is not None else None,
        "max_raw": str(pd.Timestamp(max_raw)) if max_raw is not None else None,
        "out_parquet": str(out_parquet),
    }


def fetch_and_build_hf_parquet(raw_dir: Path, out_parquet: Path) -> dict:
    jsonl_path = download_hf_jsonl(raw_dir / "XAU_1m_data.jsonl")
    return parse_hf_jsonl_to_parquet(jsonl_path, out_parquet)
