"""Fetch FRED macro series via HTTP/1.1 and attach strict causal availability timestamps.

Every daily observation dated D is stamped available_utc = (D + 1 day) at 22:00 UTC,
ensuring intraday/daily bars NEVER see day D's closing print before it is published.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

FRED_SERIES: dict[str, str] = {
    "DTWEXBGS": "Nominal Broad U.S. Dollar Index",
    "DGS10": "10-Year Treasury Constant Maturity Rate",
    "DFII10": "10-Year Treasury Inflation-Indexed Security (Real Yield)",
    "DFF": "Effective Federal Funds Rate",
    "VIXCLS": "CBOE Volatility Index (VIX)",
    "GVZCLS": "CBOE Gold ETF Volatility Index (GVZ)",
}


def fetch_fred_series(series_id: str, raw_dir: Path, retries: int = 1) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"{series_id}.csv"
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    text: str | None = None
    if csv_path.exists() and csv_path.stat().st_size > 1_000:
        text = csv_path.read_text(encoding="utf-8")
    else:
        for attempt in range(1, retries + 1):
            try:
                import subprocess
                res = subprocess.run(
                    ["curl", "-sL", "--http1.1", "--max-time", "10", "-A", "Mozilla/5.0", url],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0 and ("observation_date" in res.stdout[:100] or "DATE" in res.stdout[:100]):
                    text = res.stdout
                    csv_path.write_text(text, encoding="utf-8")
                    break
                if attempt == retries:
                    raise RuntimeError(f"curl failed rc={res.returncode} len={len(res.stdout)}")
            except Exception as exc:
                if attempt == retries:
                    raise RuntimeError(f"FRED fetch failed for {series_id}: {exc}") from exc

    assert text is not None
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df["obs_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df[series_id] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["obs_date", series_id]).sort_values("obs_date")
    # Strict causal availability: observation dated D becomes usable at (D+1) 22:00 UTC
    avail_utc = df["obs_date"] + pd.Timedelta(days=1, hours=22)
    out = pd.DataFrame(
        {
            "obs_date": df["obs_date"].dt.strftime("%Y-%m-%d"),
            "available_ts_ns": avail_utc.dt.as_unit("ns").astype("int64"),
            "series_id": series_id,
            "value": df[series_id].astype(np.float64),
        }
    )
    return out


def build_fred_causal_parquet(raw_dir: Path, out_parquet: Path) -> dict:
    """Download all FRED series and save wide causal-timestamped Parquet."""
    long_frames: list[pd.DataFrame] = []
    summary: dict[str, dict] = {}
    for sid, desc in FRED_SERIES.items():
        try:
            df = fetch_fred_series(sid, raw_dir)
            long_frames.append(df)
            summary[sid] = {
                "description": desc,
                "rows": int(len(df)),
                "min_obs": str(df["obs_date"].iloc[0]),
                "max_obs": str(df["obs_date"].iloc[-1]),
            }
            print(f"[FRED] {sid}: {len(df)} rows ({df['obs_date'].iloc[0]} .. {df['obs_date'].iloc[-1]})")
        except Exception as exc:
            print(f"[FRED] {sid}: FAILED ({exc})")
            summary[sid] = {"description": desc, "error": str(exc)}

    if not long_frames:
        raise RuntimeError("No FRED series fetched successfully")

    combined = pd.concat(long_frames, ignore_index=True)
    wide = (
        combined.pivot_table(
            index="available_ts_ns", columns="series_id", values="value", aggfunc="last"
        )
        .sort_index()
        .ffill()
        .reset_index()
    )
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out_parquet, index=False, compression="snappy")
    return {
        "out_parquet": str(out_parquet),
        "rows": int(len(wide)),
        "series": summary,
    }


def build_yahoo_macro_fallback(raw_dir: Path, out_parquet: Path) -> dict:
    """Fetch 2004-2026 daily macro series from Yahoo Finance with strict (D+1) 22:00 UTC causal lag.

    Maps to FRED-compatible column names:
      DX-Y.NYB -> DTWEXBGS (US Dollar Index DXY)
      ^TNX     -> DGS10    (US 10Y Treasury Yield %)
      ^IRX     -> DFF      (13-Week T-Bill short rate %)
      ^VIX     -> VIXCLS   (CBOE Volatility Index)
      ^GVZ     -> GVZCLS   (CBOE Gold ETF Volatility Index)
      DFII10   -> yield-curve slope/spread proxy (^TNX - ^IRX), documented explicitly
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("DX-Y.NYB", "DTWEXBGS", "US Dollar Index (DXY) — Yahoo daily close"),
        ("%5ETNX", "DGS10", "US 10Y Treasury Yield — Yahoo daily close"),
        ("%5EIRX", "DFF", "13-Week T-Bill Yield (short-rate proxy) — Yahoo daily close"),
        ("%5EVIX", "VIXCLS", "CBOE Volatility Index (VIX) — Yahoo daily close"),
        ("%5EGVZ", "GVZCLS", "CBOE Gold ETF Volatility Index (GVZ) — Yahoo daily close"),
    ]
    long_frames: list[pd.DataFrame] = []
    summary: dict[str, dict] = {}
    for sym, col_name, desc in mapping:
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
            "?period1=1072915200&period2=1800000000&interval=1d"
        )
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        payload = r.json()["chart"]["result"][0]
        ts_list = payload["timestamp"]
        closes = payload["indicators"]["quote"][0]["close"]
        df = pd.DataFrame({"ts": ts_list, "val": closes}).dropna()
        obs_dt = pd.to_datetime(df["ts"], unit="s", utc=True).dt.normalize().dt.tz_localize(None)
        avail_utc = obs_dt + pd.Timedelta(days=1, hours=22)
        out = pd.DataFrame(
            {
                "obs_date": obs_dt.dt.strftime("%Y-%m-%d"),
                "available_ts_ns": avail_utc.dt.as_unit("ns").astype("int64"),
                "series_id": col_name,
                "value": df["val"].astype(np.float64),
            }
        ).drop_duplicates("available_ts_ns", keep="last")
        long_frames.append(out)
        summary[col_name] = {
            "source_symbol": sym,
            "description": desc,
            "rows": int(len(out)),
            "min_obs": str(out["obs_date"].iloc[0]),
            "max_obs": str(out["obs_date"].iloc[-1]),
        }
        print(f"[YahooMacro] {sym} -> {col_name}: {len(out)} rows ({out['obs_date'].iloc[0]} .. {out['obs_date'].iloc[-1]})")

    combined = pd.concat(long_frames, ignore_index=True)
    wide = (
        combined.pivot_table(
            index="available_ts_ns", columns="series_id", values="value", aggfunc="last"
        )
        .sort_index()
        .ffill()
        .reset_index()
    )
    if "DGS10" in wide.columns and "DFF" in wide.columns:
        wide["DFII10"] = wide["DGS10"] - wide["DFF"]
        summary["DFII10"] = {
            "source_symbol": "^TNX - ^IRX",
            "description": "10Y minus 3M Treasury curve proxy (substitute for TIPS real yield DFII10 while FRED unavailable)",
            "rows": int(wide["DFII10"].notna().sum()),
        }
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out_parquet, index=False, compression="snappy")
    return {
        "source": "yahoo_finance_daily_macro",
        "causal_lag_rule": "available_ts_ns = (observation_date + 1 day) at 22:00 UTC",
        "out_parquet": str(out_parquet),
        "rows": int(len(wide)),
        "series": summary,
    }


def align_macro_causal(
    bar_close_ts_ns: np.ndarray, macro_df: pd.DataFrame, col: str
) -> np.ndarray:
    """Align FRED macro column strictly causally: only records with available_ts_ns <= bar_close_ts_ns."""
    if col not in macro_df.columns:
        return np.full(len(bar_close_ts_ns), np.nan, dtype=np.float64)
    avail = macro_df["available_ts_ns"].to_numpy(dtype=np.int64)
    vals = macro_df[col].to_numpy(dtype=np.float64)
    idx = np.searchsorted(avail, bar_close_ts_ns, side="right") - 1
    out = np.full(len(bar_close_ts_ns), np.nan, dtype=np.float64)
    valid = idx >= 0
    out[valid] = vals[idx[valid]]
    return out
