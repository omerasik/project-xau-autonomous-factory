"""Live Market Data Tail Fetcher (Binance Public API + Yahoo Finance Fallback) for PAPER_ONLY Scanner."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import numpy as np
import pandas as pd

BINANCE_ENDPOINTS = (
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
)

YAHOO_TICKERS: dict[str, str] = {
    "XAUUSD": "GC=F",
    "EURUSD": "EURUSD=X",
    "USDJPY": "JPY=X",
    "GBPJPY": "GBPJPY=X",
    "AUDJPY": "AUDJPY=X",
    "USDCAD": "CAD=X",
    "SPXUSD": "^GSPC",
    "NSXUSD": "^NDX",
    "BCOUSD": "BZ=F",
}


def fetch_binance_15m_tail(symbol: str, start_ms: int, limit: int = 1000, timeout: int = 8) -> pd.DataFrame:
    """Fetch recent closed 15m klines from Binance public API (no API key required)."""
    for base in BINANCE_ENDPOINTS:
        url = f"{base}?symbol={symbol}&interval=15m&startTime={int(start_ms)}&limit={int(limit)}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ProjectXAU/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
            if not rows:
                continue
            now_ms = int(pd.Timestamp.now("UTC").value // 1_000_000)
            recs = []
            for r in rows:
                close_ms = int(r[6])
                if close_ms > now_ms:
                    continue  # strictly closed bars only!
                recs.append({
                    "ts_ns": int(r[0]) * 1_000_000,
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                    "volume": float(r[5]),
                })
            if recs:
                return pd.DataFrame(recs)
        except Exception:
            continue
    return pd.DataFrame(columns=["ts_ns", "open", "high", "low", "close", "volume"])


def fetch_yahoo_tail(symbol: str, interval: str = "60m", range_str: str = "1mo", timeout: int = 8) -> pd.DataFrame:
    """Best-effort live OHLCV tail from Yahoo Finance public chart API for FX/Gold/Indices/Oil."""
    ticker = YAHOO_TICKERS.get(symbol)
    if not ticker:
        return pd.DataFrame(columns=["ts_ns", "open", "high", "low", "close", "volume"])
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(ticker)}?interval={interval}&range={range_str}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = data["chart"]["result"][0]
        ts = res["timestamp"]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({
            "ts_ns": np.asarray(ts, dtype=np.int64) * 1_000_000_000,
            "open": np.asarray(q["open"], dtype=np.float64),
            "high": np.asarray(q["high"], dtype=np.float64),
            "low": np.asarray(q["low"], dtype=np.float64),
            "close": np.asarray(q["close"], dtype=np.float64),
            "volume": np.asarray(q.get("volume") or np.ones(len(ts)), dtype=np.float64),
        }).dropna(subset=["open", "high", "low", "close"])
        return df
    except Exception:
        return pd.DataFrame(columns=["ts_ns", "open", "high", "low", "close", "volume"])


def merge_tail_bars(base_df: pd.DataFrame, tail_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Append strictly newer closed bars onto base_df in memory without modifying disk files."""
    if tail_df.empty:
        return base_df, 0
    last_ts = int(base_df["ts_ns"].iloc[-1])
    newer = tail_df[tail_df["ts_ns"] > last_ts].copy()
    if newer.empty:
        return base_df, 0
    merged = pd.concat([base_df, newer], ignore_index=True).sort_values("ts_ns").drop_duplicates("ts_ns")
    return merged, int(len(newer))
