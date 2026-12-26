"""Data integrity and causal alignment tests (HTF, FRED macro, OHLC invariants)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xau_factory.data.ingest_fred import align_macro_causal
from xau_factory.data.timeframes import align_htf_causal, resample_from_m1

ROOT = Path(__file__).resolve().parents[1]


def test_htf_alignment_strictly_causal_under_future_perturbation():
    t0 = 1_609_459_200_000_000_000  # 2021-01-01 00:00:00 UTC
    n_m1 = 2000
    ts = t0 + np.arange(n_m1, dtype=np.int64) * 60_000_000_000
    rng = np.random.default_rng(7)
    c1 = 1800.0 + np.cumsum(rng.normal(0, 0.5, n_m1))
    o1 = np.roll(c1, 1); o1[0] = 1800.0
    h1 = np.maximum(o1, c1) + 0.2
    l1 = np.minimum(o1, c1) - 0.2
    v1 = np.ones(n_m1)

    # Perturb last 25% heavily
    cutoff_m1 = 1500
    c2 = c1.copy(); o2 = o1.copy(); h2 = h1.copy(); l2 = l1.copy()
    c2[cutoff_m1:] *= 2.0; o2[cutoff_m1:] *= 2.0; h2[cutoff_m1:] *= 2.5; l2[cutoff_m1:] *= 1.5

    b15_1 = resample_from_m1(ts, o1, h1, l1, c1, v1, "15m")
    b1h_1 = resample_from_m1(ts, o1, h1, l1, c1, v1, "1H")
    a1 = align_htf_causal(b15_1.close_ts_ns, b1h_1.close_ts_ns, b1h_1.close)

    b15_2 = resample_from_m1(ts, o2, h2, l2, c2, v1, "15m")
    b1h_2 = resample_from_m1(ts, o2, h2, l2, c2, v1, "1H")
    a2 = align_htf_causal(b15_2.close_ts_ns, b1h_2.close_ts_ns, b1h_2.close)

    cutoff_15 = int(np.searchsorted(b15_1.close_ts_ns, ts[cutoff_m1], side="left"))
    # Verify NO 15m bar before cutoff sees perturbed 1H close
    np.testing.assert_array_equal(a1[:cutoff_15], a2[:cutoff_15], err_msg="HTF lookahead leakage detected!")
    # Also verify first 3 15m bars (00:15, 00:30, 00:45) see NaN (1H bar 00:00-01:00 not closed yet!)
    assert np.isnan(a1[0]) and np.isnan(a1[1]) and np.isnan(a1[2])
    # Fourth 15m bar (closes at 01:00) sees completed 1H bar 00:00-01:00
    assert np.isclose(a1[3], b1h_1.close[0])


def test_fred_macro_causal_lag():
    d1 = pd.Timestamp("2021-01-04 00:00:00", tz="UTC")
    # Observation dated Jan 4 becomes available Jan 5 at 22:00 UTC
    avail = np.array([(d1 + pd.Timedelta(days=1, hours=22)).value], dtype=np.int64)
    macro = pd.DataFrame({"available_ts_ns": avail, "DGS10": [1.05]})
    bars_before = np.array([
        pd.Timestamp("2021-01-04 23:00:00", tz="UTC").value,
        pd.Timestamp("2021-01-05 21:59:00", tz="UTC").value,
    ], dtype=np.int64)
    bars_after = np.array([
        pd.Timestamp("2021-01-05 22:00:00", tz="UTC").value,
        pd.Timestamp("2021-01-06 10:00:00", tz="UTC").value,
    ], dtype=np.int64)
    assert np.all(np.isnan(align_macro_causal(bars_before, macro, "DGS10")))
    assert np.allclose(align_macro_causal(bars_after, macro, "DGS10"), 1.05)


def test_sealed_dataset_integrity_if_present():
    sealed = ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet"
    manifest_p = ROOT / "data" / "sealed" / "manifest.json"
    if not sealed.exists():
        pytest.skip("Sealed dataset not built yet")
    manifest = json.loads(manifest_p.read_text())
    assert manifest["calendar_years_count"] >= 10
    df = pd.read_parquet(sealed, columns=["ts_ns", "open", "high", "low", "close"])
    ts = df["ts_ns"].to_numpy(np.int64)
    assert np.all(ts[1:] > ts[:-1]), "Timestamps must be strictly increasing"
    assert np.all(df["open"].to_numpy() > 0)
    assert np.all(df["high"].to_numpy() >= df["low"].to_numpy())
    assert np.all(df["high"].to_numpy() >= np.minimum(df["open"].to_numpy(), df["close"].to_numpy()) - 1e-6)
    assert np.all(df["low"].to_numpy() <= np.maximum(df["open"].to_numpy(), df["close"].to_numpy()) + 1e-6)
