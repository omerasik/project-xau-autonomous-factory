"""Unit tests for Phase 9 Autonomous Market-Reading Brain."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase9_autonomous_brain import (
    _comp_dd_multiplier_p9,
    simulate_phase9_autonomous_brain,
    simulate_phase9_frozen_control,
)


def _make_days(n: int = 280, start: str = "2018-01-01") -> np.ndarray:
    days = pd.date_range(start, periods=n, freq="D", tz="UTC")
    return (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)


def _make_macro(dids: np.ndarray, vix_val: float = 16.0) -> pd.DataFrame:
    n = len(dids)
    return pd.DataFrame(
        {
            "available_ts_ns": dids * 86_400_000_000_000,
            "DTWEXBGS": np.linspace(92.0, 100.0, n),
            "DFII10": np.linspace(0.4, 1.1, n),
            "VIXCLS": np.full(n, vix_val, dtype=np.float64),
        }
    )


def test_phase9_prefix_invariance_zero_clipping_and_brake():
    assert _comp_dd_multiplier_p9(0.02) == 1.0
    assert np.isclose(_comp_dd_multiplier_p9(0.058), 0.38)
    assert np.isclose(_comp_dd_multiplier_p9(0.09), 0.18)

    rng = np.random.default_rng(909)
    n = 280
    t_cut = 160
    dids = _make_days(n)
    cols = ["S_FX", "S_MET", "S_IDX", "S_CRY"]
    starts = {c: int(dids[0]) for c in cols}
    s_cls = {"S_FX": "FX_Major", "S_MET": "Metals", "S_IDX": "US_Index", "S_CRY": "Crypto"}
    sched = [
        (int(dids[0]), ["S_FX", "S_MET"], {"S_FX": 0.5, "S_MET": 0.5}),
        (int(dids[120]), ["S_MET", "S_IDX", "S_CRY"], {"S_MET": 0.34, "S_IDX": 0.33, "S_CRY": 0.33}),
    ]
    df1 = pd.DataFrame({c: rng.normal(0.001, 0.007, n) for c in cols}, index=dids)
    df2 = df1.copy()
    df2.iloc[t_cut:, :] = -0.18
    m1 = _make_macro(dids, 16.0)
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 55.0

    r1 = simulate_phase9_autonomous_brain(df1, sched, starts, m1, s_cls)
    r2 = simulate_phase9_autonomous_brain(df2, sched, starts, m2, s_cls)
    assert np.allclose(r1["daily_returns"][:t_cut], r2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(r1["scales"][:t_cut], r2["scales"][:t_cut], atol=1e-12)
    assert r2["daily_returns"][t_cut] < -0.05
    assert r2["daily_returns"][t_cut + 1] == 0.0

    f1 = simulate_phase9_frozen_control(df1, sched[0][1], sched[0][2], starts, m1, s_cls)
    f2 = simulate_phase9_frozen_control(df2, sched[0][1], sched[0][2], starts, m2, s_cls)
    assert np.allclose(f1["daily_returns"][:t_cut], f2["daily_returns"][:t_cut], atol=1e-12)
