"""Unit tests for Phase 4: 31-family compiler integration, PBO optimizer, and strict causality."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase4_engine import (
    simulate_causal_dd_throttled_moe,
    simulate_causal_exp3_30r_throttle,
    simulate_causal_macro_regime_ensemble,
)
from xau_factory.backtest.models import TradeRecord
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.features.phase3_alphas import PHASE3_ALPHA_NAMES
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.search.pbo_optimizer import (
    evaluate_discovery_durability,
    select_low_pbo_sleeves_discovery,
)


def _synth_bars(n: int = 600):
    rng = np.random.default_rng(7)
    ts0 = 1_500_000_000_000_000_000
    ts = ts0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000
    rets = rng.normal(0.0002, 0.004, size=n)
    c = 2000.0 * np.exp(np.cumsum(rets))
    o = np.r_[2000.0, c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(0.0, 2.0, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0.0, 2.0, n))
    v = rng.uniform(100.0, 500.0, n)
    return resample_from_m1(ts, o, h, l, c, v, "1H")


def _mk_trade(tid: int, ent_d: int, ext_d: int, r: float, reg: int = 1) -> TradeRecord:
    ns_d = 86_400_000_000_000
    return TradeRecord(
        trade_id=tid, direction=1, entry_bar=ent_d, exit_bar=ext_d,
        entry_ts_ns=ent_d * ns_d, exit_ts_ns=ext_d * ns_d,
        entry_year=2010 + ent_d // 365, exit_year=2010 + ext_d // 365,
        entry_price=100.0, exit_price=100.0 + r, initial_sl=99.0, initial_sl_dist=1.0,
        units_oz=1.0, initial_risk_usd=1000.0, gross_pnl_usd=1000.0 * r,
        cost_usd=0.0, swap_usd=0.0, net_pnl_usd=1000.0 * r, realized_r=r,
        partial_taken=False, exit_reason="TAKE_PROFIT" if r > 0 else "STOP_LOSS",
        hold_bars=max(1, ext_d - ent_d), ambiguous_bar=False, entry_regime=reg,
    )


def test_compile_genome_supports_all_6_phase3_alphas():
    bd = _synth_bars(500)
    bank = build_feature_bank(bd, fred_df=None, hmm_train_end_idx=200, htf_bars_map={"4H": bd, "1D": bd}, min_sl_dist=0.10)
    assert len(PHASE3_ALPHA_NAMES) == 6
    for fam in PHASE3_ALPHA_NAMES:
        g = StrategyGenome(
            entry_model={"family": fam, "threshold": 1.0},
            math_features={}, long_conditions={"enabled": True}, short_conditions={"enabled": True},
            market_regime={"enabled": False}, timeframe={"entry_tf": "1H", "regime_tf": "4H", "risk_tf": "1H"},
            session_filter={"session": "ALL_NON_ROLLOVER"}, confirmation_filters=[],
            stop_loss_model={"model": "atr", "param": 1.5, "lookback": 14},
            take_profit_model={"enabled": True, "tp_r": 2.5}, exit_model={},
            position_management={}, risk_management={"min_sl_dist": 0.10}, adaptation_model={},
        ).finalize()
        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
        assert sig.dtype == np.int8 and len(sig) == len(bd)
        assert ex_l.dtype == np.int8 and ex_s.dtype == np.int8
        assert np.all(np.isfinite(sl[14:])) and np.all(sl[14:] >= 0.10)


def test_durability_and_low_pbo_selector():
    # Steady durable trades 2005..2021
    trs = [_mk_trade(i, i * 10, i * 10 + 5, 1.0 if i % 3 != 0 else -0.5) for i in range(400)]
    dur = evaluate_discovery_durability(trs, disc_end_year=2021)
    assert dur["era_pos_count"] == 3 and dur["stress_years_covered"] >= 4

    rng = np.random.default_rng(19)
    days = pd.date_range("2004-01-01", "2021-12-31", freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    n = len(dids)
    # 4 steady uncorrelated sleeves + 2 noisy inconsistent sleeves
    data = {}
    scores = {}
    assets = {}
    starts = {}
    for i in range(4):
        nm = f"A{i}_good"
        data[nm] = rng.normal(0.0008, 0.008, n)
        scores[nm] = 2.0 - 0.1 * i
        assets[nm] = f"SYM{i}"
        starts[nm] = int(dids[0])
    for i in range(2):
        nm = f"B{i}_noisy"
        s = rng.normal(0.0, 0.015, n)
        s[: n // 2] += 0.003
        s[n // 2 :] -= 0.0028
        data[nm] = s
        scores[nm] = 1.95
        assets[nm] = f"BAD{i}"
        starts[nm] = int(dids[0])
    df = pd.DataFrame(data, index=dids)
    sel, audit = select_low_pbo_sleeves_discovery(df, scores, assets, starts, max_corr=0.35, target_pbo=0.30)
    assert len(sel) >= 4
    assert audit["final_pbo_long"] <= audit["initial_pbo_long"]


def test_phase4_routers_strict_prefix_invariance_and_no_clipping():
    rng = np.random.default_rng(99)
    days = pd.date_range("2015-01-01", periods=350, freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    n = len(dids)
    t_cut = 210
    df1 = pd.DataFrame({"X1": rng.normal(0.0008, 0.01, n), "X2": rng.normal(0.0006, 0.009, n)}, index=dids)
    df2 = df1.copy()
    df2.iloc[t_cut:, 0] = -0.25
    df2.iloc[t_cut:, 1] = 0.25
    starts = {"X1": int(dids[0]), "X2": int(dids[30])}
    w0 = {"X1": 0.5, "X2": 0.5}

    e1 = simulate_causal_exp3_30r_throttle(df1, ["X1", "X2"], starts, w0)
    e2 = simulate_causal_exp3_30r_throttle(df2, ["X1", "X2"], starts, w0)
    assert np.allclose(e1["daily_returns"][:t_cut], e2["daily_returns"][:t_cut], atol=1e-12)
    assert np.allclose(e1["weight_history"].iloc[:t_cut].to_numpy(), e2["weight_history"].iloc[:t_cut].to_numpy(), atol=1e-12)
    # Zero fake daily loss clipping on day t_cut when X1 crashes -25% and X2 jumps +25%
    df_crash = df1.copy()
    df_crash.iloc[t_cut, :] = -0.15
    ec = simulate_causal_exp3_30r_throttle(df_crash, ["X1", "X2"], starts, w0, pause_next_day_thresh=-0.03)
    assert ec["daily_returns"][t_cut] < -0.05  # Unclipped real loss!
    assert ec["daily_returns"][t_cut + 1] == 0.0  # Causal next-day pause!

    # Macro-regime ensemble prefix invariance
    m_ts = dids * 86_400_000_000_000
    m1 = pd.DataFrame({"available_ts_ns": m_ts, "DTWEXBGS": np.linspace(90, 105, n), "DFII10": np.linspace(0.5, 1.5, n), "VIXCLS": np.full(n, 16.0)})
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 50.0
    s_cls = {"X1": "Metals", "X2": "Crypto"}
    mr1 = simulate_causal_macro_regime_ensemble(df1, ["X1", "X2"], starts, w0, m1, s_cls)
    mr2 = simulate_causal_macro_regime_ensemble(df2, ["X1", "X2"], starts, w0, m2, s_cls)
    assert np.allclose(mr1["daily_returns"][:t_cut], mr2["daily_returns"][:t_cut], atol=1e-12)
    assert mr1["macro_regime_history"][:t_cut] == mr2["macro_regime_history"][:t_cut]

    # DD-throttled MoE prefix invariance
    ns_d = 86_400_000_000_000
    base_day = int(dids[0])
    tr1 = [_mk_trade(i, base_day + i * 3, base_day + i * 3 + 2, -1.0 if i % 4 == 0 else 1.5) for i in range(60)]
    tr2 = [_mk_trade(i, base_day + i * 3, base_day + i * 3 + 2, -10.0 if i >= 45 else (-1.0 if i % 4 == 0 else 1.5)) for i in range(60)]
    mo1 = simulate_causal_dd_throttled_moe({"X1": tr1}, dids, {"X1": 0.14})
    mo2 = simulate_causal_dd_throttled_moe({"X1": tr2}, dids, {"X1": 0.14})
    assert np.allclose(mo1["daily_returns"][:135], mo2["daily_returns"][:135], atol=1e-12)
