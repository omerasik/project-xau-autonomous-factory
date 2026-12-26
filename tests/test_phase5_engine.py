"""Unit tests for Phase 5: 6 macro-crisis/short-balanced alphas, balanced PBO selector, and 4 causal routers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase5_engine import (
    simulate_causal_adaptive_voltarget_exp3,
    simulate_causal_ensemble_blend,
    simulate_causal_macro_crisis_exp3,
    simulate_causal_risk_budget_moe,
)
from xau_factory.backtest.models import TradeRecord
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.features.phase5_alphas import PHASE5_ALPHA_NAMES, compute_phase5_alpha
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.search.pbo_optimizer import (
    evaluate_long_short_balance_discovery,
    select_balanced_low_pbo_sleeves_discovery,
)


def _synth_bars(n: int = 520):
    rng = np.random.default_rng(123)
    ts0 = 1_500_000_000_000_000_000
    ts = ts0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000
    rets = rng.normal(0.0001, 0.005, size=n)
    c = 1800.0 * np.exp(np.cumsum(rets))
    o = np.r_[1800.0, c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(0.0, 2.5, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0.0, 2.5, n))
    v = rng.uniform(100.0, 500.0, n)
    return resample_from_m1(ts, o, h, l, c, v, "1H")


def _mk_trade(tid: int, ent_d: int, ext_d: int, r: float, direction: int = 1, reg: int = 1) -> TradeRecord:
    ns_d = 86_400_000_000_000
    return TradeRecord(
        trade_id=tid, direction=direction, entry_bar=ent_d, exit_bar=ext_d,
        entry_ts_ns=ent_d * ns_d, exit_ts_ns=ext_d * ns_d,
        entry_year=2010 + ent_d // 365, exit_year=2010 + ext_d // 365,
        entry_price=100.0, exit_price=100.0 + r * direction, initial_sl=99.0, initial_sl_dist=1.0,
        units_oz=1.0, initial_risk_usd=1000.0, gross_pnl_usd=1000.0 * r,
        cost_usd=0.0, swap_usd=0.0, net_pnl_usd=1000.0 * r, realized_r=r,
        partial_taken=False, exit_reason="TAKE_PROFIT" if r > 0 else "STOP_LOSS",
        hold_bars=max(1, ext_d - ent_d), ambiguous_bar=False, entry_regime=reg,
    )


def test_phase5_alphas_prefix_invariance_with_and_without_macro():
    bd = _synth_bars(520)
    n = len(bd)
    rng = np.random.default_rng(7)
    dxy = 95.0 + np.cumsum(rng.normal(0.0, 0.25, n))
    dfii = 1.0 + np.cumsum(rng.normal(0.0, 0.02, n))
    dgs = 2.5 + np.cumsum(rng.normal(0.0, 0.03, n))
    vix = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.4, n)), 10.0, 55.0)
    assert len(PHASE5_ALPHA_NAMES) == 6

    for fam in PHASE5_ALPHA_NAMES:
        # With causal macro inputs
        s_full, el_full, es_full = compute_phase5_alpha(bd, fam, threshold=1.0, dxy=dxy, dfii10=dfii, dgs10=dgs, vix=vix)
        assert s_full.dtype == np.int8 and el_full.dtype == np.bool_ and es_full.dtype == np.bool_
        for cut in (160, 280, 420):
            b_pre = bd.slice_mask(np.arange(n) < cut)
            sp, elp, esp = compute_phase5_alpha(b_pre, fam, threshold=1.0, dxy=dxy[:cut], dfii10=dfii[:cut], dgs10=dgs[:cut], vix=vix[:cut])
            assert np.array_equal(sp, s_full[:cut]), f"Macro prefix leak in {fam} at {cut}"
            assert np.array_equal(elp, el_full[:cut]), f"Macro ex_l leak in {fam} at {cut}"
            assert np.array_equal(esp, es_full[:cut]), f"Macro ex_s leak in {fam} at {cut}"

        # With None macro inputs (graceful fallback)
        sn_full, eln_full, esn_full = compute_phase5_alpha(bd, fam, threshold=1.0)
        for cut in (160, 280):
            b_pre = bd.slice_mask(np.arange(n) < cut)
            snp, elnp, esnp = compute_phase5_alpha(b_pre, fam, threshold=1.0)
            assert np.array_equal(snp, sn_full[:cut]), f"No-macro prefix leak in {fam} at {cut}"
            assert np.array_equal(elnp, eln_full[:cut]) and np.array_equal(esnp, esn_full[:cut])


def test_compile_genome_supports_all_6_phase5_alphas():
    bd = _synth_bars(500)
    bank = build_feature_bank(bd, fred_df=None, hmm_train_end_idx=200, htf_bars_map={"4H": bd, "1D": bd}, min_sl_dist=0.10)
    for fam in PHASE5_ALPHA_NAMES:
        g = StrategyGenome(
            entry_model={"family": fam, "threshold": 1.0},
            math_features={}, long_conditions={"enabled": True}, short_conditions={"enabled": True},
            market_regime={"enabled": False}, timeframe={"entry_tf": "1H", "regime_tf": "4H", "risk_tf": "1H"},
            session_filter={"session": "ALL_NON_ROLLOVER"}, confirmation_filters=[],
            stop_loss_model={"model": "atr", "param": 1.5, "lookback": 14},
            take_profit_model={"enabled": True, "tp_r": 2.5}, exit_model={},
            position_management={}, risk_management={"min_sl_dist": 0.10}, adaptation_model={},
        ).finalize()
        sig, sl, ex_l, ex_s, _, _ = compile_genome(g, bank)
        assert sig.dtype == np.int8 and ex_l.dtype == np.int8 and ex_s.dtype == np.int8
        assert np.all(np.isfinite(sl[14:])) and np.all(sl[14:] >= 0.10)


def test_ls_balance_and_balanced_low_pbo_selector():
    trs = [
        _mk_trade(0, 10, 12, 2.0, direction=1),
        _mk_trade(1, 20, 22, 1.5, direction=-1),
        _mk_trade(2, 30, 32, -0.5, direction=1),
    ]
    bal = evaluate_long_short_balance_discovery(trs, disc_end_year=2021)
    assert bal["both_sides_positive"] is True
    assert bal["ls_balance_score"] == 1.0

    rng = np.random.default_rng(31)
    days = pd.date_range("2004-01-01", "2021-12-31", freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    n = len(dids)
    classes = ["FX_Major", "Metals", "FX_Carry", "US_Index", "Energy", "Crypto"]
    data, scores, assets, s_cls, starts = {}, {}, {}, {}, {}
    for i, cl in enumerate(classes):
        nm = f"S{i}_{cl}"
        data[nm] = rng.normal(0.0007, 0.008, n)
        scores[nm] = 1.6 - 0.1 * i
        assets[nm] = f"A{i}"
        s_cls[nm] = cl
        starts[nm] = int(dids[0])
    df = pd.DataFrame(data, index=dids)
    sel, audit = select_balanced_low_pbo_sleeves_discovery(df, scores, assets, s_cls, starts, max_corr=0.35, target_pbo=0.25)
    assert audit["steps"][0]["n_selected"] == len(classes)
    assert len(sel) >= 5
    assert set(sel).issubset(set(data.keys()))
    assert audit["final_pbo_long"] <= audit["initial_pbo_long"]


def test_phase5_routers_prefix_invariance_risk_caps_and_no_clipping():
    rng = np.random.default_rng(55)
    days = pd.date_range("2015-01-01", periods=360, freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    n = len(dids)
    t_cut = 210
    df1 = pd.DataFrame({"X1": rng.normal(0.0009, 0.009, n), "X2": rng.normal(0.0007, 0.008, n)}, index=dids)
    df2 = df1.copy()
    df2.iloc[t_cut:, 0] = -0.20
    df2.iloc[t_cut:, 1] = 0.20
    starts = {"X1": int(dids[0]), "X2": int(dids[20])}
    w0 = {"X1": 0.5, "X2": 0.5}
    s_cls = {"X1": "FX_Major", "X2": "Crypto"}

    m_ts = dids * 86_400_000_000_000
    m1 = pd.DataFrame({"available_ts_ns": m_ts, "DTWEXBGS": np.linspace(90, 102, n), "DFII10": np.linspace(0.5, 1.4, n), "VIXCLS": np.full(n, 16.0)})
    m2 = m1.copy()
    m2.loc[t_cut:, "VIXCLS"] = 55.0

    # Adaptive voltarget EXP3
    v1 = simulate_causal_adaptive_voltarget_exp3(df1, ["X1", "X2"], starts, w0)
    v2 = simulate_causal_adaptive_voltarget_exp3(df2, ["X1", "X2"], starts, w0)
    assert np.allclose(v1["daily_returns"][:t_cut], v2["daily_returns"][:t_cut], atol=1e-12)

    # Zero fake clipping on crash day
    df_crash = df1.copy()
    df_crash.iloc[t_cut, :] = -0.15
    vc = simulate_causal_adaptive_voltarget_exp3(df_crash, ["X1", "X2"], starts, w0, pause_next_day_thresh=-0.03)
    assert vc["daily_returns"][t_cut] < -0.05
    assert vc["daily_returns"][t_cut + 1] == 0.0

    # Macro crisis EXP3
    mc1 = simulate_causal_macro_crisis_exp3(df1, ["X1", "X2"], starts, w0, m1, s_cls)
    mc2 = simulate_causal_macro_crisis_exp3(df2, ["X1", "X2"], starts, w0, m2, s_cls)
    assert np.allclose(mc1["daily_returns"][:t_cut], mc2["daily_returns"][:t_cut], atol=1e-12)

    # Risk-budgeted MoE: prefix invariance + strict per-class & global concurrent caps
    base_day = int(dids[0])
    tr_c1 = [_mk_trade(i, base_day + i * 2, base_day + i * 2 + 10, 1.0 if i % 3 else -1.0) for i in range(60)]
    tr_c2 = [_mk_trade(i, base_day + i * 2, base_day + i * 2 + 10, 1.2 if i % 4 else -1.0) for i in range(60)]
    tr_c1_mut = [_mk_trade(i, base_day + i * 2, base_day + i * 2 + 10, -8.0 if i >= 40 else (1.0 if i % 3 else -1.0)) for i in range(60)]
    mo1 = simulate_causal_risk_budget_moe(
        {"X1": tr_c1, "X2": tr_c2}, dids, {"X1": 0.12, "X2": 0.12}, {"X1": "Crypto", "X2": "Crypto"},
        macro_df_causal=m1, max_class_risk=0.018, max_concurrent_risk=0.036,
    )
    mo2 = simulate_causal_risk_budget_moe(
        {"X1": tr_c1_mut, "X2": tr_c2}, dids, {"X1": 0.12, "X2": 0.12}, {"X1": "Crypto", "X2": "Crypto"},
        macro_df_causal=m2, max_class_risk=0.018, max_concurrent_risk=0.036,
    )
    # Trade 40 enters at base_day + 80 -> index 80 in dids
    assert np.allclose(mo1["daily_returns"][:80], mo2["daily_returns"][:80], atol=1e-12)
    assert mo1["summary"]["peak_class_risk_obs"] <= 0.018 + 1e-9
    assert mo1["summary"]["peak_global_risk_obs"] <= 0.036 + 1e-9

    # Blend check
    bl = simulate_causal_ensemble_blend(mo1, mc1, w_a=0.5)
    assert np.allclose(bl["daily_returns"], 0.5 * mo1["daily_returns"] + 0.5 * mc1["daily_returns"], atol=1e-12)
