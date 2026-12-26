"""Tests for Phase 6 compiler custom lookbacks, zscore_mr, Pine v5 export, and GPU hit bridge."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.run_phase6_gpu_ingest_and_fx_sweep import (
    build_fine_exit_grid,
    gpu_hit_to_genome,
)
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.features.tech_features import donchian, ema, sma
from xau_factory.genome.compiler import (
    _crossover,
    build_feature_bank,
    compile_genome,
    compute_entry_signal,
)
from xau_factory.genome.schema import StrategyGenome


def _make_bank_pair(n: int = 800, cutoff: int = 550):
    rng = np.random.default_rng(2026)
    t0 = 1_609_459_200_000_000_000  # 2021-01-01 UTC
    ts = t0 + np.arange(n, dtype=np.int64) * 3600_000_000_000
    ret = rng.normal(0.0, 0.005, n)
    c1 = 1800.0 * np.exp(np.cumsum(ret))
    o1 = np.empty_like(c1)
    o1[0] = 1800.0
    o1[1:] = c1[:-1]
    h1 = np.maximum(o1, c1) * (1.0 + np.abs(rng.normal(0.0, 0.002, n)))
    l1 = np.minimum(o1, c1) * (1.0 - np.abs(rng.normal(0.0, 0.002, n)))
    v1 = rng.uniform(50.0, 500.0, n)

    c2 = c1.copy()
    o2 = o1.copy()
    h2 = h1.copy()
    l2 = l1.copy()
    v2 = v1.copy()
    c2[cutoff:] *= 2.5
    o2[cutoff:] *= 2.5
    h2[cutoff:] *= 3.0
    l2[cutoff:] *= 2.0
    v2[cutoff:] *= 10.0

    b1 = resample_from_m1(ts, o1, h1, l1, c1, v1, "1H")
    b2 = resample_from_m1(ts, o2, h2, l2, c2, v2, "1H")
    fb1 = build_feature_bank(b1, fred_df=None, hmm_train_end_idx=250, fast_intraday=True)
    fb2 = build_feature_bank(b2, fred_df=None, hmm_train_end_idx=250, fast_intraday=True)
    return fb1, fb2, cutoff


def _base_genome(entry_model: dict, sl_model: str = "atr", sl_param: float = 1.5) -> StrategyGenome:
    return StrategyGenome(
        entry_model=entry_model,
        math_features={},
        long_conditions={"enabled": True},
        short_conditions={"enabled": True},
        market_regime={"enabled": False},
        timeframe={"entry_tf": "1H", "regime_tf": "4H", "risk_tf": "1H"},
        session_filter={"session": "ALL_NON_ROLLOVER"},
        confirmation_filters=[],
        stop_loss_model={"model": sl_model, "param": sl_param, "lookback": 14},
        take_profit_model={"enabled": True, "tp_r": 2.5},
        exit_model={
            "be_enabled": False,
            "be_trigger_r": 0.0,
            "be_offset_r": 0.0,
            "trail_enabled": False,
            "trail_mult": 0.0,
            "trail_start_r": 0.0,
            "partial_enabled": False,
            "partial_tp_r": 0.0,
            "partial_tp_frac": 0.0,
            "be_on_partial": False,
            "time_enabled": False,
            "max_hold_bars": 0,
            "use_signal_exit": False,
            "use_regime_exit": False,
        },
        position_management={"order_type": 0, "order_offset_atr": 0.0, "cooldown_bars": 0},
        risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": 30.0, "min_sl_dist": 0.10},
        adaptation_model={"enabled": False},
    ).finalize()


def test_custom_lookback_prefix_invariance_and_formulas():
    fb1, fb2, cutoff = _make_bank_pair()
    c = fb1.bars.close
    h = fb1.bars.high
    l = fb1.bars.low
    n = len(c)

    # donchian_breakout custom lookbacks
    for lb in (14, 40, 160):
        s1, exl1, exs1 = compute_entry_signal(fb1, "donchian_breakout", threshold=1.0, lookback=lb)
        s2, exl2, exs2 = compute_entry_signal(fb2, "donchian_breakout", threshold=1.0, lookback=lb)
        np.testing.assert_array_equal(s1[:cutoff], s2[:cutoff])
        np.testing.assert_array_equal(exl1[:cutoff], exl2[:cutoff])
        np.testing.assert_array_equal(exs1[:cutoff], exs2[:cutoff])
        assert np.all(s1[: min(n, lb + 5)] == 0)

        hh, ll = donchian(h, l, lb)
        mid = sma(c, lb)
        exp_sig = np.where(c > hh, 1, np.where(c < ll, -1, 0)).astype(np.int8)
        exp_sig[: max(min(120, n // 4), min(n, lb + 5))] = 0
        np.testing.assert_array_equal(s1, exp_sig)
        np.testing.assert_array_equal(exl1, (c < mid).astype(np.int8))
        np.testing.assert_array_equal(exs1, (c > mid).astype(np.int8))

    # ema_cross custom lookbacks
    for lb in (20, 60, 120):
        s1, exl1, exs1 = compute_entry_signal(fb1, "ema_cross", threshold=1.0, lookback=lb)
        s2, exl2, exs2 = compute_entry_signal(fb2, "ema_cross", threshold=1.0, lookback=lb)
        np.testing.assert_array_equal(s1[:cutoff], s2[:cutoff])
        np.testing.assert_array_equal(exl1[:cutoff], exl2[:cutoff])
        np.testing.assert_array_equal(exs1[:cutoff], exs2[:cutoff])
        assert np.all(s1[: min(n, lb + 5)] == 0)

        ef = ema(c, max(5, lb // 3))
        es = ema(c, lb)
        up, dn = _crossover(ef, es)
        exp_sig = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
        exp_sig[: max(min(120, n // 4), min(n, lb + 5))] = 0
        np.testing.assert_array_equal(s1, exp_sig)

    # zscore_mr custom & default lookbacks
    for lb in (None, 14, 40, 120):
        eff_lb = lb if lb is not None else 20
        s1, exl1, exs1 = compute_entry_signal(fb1, "zscore_mr", threshold=2.0, lookback=lb)
        s2, exl2, exs2 = compute_entry_signal(fb2, "zscore_mr", threshold=2.0, lookback=lb)
        np.testing.assert_array_equal(s1[:cutoff], s2[:cutoff])
        np.testing.assert_array_equal(exl1[:cutoff], exl2[:cutoff])
        np.testing.assert_array_equal(exs1[:cutoff], exs2[:cutoff])
        assert np.all(s1[: min(n, eff_lb + 5)] == 0)

    # compile_genome passes lookback through
    g_d55 = _base_genome({"family": "donchian_breakout", "threshold": 1.0, "lookback": 55})
    g_d_def = _base_genome({"family": "donchian_breakout", "threshold": 1.0})
    sig_55, *_ = compile_genome(g_d55, fb1)
    sig_def, *_ = compile_genome(g_d_def, fb1)
    exp_d20, _, _ = compute_entry_signal(fb1, "donchian_breakout", threshold=1.0, lookback=None)
    exp_d20_explicit, _, _ = compute_entry_signal(fb1, "donchian_breakout", threshold=1.0, lookback=20)
    np.testing.assert_array_equal(exp_d20, exp_d20_explicit)
    assert not np.array_equal(sig_55, sig_def)

    # Default ema_cross untouched when lookback is absent
    g_e_def = _base_genome({"family": "ema_cross", "threshold": 1.0})
    sig_e_def, *_ = compile_genome(g_e_def, fb1)
    up_d, dn_d = _crossover(fb1.raw["ema12"], fb1.raw["ema50"])
    exp_e_def = np.where(up_d, 1, np.where(dn_d, -1, 0)).astype(np.int8)
    exp_e_def[: min(120, n // 4)] = 0
    np.testing.assert_array_equal(sig_e_def, exp_e_def)

    # compile_genome also honors z_thresh fallback when threshold omitted on zscore_mr
    g_z_fallback = _base_genome({"family": "zscore_mr", "lookback": 20, "z_thresh": 2.0})
    g_z_explicit = _base_genome({"family": "zscore_mr", "lookback": 20, "threshold": 2.0})
    np.testing.assert_array_equal(compile_genome(g_z_fallback, fb1)[0], compile_genome(g_z_explicit, fb1)[0])


def test_pinescript_export_dynamic_lookback_and_zscore_mr():
    # Default outputs stay exact
    pine_e_def = export_to_pinescript_v5(_base_genome({"family": "ema_cross", "threshold": 1.0}))
    assert "ta.ema(close, 12)" in pine_e_def
    assert "ta.ema(close, 50)" in pine_e_def

    pine_d_def = export_to_pinescript_v5(_base_genome({"family": "donchian_breakout", "threshold": 1.0}))
    assert "ta.highest(high[1], 20)" in pine_d_def
    assert "ta.lowest(low[1], 20)" in pine_d_def

    # Custom lookback outputs
    pine_e_80 = export_to_pinescript_v5(_base_genome({"family": "ema_cross", "threshold": 1.0, "lookback": 80}))
    assert "ta.ema(close, 26)" in pine_e_80
    assert "ta.ema(close, 80)" in pine_e_80
    assert "lookahead=barmerge.lookahead_off" in pine_e_80

    pine_d_120 = export_to_pinescript_v5(_base_genome({"family": "donchian_breakout", "threshold": 1.0, "lookback": 120}))
    assert "ta.highest(high[1], 120)" in pine_d_120
    assert "ta.lowest(low[1], 120)" in pine_d_120

    # Dedicated zscore_mr block
    pine_z = export_to_pinescript_v5(_base_genome({"family": "zscore_mr", "lookback": 40, "threshold": 2.0}))
    assert pine_z.startswith("//@version=5")
    assert "muZ = ta.sma(close, 40)" in pine_z
    assert "sdZ = ta.stdev(close, 40, biased=true)" in pine_z
    assert "zVal < -2.00" in pine_z
    assert "zVal > 2.00" in pine_z
    assert "Approximation proxy" not in pine_z


def test_gpu_hit_to_genome_mapping_faithful():
    hit_z = {
        "symbol": "XAUUSD",
        "timeframe": "1H",
        "plateau_score": 0.436,
        "sig_spec": {"family": "zscore_mr", "lookback": 10, "source": "native", "z_thresh": 2.0},
        "sl_spec": {"type": "pct_close", "value": 3.0},
        "exit_params": {
            "tp_r": 2.435484,
            "be_tr": 1.0,
            "ptp_r": 0.0,
            "ptp_frac": 0.0,
            "trail": 0.0,
            "hold": 0,
            "allow_dir": 0,
            "cooldown": 2,
        },
    }
    gz = gpu_hit_to_genome(hit_z)
    ok, reason = gz.is_valid()
    assert ok, reason
    assert gz.entry_model == {"family": "zscore_mr", "threshold": 2.0, "lookback": 10}
    assert gz.stop_loss_model == {"model": "fixed_pct", "param": 3.0, "lookback": 14}
    assert gz.long_conditions["enabled"] is True
    assert gz.short_conditions["enabled"] is True
    assert gz.session_filter["session"] == "ALL_NON_ROLLOVER"
    assert gz.exit_model["be_enabled"] is True
    assert gz.exit_model["be_trigger_r"] == pytest.approx(1.0)
    assert gz.exit_model["be_offset_r"] == pytest.approx(0.05)
    assert gz.exit_model["be_on_partial"] is True
    assert gz.position_management["order_type"] == 0
    assert gz.position_management["cooldown_bars"] == 2

    # Long-only + atr_mult + partial TP + trail
    hit_l = {
        "symbol": "EURUSD",
        "timeframe": "4H",
        "plateau_score": 1.25,
        "sig_spec": {"family": "donchian_breakout", "lookback": 80, "source": "native"},
        "sl_spec": {"type": "atr_mult", "value": 2.25},
        "exit_params": {
            "tp_r": 4.0,
            "be_tr": 0.0,
            "ptp_r": 1.5,
            "ptp_frac": 0.5,
            "trail": 2.5,
            "hold": 48,
            "allow_dir": 1,
            "cooldown": 4,
        },
    }
    gl = gpu_hit_to_genome(hit_l)
    ok, reason = gl.is_valid()
    assert ok, reason
    assert gl.entry_model == {"family": "donchian_breakout", "threshold": 1.0, "lookback": 80}
    assert gl.stop_loss_model == {"model": "atr", "param": 2.25, "lookback": 14}
    assert gl.long_conditions["enabled"] is True
    assert gl.short_conditions["enabled"] is False
    assert gl.exit_model["partial_enabled"] is True
    assert gl.exit_model["partial_tp_r"] == pytest.approx(1.5)
    assert gl.exit_model["partial_tp_frac"] == pytest.approx(0.5)
    assert gl.exit_model["be_on_partial"] is True
    assert gl.exit_model["trail_enabled"] is True
    assert gl.exit_model["trail_start_r"] == pytest.approx(0.0)
    assert gl.exit_model["time_enabled"] is True
    assert gl.exit_model["max_hold_bars"] == 48

    # Short-only
    hit_s = dict(hit_l)
    hit_s["exit_params"] = dict(hit_l["exit_params"], allow_dir=-1)
    gs = gpu_hit_to_genome(hit_s)
    assert gs.long_conditions["enabled"] is False
    assert gs.short_conditions["enabled"] is True

    # Unknown SL type raises cleanly
    hit_bad = dict(hit_l)
    hit_bad["sl_spec"] = {"type": "magic_sl", "value": 1.0}
    with pytest.raises(ValueError, match="Unsupported Colab sl_spec type"):
        gpu_hit_to_genome(hit_bad)


def test_fine_exit_grid_contiguous_groups():
    presets, groups = build_fine_exit_grid()
    assert 48 <= len(presets) <= 56
    assert len(presets) == len(groups)
    # Groups must be non-decreasing (contiguous blocks)
    assert groups == sorted(groups)
    assert len(set(groups)) == 5
    for gid in range(5):
        assert groups.count(gid) >= 3
