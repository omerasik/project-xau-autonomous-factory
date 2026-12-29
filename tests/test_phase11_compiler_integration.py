"""Integration tests for 43-family compiler, Exact Decimal vs C parity, Pine v5 export, and legacy genome hash stability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import CostModel
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.export.pinescript import export_to_pinescript_v5
from xau_factory.features.phase11_participant_alphas import PHASE11_ALPHA_NAMES
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome, build_rich_parameter_space
from xau_factory.genome.symbolic import FEATURE_TERMINALS

ROOT = Path(__file__).resolve().parents[1]


def _make_bars_and_bank(n: int = 800, seed: int = 2026):
    rng = np.random.default_rng(seed)
    t0 = 1_451_606_400_000_000_000  # 2016-01-01 UTC
    ts = t0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000
    t = np.arange(n, dtype=np.float64)
    rets = 0.002 * np.sin(t / 40.0) + rng.normal(0.0, 0.006, n)
    for idx in (220, 460, 680):
        rets[idx] = -0.025
    for idx in (340, 560):
        rets[idx] = 0.025
    c = 2000.0 * np.exp(np.cumsum(rets))
    o = np.empty_like(c)
    o[0] = 2000.0
    o[1:] = c[:-1]
    h = np.maximum(o, c) + np.abs(rng.normal(0.0, 0.004, n)) * c
    l = np.maximum(np.minimum(o, c) - np.abs(rng.normal(0.0, 0.004, n)) * c, 1.0)
    v = rng.uniform(80.0, 1500.0, n)
    bars = resample_from_m1(ts, o, h, l, c, v, "1H")
    bank = build_feature_bank(bars, fred_df=None, hmm_train_end_idx=250, fast_intraday=True)
    return bank


def _make_genome(entry_model: dict, cfs: list[dict] | None = None) -> StrategyGenome:
    return StrategyGenome(
        entry_model=entry_model,
        math_features={},
        long_conditions={"enabled": True},
        short_conditions={"enabled": True},
        market_regime={"enabled": False},
        timeframe={"entry_tf": "1H", "regime_tf": "4H", "risk_tf": "1H"},
        session_filter={"session": "ALL_NON_ROLLOVER"},
        confirmation_filters=cfs or [],
        stop_loss_model={"model": "atr", "param": 1.5, "lookback": 14},
        take_profit_model={"enabled": True, "tp_r": 2.5},
        exit_model={
            "be_enabled": False, "be_trigger_r": 0.0, "be_offset_r": 0.0,
            "trail_enabled": False, "trail_mult": 0.0, "trail_start_r": 0.0,
            "partial_enabled": False, "partial_tp_r": 0.0, "partial_tp_frac": 0.0,
            "be_on_partial": False, "time_enabled": True, "max_hold_bars": 24,
            "use_signal_exit": True, "use_regime_exit": False,
        },
        position_management={"order_type": 0, "order_offset_atr": 0.0, "cooldown_bars": 1},
        risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": 30.0, "min_sl_dist": 0.10},
        adaptation_model={"enabled": False},
    ).finalize()


def test_schema_and_symbolic_terminals_include_phase11():
    fam_spec = next(sp for sp in build_rich_parameter_space() if sp.name == "entry_family")
    assert len(fam_spec.choices) >= 44  # 43 families + symbolic_gp (plus utility aliases)
    for fam in PHASE11_ALPHA_NAMES:
        assert fam in fam_spec.choices
    for term in (
        "vpin_toxicity_z", "kyle_lambda_z", "forced_liq_pressure",
        "algo_crowding_sync", "gamma_pin_magnet", "carry_funding_crowding",
    ):
        assert term in FEATURE_TERMINALS


def test_all_6_phase11_families_reconcile_exact_decimal_vs_c_and_pine():
    bank = _make_bars_and_bank(n=800, seed=111)
    assert "garch_vol_z" in bank.feats
    for term in (
        "vpin_toxicity_z", "kyle_lambda_z", "forced_liq_pressure",
        "algo_crowding_sync", "gamma_pin_magnet", "carry_funding_crowding",
    ):
        assert term in bank.feats

    cm = CostModel()
    for fam in PHASE11_ALPHA_NAMES:
        g = _make_genome(
            {"family": fam, "threshold": 0.75},
            cfs=[
                {"enabled": True, "kind": "low_algo_crowding", "val": 0.95},
            ],
        )
        sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
        dec = run_exact_decimal_backtest(
            bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, len(bank.bars), record_trades=False
        )
        cc = run_c_single(
            bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, len(bank.bars), record_trades=False
        )
        assert dec.n_trades == cc.n_trades, f"{fam} trade count mismatch"
        assert abs(dec.total_net_r - cc.total_net_r) < 1e-6, f"{fam} R mismatch: {dec.total_net_r} vs {cc.total_net_r}"

        pine = export_to_pinescript_v5(g)
        assert pine.startswith("//@version=5")
        assert "Approximation proxy" not in pine
        assert "lookahead=barmerge.lookahead_off" in pine

    # Test symbolic_gp using Phase 11 participant terminals + high_flow_toxicity filter
    g_sym = _make_genome(
        {
            "family": "symbolic_gp",
            "threshold": 0.25,
            "expr": {"k": "binary", "v": "sub", "l": {"k": "feat", "v": "algo_crowding_sync"}, "r": {"k": "feat", "v": "gamma_pin_magnet"}},
        },
        cfs=[{"enabled": True, "kind": "high_flow_toxicity", "val": -5.0}],
    )
    sig_s, sl_s, el_s, es_s, rg_s, pr_s = compile_genome(g_sym, bank)
    dec_s = run_exact_decimal_backtest(bank.bars, sig_s, sl_s, el_s, es_s, bank.atr14, rg_s, cm, pr_s, None, None, 0, len(bank.bars), record_trades=False)
    cc_s = run_c_single(bank.bars, sig_s, sl_s, el_s, es_s, bank.atr14, rg_s, cm, pr_s, None, None, 0, len(bank.bars), record_trades=False)
    assert dec_s.n_trades == cc_s.n_trades
    assert abs(dec_s.total_net_r - cc_s.total_net_r) < 1e-6


def test_legacy_phase8_sleeve_genome_hashes_preserved():
    sleeves_dir = ROOT / "deliverables" / "phase8" / "sleeves"
    genome_files = sorted(sleeves_dir.glob("*/genome.json"))
    assert len(genome_files) == 79
    for gf in genome_files:
        raw = json.loads(gf.read_text(encoding="utf-8"))
        saved_id = raw["genome_id"]
        g = StrategyGenome.from_dict(raw)
        assert g.compute_hash() == saved_id, f"Hash drift on {gf.parent.name}: {g.compute_hash()} != {saved_id}"
