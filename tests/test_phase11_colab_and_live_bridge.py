"""Tests for Colab FP32 GPU 43-family bridge and live PAPER_ONLY governance/regime card."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from colab.project_xau_gpu_factory import (
    COLAB_PHASE11_PARTICIPANT6_FAMILIES,
    build_colab_37_family_signals,
    build_colab_43_family_signals,
    reconstruct_signal_and_sl,
)
from scripts.run_phase6_gpu_ingest_and_fx_sweep import gpu_hit_to_genome
from xau_factory.data.timeframes import resample_from_m1
from xau_factory.features.tech_features import wilder_atr
from xau_factory.paper.live_signal_engine import build_live_governance_and_regime_card

ROOT = Path(__file__).resolve().parents[1]


def test_colab_43_family_signals_and_phase11_reconstruction_parity():
    rng = np.random.default_rng(1143)
    n = 400
    t0 = 1_451_606_400_000_000_000
    ts = t0 + np.arange(n, dtype=np.int64) * 3_600_000_000_000
    rets = rng.normal(0.0, 0.006, n)
    c = 2000.0 * np.exp(np.cumsum(rets))
    o = np.empty_like(c)
    o[0] = 2000.0
    o[1:] = c[:-1]
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.002, n)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.002, n)))
    v = rng.uniform(50.0, 800.0, n)
    bars = resample_from_m1(ts, o, h, l, c, v, "1H")
    atr32 = wilder_atr(bars.high, bars.low, bars.close, 14).astype(np.float32)

    sig37, specs37 = build_colab_37_family_signals(
        bars, lookbacks=(20,), thresholds=(1.0,), repo_dir=ROOT, min_sl_dist=0.10
    )
    sig43, specs43 = build_colab_43_family_signals(
        bars, lookbacks=(20,), thresholds=(1.0,), repo_dir=ROOT, min_sl_dist=0.10
    )
    fams37 = {sp["family"] for sp in specs37}
    fams43 = {sp["family"] for sp in specs43}
    assert len(fams37) >= 37
    assert len(fams43) >= 43
    assert set(COLAB_PHASE11_PARTICIPANT6_FAMILIES).issubset(fams43)
    assert not set(COLAB_PHASE11_PARTICIPANT6_FAMILIES).issubset(fams37)

    p11_idxs = [i for i, sp in enumerate(specs43) if sp.get("source") == "phase11_alpha"]
    assert len(p11_idxs) == 6
    for idx in p11_idxs:
        rec_sig, _ = reconstruct_signal_and_sl(
            bars.high, bars.low, bars.close, atr32, specs43[idx],
            {"type": "atr_mult", "value": 1.5}, min_sl=0.10, bars_data=bars, repo_dir=ROOT,
        )
        np.testing.assert_array_equal(rec_sig, sig43[idx])

    # Confirm gpu_hit_to_genome maps a phase11_alpha hit cleanly
    hit = {
        "symbol": "XAUUSD",
        "timeframe": "1H",
        "sig_spec": specs43[p11_idxs[0]],
        "sl_spec": {"type": "atr_mult", "value": 1.5},
        "exit_params": {"tp_r": 2.5, "be_tr": 1.0, "ptp_r": 0.0, "ptp_frac": 0.0, "trail": 0.0, "hold": 24, "allow_dir": 0, "cooldown": 1},
    }
    g = gpu_hit_to_genome(hit)
    ok, reason = g.is_valid()
    assert ok, reason
    assert g.entry_model["family"] == specs43[p11_idxs[0]]["family"]


def test_live_governance_and_regime_card_paper_only():
    rng = np.random.default_rng(7)
    n = 260
    days = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)
    ddf = pd.DataFrame(
        {
            "HEALTHY": rng.normal(0.002, 0.006, n),
            "DECAYING": np.concatenate([rng.normal(0.0025, 0.006, 150), rng.normal(-0.005, 0.008, n - 150)]),
        },
        index=dids,
    )
    card = build_live_governance_and_regime_card(ddf, macro_df_causal=None, active_sleeves=["HEALTHY", "DECAYING"])
    assert card["mode"] == "PAPER_ONLY"
    assert card["autonomous_live_mutation_allowed"] is False
    assert abs(sum(card["regime_probs"].values()) - 1.0) < 0.01
    assert card["kill_switch_status"] in ("NORMAL", "DEGRADED_DEFENSIVE", "KILL_SWITCH_ACTIVE")
    assert set(card["sleeve_decay_health"].keys()) == {"HEALTHY", "DECAYING"}
    assert card["sleeve_decay_health"]["DECAYING"]["current_decay_hazard"] > card["sleeve_decay_health"]["HEALTHY"]["current_decay_hazard"]


def test_colab_v7_notebook_and_live_summary_dsr_guard(tmp_path: Path):
    import json
    from colab.project_xau_gpu_factory import _write_colab_live_summary

    nb_path = ROOT / "colab" / "PROJECT_XAU_GPU_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 7
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "include_phase11_alphas" in joined
    assert "43" in joined
    assert "dsr_lucky_max_sharpe_18y" in joined
    assert "dsr_lucky_max_sharpe_5y" in joined

    out_path = _write_colab_live_summary(
        drive_cache=tmp_path,
        gpu_tier="A100",
        current_round=1,
        rounds_total=3,
        completed_chunks=2,
        total_evals=1_000_000,
        all_hits=[],
        sweep_profile="swing_30m_1d",
        min_sharpe_arg=None,
        elapsed_sec=12.3,
        version="v7",
        n_signal_families=43,
    )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["version"] == "v7"
    assert payload["n_signal_families"] == 43
    assert payload["dsr_lucky_max_sharpe_18y"] > 1.0
    assert payload["dsr_lucky_max_sharpe_5y"] > payload["dsr_lucky_max_sharpe_18y"]

