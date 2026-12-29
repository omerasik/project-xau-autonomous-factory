"""Unit tests for AutonomousSelfRenewalController (4-state lifecycle, 7-stage funnel, human-gated promotion)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xau_factory.adaptive.phase11_engine import REQUIRED_LIVE_GATES
from xau_factory.adaptive.self_renewal_controller import AutonomousSelfRenewalController
from xau_factory.discovery import simulate_participant_abm


def test_self_renewal_full_lifecycle_and_human_gate(tmp_path: Path):
    reg_p = tmp_path / "registry.json"
    led_p = tmp_path / "ledger.sqlite"
    dash_p = tmp_path / "dashboard.md"

    rng = np.random.default_rng(123)
    n_days = 420
    days = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    dids = (days.as_unit("ns").asi8 // 86_400_000_000_000).astype(np.int64)

    # Decaying Champion vs Healthy Champion vs Rising Uncorrelated Challenger
    champ_decay = np.concatenate([rng.normal(0.0025, 0.005, 250), rng.normal(-0.006, 0.007, n_days - 250)])
    champ_ok = rng.normal(0.0020, 0.006, n_days)
    chall_rise = rng.normal(0.0030, 0.005, n_days)
    daily_1x = pd.DataFrame(
        {"CHAMP_DECAY": champ_decay, "CHAMP_OK": champ_ok, "CHALL_RISE": chall_rise},
        index=dids,
    )
    daily_15x = daily_1x - 0.0002
    starts = {c: int(dids[0]) for c in daily_1x.columns}
    s_cls = {"CHAMP_DECAY": "FX_Major", "CHAMP_OK": "Metals", "CHALL_RISE": "Energy"}
    meta = {
        "CHAMP_DECAY": {"symbol": "EURUSD", "timeframe": "4H", "family": "ema_cross"},
        "CHAMP_OK": {"symbol": "XAUUSD", "timeframe": "1D", "family": "psar_trend"},
        "CHALL_RISE": {"symbol": "BCOUSD", "timeframe": "4H", "family": "forced_liquidation_cascade_reversal"},
    }

    ctrl = AutonomousSelfRenewalController(registry_path=reg_p, ledger_path=led_p)
    ctrl.initialize_from_phase11_pool(
        daily_1x, daily_15x, starts, s_cls, meta,
        initial_champions=["CHAMP_DECAY", "CHAMP_OK"],
        base_cumulative_trials=1000,
    )
    assert set(ctrl.state["ACTIVE_CHAMPIONS"].keys()) == {"CHAMP_DECAY", "CHAMP_OK"}
    assert "CHALL_RISE" in ctrl.state["SHADOW_CHALLENGERS"]
    assert ctrl.state["allow_autonomous_live_code_mutation"] is False

    # Daily cycle updates 5-regime simplex, EXP3 weights, and flags decaying champion
    daily_res = ctrl.run_daily_cycle(daily_1x)
    assert abs(sum(daily_res["regime_probs"].values()) - 1.0) < 0.01
    assert ctrl.state["ACTIVE_CHAMPIONS"]["CHAMP_DECAY"]["decay_hazard"] > ctrl.state["ACTIVE_CHAMPIONS"]["CHAMP_OK"]["decay_hazard"]

    # Weekly 7-stage discovery funnel logs ALL trials (even rejected ones!)
    bars, _ = simulate_participant_abm(n_bars=700, tf="1H", seed=42, initial_price=2000.0)
    disc = ctrl.run_weekly_discovery_funnel(bars, n_candidates=16, seed=7)
    assert disc["stages"]["1_generated"] == 16
    assert ctrl.state["cumulative_trials_logged"] == 1016

    # Arena creates a promotion proposal pairing CHAMP_DECAY -> CHALL_RISE
    props = ctrl.run_arena_promotion_review(daily_1x, daily_15x)
    assert len(props) >= 1
    prop_id = props[0]["proposal_id"]
    assert props[0]["demoted_champion"] == "CHAMP_DECAY"
    assert props[0]["promoted_challenger"] == "CHALL_RISE"

    all_gates_ok = {g: True for g in REQUIRED_LIVE_GATES}
    # Without token -> MUST raise PermissionError and leave roster untouched!
    with pytest.raises(PermissionError):
        ctrl.approve_proposal_human_gated(prop_id, all_gates_ok, human_approval_token=None)
    assert "CHAMP_DECAY" in ctrl.state["ACTIVE_CHAMPIONS"]

    # Missing gate -> MUST raise PermissionError!
    bad_gates = dict(all_gates_ok)
    bad_gates["cost_1_5x_positive"] = False
    with pytest.raises(PermissionError):
        ctrl.approve_proposal_human_gated(prop_id, bad_gates, human_approval_token="OWNER-SIGN-2026")

    # Valid token + all 7 gates -> promotes CHALL_RISE and archives CHAMP_DECAY (never deleted!)
    receipt = ctrl.approve_proposal_human_gated(prop_id, all_gates_ok, human_approval_token="OWNER-SIGN-2026")
    assert receipt["status"] == "APPROVED_FOR_CONTROLLED_LIVE_TRANSITION"
    assert "CHALL_RISE" in ctrl.state["ACTIVE_CHAMPIONS"]
    assert "CHAMP_DECAY" not in ctrl.state["ACTIVE_CHAMPIONS"]
    assert any(r["sleeve_id"] == "CHAMP_DECAY" for r in ctrl.state["RETIRED_ARCHIVE"])

    # Persistence reload check + markdown dashboard
    ctrl2 = AutonomousSelfRenewalController(registry_path=reg_p)
    assert "CHALL_RISE" in ctrl2.state["ACTIVE_CHAMPIONS"]
    assert ctrl2.state["cumulative_trials_logged"] == 1016
    ctrl2.export_markdown_dashboard(dash_p)
    assert dash_p.exists() and "LIVE" not in "" and "CHALL_RISE" in dash_p.read_text(encoding="utf-8")
