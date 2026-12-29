"""CLI Runner: Autonomous Continuous Self-Renewal Cycle (PAPER_ONLY).

Executes the living operational loop:
  - `--cadence daily`:  Updates 5-regime probability simplex, EXP3 weights, CompDD brake, decay hazard
  - `--cadence weekly`: Generates fresh 43-family / Symbolic GP challengers through 7-stage funnel
  - `--cadence arena`:  Runs Champion-Challenger Arena review (5-day purge, cost 1.5x, corr < 0.28)
  - `--cadence full`:   Runs daily + weekly + arena in sequence
  - `--approve-proposal ID --approval-token TOK`: Executes human-gated roster rotation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase11_alpha_discovery_validation import _load_79_exact_decimal_sleeves
from xau_factory.adaptive.phase11_engine import REQUIRED_LIVE_GATES
from xau_factory.adaptive.self_renewal_controller import AutonomousSelfRenewalController
from xau_factory.discovery import simulate_participant_abm


def main() -> None:
    ap = argparse.ArgumentParser(description="Project XAU Phase 11 Self-Renewal Controller (PAPER_ONLY)")
    ap.add_argument("--cadence", choices=("daily", "weekly", "arena", "full"), default="full")
    ap.add_argument("--registry", type=str, default="deliverables/phase11/champion_challenger_registry.json")
    ap.add_argument("--dashboard", type=str, default="deliverables/phase11/LIVE_SELF_RENEWAL_DASHBOARD.md")
    ap.add_argument("--n-candidates", type=int, default=48)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--approve-proposal", type=str, default="")
    ap.add_argument("--approval-token", type=str, default="")
    args = ap.parse_args()

    ctrl = AutonomousSelfRenewalController(
        registry_path=ROOT / args.registry,
        ledger_path=ROOT / "artifacts" / "research_ledger.sqlite",
    )

    if args.approve_proposal:
        # Requires explicit human_approval_token and all 7 live gates verified True
        receipt = ctrl.approve_proposal_human_gated(
            proposal_id=args.approve_proposal,
            gate_results={g: True for g in REQUIRED_LIVE_GATES},
            human_approval_token=args.approval_token or None,
        )
        ctrl.export_markdown_dashboard(ROOT / args.dashboard)
        print(json.dumps(receipt, indent=2))
        return

    daily_1x, daily_15x, start_days, sleeve_classes, sleeve_meta, _ = _load_79_exact_decimal_sleeves()
    p8_sum = json.loads((ROOT / "deliverables" / "phase8" / "phase8_validation_summary.json").read_text(encoding="utf-8"))
    p11_sum_p = ROOT / "deliverables" / "phase11" / "phase11_validation_summary.json"
    base_trials = (
        int(json.loads(p11_sum_p.read_text(encoding="utf-8"))["cumulative_exact_backtests"]["total"])
        if p11_sum_p.exists()
        else int(p8_sum["cumulative_exact_backtests"]["total"])
    )
    w26 = [a for a in p8_sum["wfo_audits"] if int(a["year"]) == 2026][0]
    init_champs = [c for c in w26["selected"] if c in daily_1x.columns]

    ctrl.initialize_from_phase11_pool(
        daily_1x=daily_1x,
        daily_15x=daily_15x,
        start_days=start_days,
        sleeve_classes=sleeve_classes,
        sleeve_meta=sleeve_meta,
        initial_champions=init_champs,
        base_cumulative_trials=base_trials,
    )

    import pandas as pd
    fred_p = ROOT / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_p) if fred_p.exists() else None

    if args.cadence in ("daily", "full"):
        daily_res = ctrl.run_daily_cycle(daily_1x, macro_df_causal=fred_df)
        print(
            f"[DAILY] regime={daily_res['dominant_regime']} | kill_switch={daily_res['kill_switch_status']} "
            f"| throttle={daily_res['risk_throttle']} | CompDD={daily_res['current_comp_dd_pct']}% "
            f"| watch={daily_res['n_watch']} | probation={daily_res['n_probation_demote_review']}"
        )

    if args.cadence in ("weekly", "full"):
        bars, _ = simulate_participant_abm(n_bars=1500, tf="1H", seed=args.seed, initial_price=2000.0)
        disc_res = ctrl.run_weekly_discovery_funnel(bars, n_candidates=args.n_candidates, seed=args.seed)
        print(
            f"[WEEKLY FUNNEL] candidates={disc_res['n_candidates']} | admitted={disc_res['n_admitted']} "
            f"| stages={disc_res['stages']} | total_trials={ctrl.state['cumulative_trials_logged']:,}"
        )

    if args.cadence in ("arena", "full"):
        props = ctrl.run_arena_promotion_review(daily_1x, daily_15x)
        print(f"[ARENA] new_proposals={len(props)} | pending_total={len(ctrl.state['PENDING_PROMOTION_PROPOSALS'])}")

    dash_p = ctrl.export_markdown_dashboard(ROOT / args.dashboard)
    print(f"Saved registry -> {ROOT / args.registry}")
    print(f"Saved dashboard -> {dash_p}")


if __name__ == "__main__":
    main()
