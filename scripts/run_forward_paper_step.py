"""CLI Runner: Executes one PAPER_ONLY forward paper trading snapshot and optionally rebuilds the dashboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.paper.forward_paper_engine import run_forward_paper_snapshot


def main() -> None:
    ap = argparse.ArgumentParser(description="Project XAU Forward Paper Trading Step (PAPER_ONLY)")
    ap.add_argument("--capital", type=float, default=100_000.0, help="Reference capital in USD (default 100000)")
    ap.add_argument("--risk-pct", type=float, default=0.01, help="Base risk fraction per trade (default 0.01)")
    ap.add_argument("--no-fetch", action="store_true", help="Skip live Binance/Yahoo tail fetch")
    ap.add_argument("--lookback-days", type=int, default=60, help="Recent closed paper trade lookback days")
    ap.add_argument("--rebuild-dashboard", action="store_true", help="Rebuild interactive HTML dashboard after snapshot")
    args = ap.parse_args()

    snap = run_forward_paper_snapshot(
        repo_root=ROOT,
        capital_usd=args.capital,
        base_risk_pct=args.risk_pct,
        fetch_live=not args.no_fetch,
        lookback_days_recent=args.lookback_days,
    )
    st = snap["portfolio_state"]
    gov = snap["governance_card"]
    print(
        f"=== PAPER_ONLY FORWARD STEP ({snap['generated_utc']}) ===\n"
        f"  Regime: {gov['dominant_regime']} | Macro: {st['macro_regime']} | Kill-Switch: {gov['kill_switch_status']}\n"
        f"  Scale: {st['portfolio_scale']}x | CompDD: {st['current_comp_dd_pct']}% | New live bars: {snap['live_bars_added']}\n"
        f"  Open Forward Positions: {st['n_open_forward_positions']} | Live Signals Now: {st['n_live_entries_now']}/{st['n_active_champions']}\n"
        f"  Recent Closed ({args.lookback_days}d): {st['n_recent_closed_trades']} trades | Net R: {st['recent_closed_total_r']:+.3f}R\n"
        f"  Saved: deliverables/paper_forward/forward_paper_state.json"
    )
    if args.rebuild_dashboard:
        from scripts.build_interactive_dashboard import build_dashboard
        out_html = build_dashboard(ROOT)
        print(f"  Rebuilt dashboard: {out_html}")


if __name__ == "__main__":
    main()
