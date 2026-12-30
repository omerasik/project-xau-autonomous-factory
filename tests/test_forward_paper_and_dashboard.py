"""Tests for PAPER_ONLY forward paper trading engine, GVZ/VRP virgin summary, and interactive dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xau_factory.paper.forward_paper_engine import run_forward_paper_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_forward_paper_blocks_live_mode():
    with pytest.raises(RuntimeError, match="LIVE_TRADING_BLOCKED"):
        run_forward_paper_snapshot(ROOT, fetch_live=False, live=True)


def test_forward_paper_snapshot_offline_schema():
    snap_path = ROOT / "deliverables" / "paper_forward" / "forward_paper_state.json"
    if not snap_path.exists():
        snap = run_forward_paper_snapshot(ROOT, capital_usd=100_000.0, fetch_live=False, lookback_days_recent=60)
    else:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))

    assert snap["mode"] == "PAPER_ONLY"
    assert snap["allow_live_orders"] is False
    assert snap["autonomous_live_mutation_allowed"] is False
    assert "portfolio_state" in snap
    assert "governance_card" in snap
    assert isinstance(snap["open_positions"], list)
    assert isinstance(snap["recent_closed_trades"], list)
    assert isinstance(snap["signal_cards"], list)


def test_dashboard_html_valid_and_theme_compliant():
    html_path = ROOT / "deliverables" / "dashboard" / "adaptive_alpha_dashboard.html"
    assert html_path.exists(), "Run scripts/build_interactive_dashboard.py first"
    html = html_path.read_text(encoding="utf-8")
    assert "https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js" in html
    assert "PAPER_ONLY" in html
    assert "tab-overview" in html
    assert "tab-forward" in html
    assert "tab-trades" in html
    assert "tab-dynamic" in html
    assert "tab-montecarlo" in html
    assert "themechange" in html
    assert "spotlight-grid" in html
    assert "lb-sort" in html
    assert ":root {" not in html
    assert "const D = " in html
    # Ensure embedded JSON parses cleanly
    marker = "const D = "
    start = html.index(marker) + len(marker)
    end = html.index(";\n\n    const fmtUSD", start)
    payload = json.loads(html[start:end])
    assert payload["mode"] == "PAPER_ONLY"
    assert "equity" in payload and "dates" in payload["equity"]
    assert "mc_pools" in payload and "oos_2024_2026" in payload["mc_pools"]
    assert payload["leaderboard"] and all(r.get("fam") for r in payload["leaderboard"])


def test_phase13_vol_intel_virgin_summary_exists():
    p = ROOT / "deliverables" / "phase13" / "vol_intel_virgin_summary.json"
    assert p.exists(), "Run scripts/run_phase13_vol_intel_virgin_and_paper.py first"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["mode"] == "PAPER_ONLY"
    assert data["autonomous_live_mutation_allowed"] is False
    assert len(data["families"]) == 4
