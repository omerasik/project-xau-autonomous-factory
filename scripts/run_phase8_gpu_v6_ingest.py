"""Phase 8 — Ingest finished Colab v6 4.9MB SQLite (2.493B GPU evals, 1,027 class-balanced hits)."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase6_gpu_ingest_and_fx_sweep import (
    gpu_hit_to_genome,
    _parse_symbol_from_tag,
)
from xau_factory.data.asset_registry import ALL_SYMBOLS, ASSET_SPECS
from xau_factory.data.splits import ResearchLedger
from xau_factory.genome.schema import compute_combinatorial_space_size
from xau_factory.search.campaign_runner import CampaignCheckpoint

COLAB_V6_LOCAL_DB = ROOT / "artifacts" / "colab_v6_live_checkpoints.sqlite"
V6_CANDIDATES_DB = ROOT / "artifacts" / "phase8_gpu_v6_candidates.sqlite"
LEDGER_DB = ROOT / "artifacts" / "research_ledger.sqlite"


def main() -> None:
    t0 = time.perf_counter()
    if not COLAB_V6_LOCAL_DB.exists():
        raise FileNotFoundError(f"Missing {COLAB_V6_LOCAL_DB}")

    with sqlite3.connect(str(COLAB_V6_LOCAL_DB)) as conn:
        rows = conn.execute("SELECT tag, evals, ts, top_json FROM done_tags ORDER BY ts").fetchall()

    chunk_count = len(rows)
    total_gpu_evals = sum(int(evals) for _, evals, *_ in rows)
    round_counts: Counter[str] = Counter()
    evals_by_sym: dict[str, int] = defaultdict(int)
    raw_hits: list[dict[str, Any]] = []

    for tag, evals, _ts, top_json in rows:
        tag_s = str(tag)
        round_counts[tag_s.split("_", 1)[0]] += 1
        evals_by_sym[_parse_symbol_from_tag(tag_s)] += int(evals)
        if top_json:
            hits = json.loads(top_json)
            if isinstance(hits, list):
                raw_hits.extend(hits)

    print(f"[V6 INGEST] Chunks={chunk_count} | Rounds={dict(sorted(round_counts.items()))} | Total GPU bt={total_gpu_evals:,} | Raw hits={len(raw_hits):,}")

    # Idempotent delta logging into ResearchLedger
    ledger = ResearchLedger(LEDGER_DB)
    prev_v4 = int(ledger.cumulative_counts("project_xau_colab_gpu_v4")["exact_backtests"])
    prev_v6 = int(ledger.cumulative_counts("project_xau_colab_gpu_v6")["exact_backtests"])
    already_logged = prev_v4 + prev_v6
    delta = max(0, total_gpu_evals - already_logged)
    comb_space = compute_combinatorial_space_size()

    if delta > 0:
        ledger.record_trial_batch(
            "project_xau_colab_gpu_v6",
            "colab_gpu_v6_rounds_1_2_3_delta",
            "swing_30m_1d",
            comb_space,
            len(raw_hits),
            delta,
            0.0,
            {"chunks": chunk_count, "rounds": dict(round_counts), "total_gpu_evals": total_gpu_evals},
        )
        print(f"[LEDGER] Logged NEW GPU v6 delta: +{delta:,} (total v4+v6 logged = {already_logged + delta:,})")
    else:
        print(f"[LEDGER] Already up to date (v4+v6 logged = {already_logged:,})")

    # Convert up to 60 diverse plateaus per asset into canonical StrategyGenomes
    raw_hits.sort(key=lambda h: float(h.get("plateau_score", 0.0)), reverse=True)
    seen_div: set[tuple[str, str, str, int | None, float]] = set()
    seen_gids: set[str] = set()
    kept_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for hit in raw_hits:
        if not all(k in hit for k in ("symbol", "timeframe", "sig_spec", "sl_spec", "exit_params")):
            continue
        sym = str(hit["symbol"])
        if sym not in ASSET_SPECS or len(kept_by_sym[sym]) >= 60:
            continue
        tf = str(hit["timeframe"])
        sig_spec = hit["sig_spec"]
        fam = str(sig_spec.get("family", ""))
        lb = sig_spec.get("lookback")
        lb_int = int(lb) if lb is not None else None
        th = float(sig_spec.get("threshold", 1.0))
        div_key = (sym, tf, fam, lb_int, round(th, 4))
        if div_key in seen_div:
            continue
        try:
            g = gpu_hit_to_genome(hit)
        except Exception:
            continue
        gid = f"{sym}_{g.genome_id}"
        if gid in seen_gids:
            continue
        seen_div.add(div_key)
        seen_gids.add(gid)
        kept_by_sym[sym].append({
            "genome_id": gid,
            "symbol": sym,
            "timeframe": tf,
            "family": fam,
            "score": float(hit.get("plateau_score", 0.0)),
            "sharpe": float(hit.get("sharpe_est", 0.0)),
            "years_ge_30r": int(hit.get("years_ge_30r", 0)),
            "total_net_r": float(hit.get("net_r", 0.0)),
            "mean_annual_r": float(hit.get("mean_r_yr", 0.0)),
            "max_dd_r": float(hit.get("max_dd_r", 0.0)),
            "n_trades": int(hit.get("n_trades", 0)),
            "genome": g.canonical_dict(),
            "metrics": {
                "symbol": sym,
                "asset_class": ASSET_SPECS[sym].asset_class,
                "source": "colab_gpu_v6",
                "plateau_score": float(hit.get("plateau_score", 0.0)),
                "sharpe_est": float(hit.get("sharpe_est", 0.0)),
                "plateau_pos_frac": float(hit.get("plateau_pos_frac", 0.0)),
            },
        })

    if V6_CANDIDATES_DB.exists():
        V6_CANDIDATES_DB.unlink()
    ckpt = CampaignCheckpoint(V6_CANDIDATES_DB)
    total_saved = 0
    for sym in ALL_SYMBOLS:
        items = kept_by_sym.get(sym, [])
        ckpt.mark_done(f"gpu_v6_{sym}", "colab_gpu_v6", evals_by_sym.get(sym, 0), items)
        total_saved += len(items)
        print(f"  [V6:{sym:7s}] saved={len(items):2d}")
    print(f"[DONE] Saved {total_saved} canonical Colab v6 genomes to {V6_CANDIDATES_DB} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
