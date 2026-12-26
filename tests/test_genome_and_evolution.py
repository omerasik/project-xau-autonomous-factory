"""Tests for StrategyGenome canonical dedup, pruning, symbolic AST, NSGA-II, MAP-Elites, and checkpoint/resume."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from xau_factory.evolution.ga_gp import crossover_genomes, mutate_genome, random_symbolic_genome
from xau_factory.evolution.map_elites import MapElitesArchive
from xau_factory.evolution.nsga2 import CandidateScore, nsga2_select
from xau_factory.genome.schema import compute_combinatorial_space_size
from xau_factory.genome.symbolic import ExprNode, eval_expr, random_expr
from xau_factory.search.campaign_runner import CampaignCheckpoint
from xau_factory.search.screening_audit import random_genome


def test_canonical_hash_prunes_disabled_component_equivalents():
    rng = random.Random(10)
    g1 = random_genome(rng, "15m")
    g1.exit_model["be_enabled"] = False
    g1.exit_model["be_trigger_r"] = 1.0
    g1.exit_model["trail_enabled"] = False
    g1.exit_model["trail_mult"] = 2.0

    import copy
    g2 = copy.deepcopy(g1)
    g2.exit_model["be_trigger_r"] = 3.5   # dead parameter while be_enabled=False!
    g2.exit_model["trail_mult"] = 9.9     # dead parameter while trail_enabled=False!
    assert g1.compute_hash() == g2.compute_hash()

    # Enabling BE changes hash
    g2.exit_model["be_enabled"] = True
    assert g1.compute_hash() != g2.compute_hash()


def test_combinatorial_space_size_is_billions_plus():
    space = compute_combinatorial_space_size()
    assert space > 1_000_000_000, f"Expected billion-scale parameter space, got {space}"


def test_symbolic_ast_roundtrip_and_causality():
    rng = random.Random(42)
    expr = random_expr(rng, max_depth=3)
    d = expr.to_dict()
    rebuilt = ExprNode.from_dict(d)
    assert rebuilt.to_formula() == expr.to_formula()

    n = 200
    feats1 = {"ou_z": np.linspace(-2, 2, n), "hurst": np.full(n, 0.55), "kalman_vel_z": np.sin(np.arange(n) * 0.1)}
    feats2 = {k: v.copy() for k, v in feats1.items()}
    for k in feats2:
        feats2[k][150:] *= 5.0
    y1 = eval_expr(expr, feats1, n)
    y2 = eval_expr(expr, feats2, n)
    np.testing.assert_allclose(y1[:150], y2[:150], rtol=0, atol=1e-12)


def test_ga_gp_operators_and_checkpoint_resume(tmp_path: Path):
    rng = random.Random(7)
    a = random_symbolic_genome(rng, "1H", ["4H", "1D"])
    b = random_symbolic_genome(rng, "1H", ["4H", "1D"])
    child = crossover_genomes(a, b, rng)
    mut = mutate_genome(child, rng, ["15m", "1H", "4H"], ["4H", "1D"])
    assert child.is_valid()[0]
    assert mut.is_valid()[0]

    # NSGA-II
    pop = [
        CandidateScore("a", (40.0, 2.5, -10.0, 0.8, 0.9), {}),
        CandidateScore("b", (10.0, 0.5, -20.0, 0.4, 0.4), {}),
        CandidateScore("c", (25.0, 3.0, -5.0, 0.9, 0.95), {}),
    ]
    sel = nsga2_select(pop, 2)
    ids = {s.genome_id for s in sel}
    assert "a" in ids and "c" in ids

    # MAP-Elites
    me = MapElitesArchive()
    assert me.try_insert("1H", "kalman_trend", 50.0, 1.2, {}, {})
    assert not me.try_insert("1H", "kalman_trend", 55.0, 0.8, {}, {})
    assert me.try_insert("1H", "kalman_trend", 55.0, 2.0, {}, {})
    assert len(me.cells) == 1

    # Checkpoint
    cp = CampaignCheckpoint(tmp_path / "cp.sqlite")
    assert not cp.is_done("c1")
    cp.mark_done("c1", "phase_a", 1000, [{
        "genome_id": a.genome_id, "timeframe": "1H", "family": "symbolic_gp",
        "score": 1.5, "total_net_r": 120.0, "mean_annual_r": 12.0, "sharpe": 1.1,
        "max_dd_r": 8.0, "years_ge_30r": 2, "n_trades": 300,
        "genome": a.canonical_dict(), "metrics": {},
    }])
    assert cp.is_done("c1")
    assert cp.total_evals() == 1000
    assert len(cp.top_candidates(10)) == 1
