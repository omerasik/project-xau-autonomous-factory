"""Causal Alpha Discovery, Decay Hazard, Capacity Modeling, and ABM Stress Testing."""

from xau_factory.discovery.abm_adversarial import (
    adversarial_game_theory_stress_test,
    simulate_participant_abm,
)
from xau_factory.discovery.alpha_decay_capacity import (
    estimate_causal_alpha_decay,
    estimate_strategy_capacity_and_small_cap_edge,
    rolling_causal_decay_hazard,
)
from xau_factory.discovery.causal_attribution import (
    causal_double_ml_attribution,
    discover_symbolic_causal_formulas,
)

__all__ = [
    "estimate_causal_alpha_decay",
    "rolling_causal_decay_hazard",
    "estimate_strategy_capacity_and_small_cap_edge",
    "causal_double_ml_attribution",
    "discover_symbolic_causal_formulas",
    "simulate_participant_abm",
    "adversarial_game_theory_stress_test",
]
