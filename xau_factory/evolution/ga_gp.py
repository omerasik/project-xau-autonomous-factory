"""Genetic Algorithm (component crossover/mutation) + Genetic Programming (symbolic regression AST evolution)."""

from __future__ import annotations

import copy
import random
from typing import Any

from xau_factory.genome.schema import StrategyGenome
from xau_factory.genome.symbolic import ExprNode, crossover_expr, mutate_expr, random_expr
from xau_factory.search.screening_audit import random_genome

ALL_SL_MODELS = (
    "fixed_pct", "fixed_usd", "atr", "volatility_gk", "donchian_hh_ll",
    "market_structure", "statistical_quantile", "probability_cf",
    "liquidity_sweep", "fractal_williams", "regime_atr", "dynamic_kalman_wavelet",
)
ALL_SESSIONS = (
    "ALL_NON_ROLLOVER", "LONDON", "NY", "LONDON_NY_OVERLAP",
    "ASIA", "ASIA_LONDON_OVERLAP", "LONDON_OPEN_2H", "NY_OPEN_2H",
    "LIQUID_LONDON_NY", "MIDWEEK_ONLY", "NO_FRIDAY_LATE", "DYNAMIC_VOL_ACTIVE",
)
ALL_REGIMES = ("TREND", "MEAN_REVERSION", "LOW_VOL", "HIGH_VOL", "BREAKOUT", "NON_SHOCK")


def random_symbolic_genome(rng: random.Random, tf: str, htf_choices: list[str]) -> StrategyGenome:
    """Create a brand-new StrategyGenome driven by a randomly generated symbolic math formula."""
    g = random_genome(rng, tf, htf_choices)
    expr = random_expr(rng, max_depth=3)
    g.entry_model = {
        "family": "symbolic_gp",
        "threshold": round(rng.uniform(0.25, 1.5), 2),
        "expr": expr.to_dict(),
        "formula": expr.to_formula(),
    }
    return g.finalize()


def crossover_genomes(a: StrategyGenome, b: StrategyGenome, rng: random.Random) -> StrategyGenome:
    """Component-level uniform crossover + symbolic AST subtree crossover when both are symbolic."""
    da = copy.deepcopy(a.canonical_dict())
    db = copy.deepcopy(b.canonical_dict())
    child: dict[str, Any] = {}
    for k in da:
        if k == "entry_model" and da[k].get("family") == "symbolic_gp" and db[k].get("family") == "symbolic_gp":
            ea = ExprNode.from_dict(da[k]["expr"])
            eb = ExprNode.from_dict(db[k]["expr"])
            ec = crossover_expr(ea, eb, rng, max_depth=4)
            child[k] = {
                "family": "symbolic_gp",
                "threshold": round(0.5 * (float(da[k]["threshold"]) + float(db[k]["threshold"])), 2),
                "expr": ec.to_dict(),
                "formula": ec.to_formula(),
            }
        elif k == "confirmation_filters":
            merged = list(da[k]) + list(db[k])
            rng.shuffle(merged)
            # Keep unique kinds up to 3 filters
            seen: set[str] = set()
            picked = []
            for f in merged:
                kd = f.get("kind", "")
                if kd not in seen and rng.random() < 0.65:
                    seen.add(kd)
                    picked.append(f)
                if len(picked) >= 3:
                    break
            child[k] = picked
        else:
            child[k] = da[k] if rng.random() < 0.5 else db[k]

    g = StrategyGenome.from_dict(child)
    ok, _ = g.is_valid()
    if not ok:
        g.take_profit_model = {"enabled": True, "tp_r": 2.5}
        g.exit_model["partial_enabled"] = False
        g.long_conditions["enabled"] = True
    return g.finalize()


def mutate_genome(
    src: StrategyGenome,
    rng: random.Random,
    tf_choices: list[str],
    htf_choices: list[str],
) -> StrategyGenome:
    """Mutate structure, formulas, sessions, filters, SL/TP models, and parameters."""
    d = copy.deepcopy(src.canonical_dict())
    n_muts = rng.choice([1, 1, 2, 2, 3])
    for _ in range(n_muts):
        op = rng.choice([
            "entry_thresh", "symbolic_mut", "timeframe", "session",
            "regime", "confirm", "sl_model", "sl_param", "tp", "exit", "direction", "cooldown",
        ])
        if op == "entry_thresh":
            d["entry_model"]["threshold"] = round(
                min(2.8, max(0.2, float(d["entry_model"].get("threshold", 1.0)) + rng.gauss(0.0, 0.25))), 2
            )
        elif op == "symbolic_mut":
            if d["entry_model"].get("family") == "symbolic_gp" and "expr" in d["entry_model"]:
                en = mutate_expr(ExprNode.from_dict(d["entry_model"]["expr"]), rng, max_depth=4)
                d["entry_model"]["expr"] = en.to_dict()
                d["entry_model"]["formula"] = en.to_formula()
            elif rng.random() < 0.25:
                en = random_expr(rng, max_depth=3)
                d["entry_model"] = {
                    "family": "symbolic_gp",
                    "threshold": round(rng.uniform(0.3, 1.3), 2),
                    "expr": en.to_dict(),
                    "formula": en.to_formula(),
                }
        elif op == "timeframe":
            d["timeframe"]["entry_tf"] = rng.choice(tf_choices)
            d["timeframe"]["regime_tf"] = rng.choice(htf_choices)
        elif op == "session":
            d["session_filter"]["session"] = rng.choice(ALL_SESSIONS)
        elif op == "regime":
            en = rng.random() < 0.45
            d["market_regime"] = {"enabled": en, "allowed": rng.choice(ALL_REGIMES)}
        elif op == "confirm":
            cfs = list(d["confirmation_filters"])
            if cfs and rng.random() < 0.5:
                cfs.pop(rng.randrange(len(cfs)))
            else:
                new_f = rng.choice([
                    {"enabled": True, "kind": "adx_min", "val": rng.choice([15, 20, 25, 30])},
                    {"enabled": True, "kind": "entropy_max", "val": rng.choice([0.82, 0.88, 0.94])},
                    {"enabled": True, "kind": "hurst_gt", "val": rng.choice([0.50, 0.53])},
                    {"enabled": True, "kind": "hurst_lt", "val": rng.choice([0.46, 0.50])},
                    {"enabled": True, "kind": "bocpd_stable", "val": rng.choice([0.25, 0.35])},
                    {"enabled": True, "kind": "htf_trend_align", "tf": rng.choice(htf_choices)},
                    {"enabled": True, "kind": "macro_dxy_align"},
                    {"enabled": True, "kind": "low_jump", "val": 0.40},
                ])
                if not any(f.get("kind") == new_f["kind"] for f in cfs):
                    cfs.append(new_f)
            d["confirmation_filters"] = cfs[:3]
        elif op == "sl_model":
            m = rng.choice(ALL_SL_MODELS)
            if m == "fixed_pct":
                p = round(rng.uniform(0.25, 1.5), 2)
            elif m == "fixed_usd":
                p = round(rng.uniform(4.0, 25.0), 1)
            elif m == "statistical_quantile":
                p = round(rng.uniform(0.65, 0.95), 2)
            else:
                p = round(rng.uniform(0.7, 3.5), 2)
            d["stop_loss_model"] = {"model": m, "param": p, "lookback": rng.choice([14, 20])}
        elif op == "sl_param":
            m = d["stop_loss_model"]["model"]
            cur = float(d["stop_loss_model"]["param"])
            if m == "statistical_quantile":
                d["stop_loss_model"]["param"] = round(min(0.98, max(0.55, cur + rng.gauss(0.0, 0.05))), 2)
            elif m == "fixed_usd":
                d["stop_loss_model"]["param"] = round(min(60.0, max(2.0, cur * rng.uniform(0.8, 1.25))), 1)
            else:
                d["stop_loss_model"]["param"] = round(min(6.0, max(0.25, cur * rng.uniform(0.8, 1.25))), 2)
        elif op == "tp":
            if rng.random() < 0.85:
                cur_tp = float(d["take_profit_model"].get("tp_r", 2.5))
                if cur_tp <= 0:
                    cur_tp = 2.5
                new_tp = round(min(10.0, max(0.5, cur_tp + rng.gauss(0.0, 0.6))), 2)
                d["take_profit_model"] = {"enabled": True, "tp_r": new_tp}
            else:
                d["take_profit_model"] = {"enabled": False, "tp_r": 0.0}
        elif op == "exit":
            em = d["exit_model"]
            field = rng.choice(["be_enabled", "trail_enabled", "partial_enabled", "time_enabled", "use_signal_exit", "use_regime_exit"])
            em[field] = not bool(em.get(field, False))
            if em.get("be_enabled"):
                em["be_trigger_r"] = round(rng.uniform(0.8, 2.0), 2)
                em["be_offset_r"] = 0.05
            if em.get("trail_enabled"):
                em["trail_mult"] = round(rng.uniform(1.5, 4.0), 2)
                em["trail_start_r"] = rng.choice([0.0, 0.5, 1.0])
            if em.get("partial_enabled"):
                tp_cur = float(d["take_profit_model"].get("tp_r", 0.0)) if d["take_profit_model"].get("enabled", True) else 0.0
                hi = min(2.5, tp_cur - 0.3) if tp_cur > 1.0 else 2.0
                if hi >= 0.6:
                    em["partial_tp_r"] = round(rng.uniform(0.6, hi), 2)
                    em["partial_tp_frac"] = rng.choice([0.3, 0.5])
                    em["be_on_partial"] = True
                else:
                    em["partial_enabled"] = False
            if em.get("time_enabled"):
                em["max_hold_bars"] = rng.choice([12, 24, 36, 48, 72])
        elif op == "direction":
            choice = rng.choice([(True, True), (True, False), (False, True)])
            d["long_conditions"]["enabled"] = choice[0]
            d["short_conditions"]["enabled"] = choice[1]
        elif op == "cooldown":
            d["position_management"]["cooldown_bars"] = rng.choice([0, 1, 2, 4, 8])

    g = StrategyGenome.from_dict(d)
    ok, _ = g.is_valid()
    if not ok:
        g.take_profit_model = {"enabled": True, "tp_r": 2.5}
        g.exit_model["partial_enabled"] = False
        g.long_conditions["enabled"] = True
    return g.finalize()
