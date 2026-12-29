"""14-component Strategy Genome Architecture & TradingView-style parameter registry.

Every strategy is represented as a mutable, JSON-serializable mathematical genome:
  Strategy = {
    entry_model, math_features, long_conditions, short_conditions,
    market_regime, timeframe, session_filter, confirmation_filters,
    stop_loss_model, take_profit_model, exit_model,
    position_management, risk_management, adaptation_model
  }
Includes canonical normalization (disabling a component zeros its dead params)
and SHA-256 identity hashing so invalid/equivalent duplicates are pruned automatically.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """TradingView-like rich parameter definition."""

    name: str
    kind: Literal["float", "int", "bool", "choice", "math_fn"]
    min_val: float | int | None = None
    max_val: float | int | None = None
    step: float | int | None = None
    choices: tuple[Any, ...] = ()
    default: Any = None
    enabled: bool = True
    mode: Literal["static", "dynamic"] = "static"
    depends_on: tuple[str, Any] | None = None


@dataclass(slots=True)
class StrategyGenome:
    """Full 14-component mutable Strategy Genome."""

    # 1. Entry model (e.g. 'ou_reversion', 'kalman_vel', 'symbolic_gp', 'donchian_breakout', ...)
    entry_model: dict[str, Any]
    # 2. Mathematical features bound to entry/filters/symbolic expressions
    math_features: dict[str, Any]
    # 3. Long condition spec
    long_conditions: dict[str, Any]
    # 4. Short condition spec
    short_conditions: dict[str, Any]
    # 5. Market regime gate (HTF or base TF)
    market_regime: dict[str, Any]
    # 6. Multi-timeframe binding: entry_tf, regime_tf, risk_tf
    timeframe: dict[str, Any]
    # 7. DST session filter
    session_filter: dict[str, Any]
    # 8. Optional confirmation filters (enabled/disabled independently)
    confirmation_filters: list[dict[str, Any]]
    # 9. Stop loss model (one of 12 independent causal models + params)
    stop_loss_model: dict[str, Any]
    # 10. Take profit model (fixed R ratio or dynamic)
    take_profit_model: dict[str, Any]
    # 11. Exit model (trailing, BE, partial TP, time, signal, regime, probability)
    exit_model: dict[str, Any]
    # 12. Position management (order type, offset, cooldown, direction)
    position_management: dict[str, Any]
    # 13. Risk management (risk_pct, leverage, max concurrent, sizing mode)
    risk_management: dict[str, Any]
    # 14. Adaptation model (static vs regime_conditional vs moe/bandit)
    adaptation_model: dict[str, Any]
    genome_id: str = ""

    def canonical_dict(self) -> dict[str, Any]:
        """Normalize disabled components so algebraically equivalent genomes hash identically."""
        d = asdict(self)
        d.pop("genome_id", None)
        # Prune disabled confirmation filters
        d["confirmation_filters"] = sorted(
            [f for f in d["confirmation_filters"] if f.get("enabled", True)],
            key=lambda x: json.dumps(x, sort_keys=True),
        )
        # Normalize disabled optional features
        if not d["market_regime"].get("enabled", True):
            d["market_regime"] = {"enabled": False}
        if not d["take_profit_model"].get("enabled", True):
            d["take_profit_model"] = {"enabled": False}
        if not d["exit_model"].get("be_enabled", False):
            d["exit_model"]["be_trigger_r"] = 0.0
            d["exit_model"]["be_offset_r"] = 0.0
        if not d["exit_model"].get("trail_enabled", False):
            d["exit_model"]["trail_mult"] = 0.0
            d["exit_model"]["trail_start_r"] = 0.0
        if not d["exit_model"].get("partial_enabled", False):
            d["exit_model"]["partial_tp_r"] = 0.0
            d["exit_model"]["partial_tp_frac"] = 0.0
            d["exit_model"]["be_on_partial"] = False
        if not d["exit_model"].get("time_enabled", False):
            d["exit_model"]["max_hold_bars"] = 0
        if not d["adaptation_model"].get("enabled", False):
            d["adaptation_model"] = {"enabled": False}
        if d["position_management"].get("order_type", 0) == 0:
            d["position_management"]["order_offset_atr"] = 0.0
        return d

    def compute_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def finalize(self) -> "StrategyGenome":
        self.genome_id = self.compute_hash()
        return self

    def is_valid(self) -> tuple[bool, str]:
        """Validate parameter constraints and eliminate degenerate/impossible configs."""
        if not self.long_conditions.get("enabled", True) and not self.short_conditions.get("enabled", True):
            return False, "BOTH_DIRECTIONS_DISABLED"
        sl_p = float(self.stop_loss_model.get("param", 0.0))
        if sl_p <= 0:
            return False, "INVALID_SL_PARAM"
        tp_on = self.take_profit_model.get("enabled", True)
        tp_r = float(self.take_profit_model.get("tp_r", 0.0)) if tp_on else 0.0
        if tp_on and tp_r < 0.25:
            return False, "TP_TOO_TINY"
        em = self.exit_model
        if em.get("partial_enabled", False):
            ptp_r = float(em.get("partial_tp_r", 0.0))
            frac = float(em.get("partial_tp_frac", 0.0))
            if frac <= 0.0 or frac >= 1.0 or ptp_r <= 0.0:
                return False, "INVALID_PARTIAL_TP"
            if tp_on and tp_r > 0 and ptp_r >= tp_r:
                return False, "PARTIAL_TP_GE_FULL_TP"
        # Check ordered lengths when present
        mf = self.math_features
        if "fast_len" in mf and "slow_len" in mf and int(mf["fast_len"]) >= int(mf["slow_len"]):
            return False, "FAST_GE_SLOW"
        # Require at least one exit mechanism
        has_any_exit = (
            (tp_on and tp_r > 0)
            or em.get("trail_enabled", False)
            or em.get("time_enabled", False)
            or em.get("use_signal_exit", False)
            or em.get("use_regime_exit", False)
        )
        if not has_any_exit:
            return False, "NO_EXIT_MECHANISM"
        return True, "OK"

    def to_json(self) -> str:
        if not self.genome_id:
            self.finalize()
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategyGenome":
        g = cls(**d)
        if not g.genome_id:
            g.finalize()
        return g


def build_rich_parameter_space() -> list[ParamSpec]:
    """Declarative TradingView-style parameter registry (30+ configurable knobs)."""
    return [
        ParamSpec("entry_family", "choice", choices=(
            # Base 25 + utility families
            "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
            "fft_cycle", "hurst_breakout", "fpt_drift", "entropy_breakout",
            "wasserstein_shift", "path_sig_momentum", "stat_arb_real_yield",
            "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
            "donchian_breakout", "donchian_40", "zscore_mr", "bb_reversion",
            "ichimoku_trend", "psar_trend", "stoch_rev", "pivot_bounce",
            "engulfing_confirm", "rsi_divergence",
            # Phase 3/4 causal regime alphas (6)
            "volatility_squeeze_breakout", "post_shock_fade", "multi_horizon_hurst_switch",
            "liquidity_sweep_reversal", "asymmetric_skew_trend", "vol_adjusted_carry_momentum",
            # Phase 5 macro-crisis & short-balanced alphas (6)
            "macro_rate_trend_breakout", "vix_expansion_crisis_trend",
            "short_bias_breakdown_momentum", "dual_timeframe_macro_pullback",
            "volatility_regime_mean_reversion", "cross_horizon_tsmom_volscale",
            # Phase 11 participant-behavior & microstructure alphas (6)
            "forced_liquidation_cascade_reversal", "dealer_gamma_pin_exhaustion",
            "crowded_algo_herding_contrarian", "flow_toxicity_vpin_absorption",
            "session_fix_rebalance_flow", "funding_carry_squeeze_asymmetry",
            # Autonomous symbolic GP
            "symbolic_gp",
        )),
        ParamSpec("entry_tf", "choice", choices=("5m", "15m", "30m", "1H", "2H", "4H", "1D")),
        ParamSpec("regime_tf", "choice", choices=("1H", "2H", "4H", "1D")),
        ParamSpec("risk_tf", "choice", choices=("15m", "1H", "4H", "1D")),
        ParamSpec("fast_len", "int", 5, 50, 5, default=12),
        ParamSpec("slow_len", "int", 20, 200, 10, default=48),
        ParamSpec("threshold", "float", 0.3, 3.0, 0.1, default=1.2),
        ParamSpec("session", "choice", choices=(
            "ALL_NON_ROLLOVER", "LONDON", "NY", "LONDON_NY_OVERLAP",
            "ASIA", "ASIA_LONDON_OVERLAP", "LONDON_OPEN_2H", "NY_OPEN_2H",
            "LIQUID_LONDON_NY", "MIDWEEK_ONLY", "NO_FRIDAY_LATE", "DYNAMIC_VOL_ACTIVE",
        )),
        ParamSpec("regime_filter_on", "bool", default=False),
        ParamSpec("allowed_regime", "choice", choices=("TREND", "MEAN_REVERSION", "LOW_VOL", "HIGH_VOL", "BREAKOUT", "NON_SHOCK"), depends_on=("regime_filter_on", True)),
        ParamSpec("confirm_adx_on", "bool", default=False),
        ParamSpec("confirm_adx_min", "float", 15.0, 35.0, 5.0, default=20.0, depends_on=("confirm_adx_on", True)),
        ParamSpec("confirm_entropy_on", "bool", default=False),
        ParamSpec("confirm_entropy_max", "float", 0.70, 0.98, 0.04, default=0.90, depends_on=("confirm_entropy_on", True)),
        ParamSpec("confirm_hurst_on", "bool", default=False),
        ParamSpec("confirm_hurst_mode", "choice", choices=("gt_0.52", "lt_0.48"), depends_on=("confirm_hurst_on", True)),
        ParamSpec("confirm_bocpd_on", "bool", default=False),
        ParamSpec("confirm_macro_dxy_on", "bool", default=False),
        ParamSpec("confirm_htf_trend_on", "bool", default=False),
        ParamSpec("sl_model", "choice", choices=(
            "fixed_pct", "fixed_usd", "atr", "volatility_gk", "donchian_hh_ll",
            "market_structure", "statistical_quantile", "probability_cf",
            "liquidity_sweep", "fractal_williams", "regime_atr", "dynamic_kalman_wavelet",
        )),
        ParamSpec("sl_param", "float", 0.4, 5.0, 0.2, default=1.5),
        ParamSpec("tp_enabled", "bool", default=True),
        ParamSpec("tp_r", "float", 0.5, 10.0, 0.1, default=2.5, depends_on=("tp_enabled", True)),
        ParamSpec("be_enabled", "bool", default=False),
        ParamSpec("be_trigger_r", "float", 0.75, 2.5, 0.25, default=1.25, depends_on=("be_enabled", True)),
        ParamSpec("trail_enabled", "bool", default=False),
        ParamSpec("trail_mult", "float", 1.0, 4.5, 0.25, default=2.5, depends_on=("trail_enabled", True)),
        ParamSpec("partial_enabled", "bool", default=False),
        ParamSpec("partial_tp_r", "float", 0.8, 2.5, 0.2, default=1.2, depends_on=("partial_enabled", True)),
        ParamSpec("partial_tp_frac", "float", 0.25, 0.75, 0.25, default=0.5, depends_on=("partial_enabled", True)),
        ParamSpec("time_enabled", "bool", default=False),
        ParamSpec("max_hold_bars", "int", 8, 96, 8, default=32, depends_on=("time_enabled", True)),
        ParamSpec("use_signal_exit", "bool", default=False),
        ParamSpec("use_regime_exit", "bool", default=False),
        ParamSpec("order_type", "choice", choices=(0, 1, 2), default=0),
        ParamSpec("order_offset_atr", "float", 0.1, 0.6, 0.1, default=0.25),
        ParamSpec("cooldown_bars", "int", 0, 16, 2, default=2),
        ParamSpec("allow_long", "bool", default=True),
        ParamSpec("allow_short", "bool", default=True),
        ParamSpec("math_combine_fn", "math_fn", choices=("tanh_sum", "product_sign", "z_diff", "ratio_gate")),
    ]


def compute_combinatorial_space_size(specs: list[ParamSpec] | None = None) -> int:
    """Estimate exact discrete combinatorial parameter space size across the genome schema."""
    if specs is None:
        specs = build_rich_parameter_space()
    size = 1
    for sp in specs:
        if sp.kind == "bool":
            k = 2
        elif sp.kind in ("choice", "math_fn"):
            k = max(1, len(sp.choices))
        elif sp.kind in ("int", "float"):
            assert sp.min_val is not None and sp.max_val is not None and sp.step is not None
            k = max(1, int(round((sp.max_val - sp.min_val) / sp.step)) + 1)
        else:
            k = 1
        size *= k
    return size
