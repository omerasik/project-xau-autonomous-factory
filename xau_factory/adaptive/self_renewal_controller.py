"""Stateful Continuous Self-Renewal Controller (Champion–Challenger Lifecycle).

Implements the living operational loop connecting:
  1. `ACTIVE_CHAMPIONS`: Currently active uncorrelated portfolio sleeves with live
     EXP3 weights, 5-regime affinities, decay hazard, and health states.
  2. `SHADOW_CHALLENGERS`: Reserve reconciled sleeves + newly discovered 43-family /
     Symbolic GP candidates tracked in PAPER_ONLY shadow mode.
  3. `PENDING_PROMOTION_PROPOSALS`: Audited SHA-256 `PromotionProposal` records
     awaiting explicit human approval + all 7 independent live gates.
  4. `RETIRED_ARCHIVE`: Demoted former Champions — NEVER deleted, preserving exact
     cumulative trial history (`N_trials`) for Deflated Sharpe Ratio honesty.

Strictly `PAPER_ONLY`: `allow_autonomous_live_code_mutation` is permanently `False`.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase11_engine import (
    CADENCE_OPERATING_MODEL,
    ChampionChallengerGovernance,
    PromotionProposal,
    _max_abs_corr_against_retained,
    _sharpe_from_slice,
)
from xau_factory.adaptive.probabilistic_regimes import (
    PROB_REGIME_NAMES,
    compute_daily_portfolio_regime_simplex,
    regime_family_affinity_matrix,
)
from xau_factory.backtest.exact_engine import run_exact_decimal_backtest
from xau_factory.backtest.models import CostModel
from xau_factory.backtest.native_engine import run_c_single
from xau_factory.data.splits import ResearchLedger
from xau_factory.data.timeframes import BarData
from xau_factory.discovery import (
    adversarial_game_theory_stress_test,
    estimate_causal_alpha_decay,
    rolling_causal_decay_hazard,
)
from xau_factory.features.phase11_participant_alphas import PHASE11_ALPHA_NAMES
from xau_factory.features.phase3_alphas import PHASE3_ALPHA_NAMES
from xau_factory.features.phase5_alphas import PHASE5_ALPHA_NAMES
from xau_factory.genome.compiler import build_feature_bank, compile_genome
from xau_factory.genome.schema import StrategyGenome
from xau_factory.genome.symbolic import FEATURE_TERMINALS, random_expr

_BASE_25_FAMILIES: tuple[str, ...] = (
    "ou_reversion", "kalman_trend", "kalman_innov_rev", "wavelet_momentum",
    "fft_cycle", "hurst_breakout", "fpt_drift", "entropy_breakout",
    "wasserstein_shift", "path_sig_momentum", "stat_arb_real_yield",
    "stat_arb_dxy", "micro_clv_rev", "ema_cross", "macd_mom", "rsi_reversion",
    "donchian_breakout", "bb_reversion", "ichimoku_trend", "psar_trend",
    "stoch_rev", "pivot_bounce", "engulfing_confirm", "rsi_divergence", "zscore_mr",
)

ALL_43_FAMILIES: tuple[str, ...] = (
    _BASE_25_FAMILIES + PHASE3_ALPHA_NAMES + PHASE5_ALPHA_NAMES + PHASE11_ALPHA_NAMES
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _infer_archetype(family: str) -> str:
    f = family.lower()
    if any(k in f for k in ("liq", "vpin", "herding", "gamma_pin", "fix_rebalance", "carry_squeeze")):
        return "participant_flow"
    if any(k in f for k in ("vix", "crisis", "post_shock")):
        return "volatility_crisis"
    if any(k in f for k in ("stat_arb", "dxy", "yield")):
        return "stat_arb"
    if any(k in f for k in ("reversion", "mr", "bounce", "stoch", "clv", "divergence")):
        return "mean_reversion"
    if any(k in f for k in ("breakout", "donchian", "squeeze", "sweep")):
        return "breakout"
    if any(k in f for k in ("mom", "tsmom", "carry", "skew", "symbolic")):
        return "momentum"
    return "trend"


class AutonomousSelfRenewalController:
    """Persistent PAPER_ONLY lifecycle manager for Champion–Challenger self-renewal."""

    def __init__(
        self,
        registry_path: Path,
        ledger_path: Path | None = None,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.ledger = ResearchLedger(Path(ledger_path)) if ledger_path is not None else None
        self.governance = ChampionChallengerGovernance()
        self.state: dict[str, Any] = self._load_or_default()

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema_version": "phase11-v1",
            "mode": "PAPER_ONLY",
            "allow_autonomous_live_code_mutation": False,
            "updated_utc": _utc_now(),
            "cumulative_trials_logged": 0,
            "last_daily_regime": {},
            "cadence_model": CADENCE_OPERATING_MODEL,
            "discovery_funnel_history": [],
            "ACTIVE_CHAMPIONS": {},
            "SHADOW_CHALLENGERS": {},
            "PENDING_PROMOTION_PROPOSALS": [],
            "RETIRED_ARCHIVE": [],
        }

    def _load_or_default(self) -> dict[str, Any]:
        if self.registry_path.exists():
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            data["mode"] = "PAPER_ONLY"
            data["allow_autonomous_live_code_mutation"] = False
            return data
        return self._default_state()

    def save(self) -> Path:
        self.state["updated_utc"] = _utc_now()
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        return self.registry_path

    def initialize_from_phase11_pool(
        self,
        daily_1x: pd.DataFrame,
        daily_15x: pd.DataFrame,
        start_days: dict[str, int],
        sleeve_classes: dict[str, str],
        sleeve_meta: dict[str, dict[str, Any]],
        initial_champions: list[str],
        base_cumulative_trials: int = 0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Seed ACTIVE_CHAMPIONS and SHADOW_CHALLENGERS from the reconciled sleeve pool."""
        if self.state["ACTIVE_CHAMPIONS"] and not force:
            return self.state

        affinities = regime_family_affinity_matrix()
        champ_set = set(initial_champions)
        n_champs = max(len(initial_champions), 1)

        self.state["ACTIVE_CHAMPIONS"] = {}
        self.state["SHADOW_CHALLENGERS"] = {}
        self.state["cumulative_trials_logged"] = max(
            int(self.state.get("cumulative_trials_logged", 0)),
            int(base_cumulative_trials),
        )

        for sid in daily_1x.columns:
            meta = sleeve_meta.get(sid, {})
            fam = str(meta.get("family", "unknown"))
            arch = _infer_archetype(fam)
            aff_vec = affinities[arch]
            entry = {
                "sleeve_id": sid,
                "symbol": str(meta.get("symbol", sid.split("_")[0])),
                "asset_class": str(sleeve_classes.get(sid, meta.get("asset_class", "Other"))),
                "timeframe": str(meta.get("timeframe", "4H")),
                "family": fam,
                "archetype": arch,
                "regime_affinity": {
                    PROB_REGIME_NAMES[i]: round(float(aff_vec[i]), 3) for i in range(5)
                },
                "start_day_id": int(start_days.get(sid, int(daily_1x.index[0]))),
                "net_r_1x": float(meta.get("net_r_1x", round(float(daily_1x[sid].sum() * 100.0), 3))),
                "net_r_15x": float(meta.get("net_r_15x", round(float(daily_15x[sid].sum() * 100.0), 3))),
                "decay_hazard": 0.0,
                "health_status": "HEALTHY",
                "source": "reconciled_exact_decimal_pool",
                "admitted_utc": _utc_now(),
            }
            if sid in champ_set:
                entry["exp3_weight"] = round(1.0 / n_champs, 6)
                self.state["ACTIVE_CHAMPIONS"][sid] = entry
            else:
                entry["shadow_status"] = "TRACKING_PAPER_ONLY"
                self.state["SHADOW_CHALLENGERS"][sid] = entry

        self.save()
        return self.state

    def run_daily_cycle(
        self,
        daily_1x: pd.DataFrame,
        macro_df_causal: pd.DataFrame | None = None,
        eta: float = 5.0,
    ) -> dict[str, Any]:
        """Update probabilistic 5-regime simplex, EXP3 weights, CompDD brake, and decay hazard."""
        if daily_1x.empty:
            return {"status": "EMPTY_DAILY_PANEL"}

        champ_ids = [sid for sid in self.state["ACTIVE_CHAMPIONS"] if sid in daily_1x.columns]
        if not champ_ids:
            champ_ids = list(daily_1x.columns)[:16]

        reg = compute_daily_portfolio_regime_simplex(daily_1x[champ_ids], macro_df_causal)
        last_probs = reg["probs"][-1]
        dom_id = int(reg["dominant_regime"][-1])
        crisis_p = float(reg["crisis_prob"][-1])
        throttle = float(reg["risk_throttle"][-1])
        ks_status = (
            "KILL_SWITCH_ACTIVE" if (crisis_p >= 0.65 or throttle <= 0.15)
            else ("DEGRADED_DEFENSIVE" if (crisis_p >= 0.35 or throttle < 0.75) else "NORMAL")
        )

        # Causal EXP3 weight update over the last 63 closed days
        sub = daily_1x[champ_ids].fillna(0.0).to_numpy(dtype=np.float64)
        tail_mat = sub[-min(len(sub), 63):]
        w = np.full(len(champ_ids), 1.0 / len(champ_ids), dtype=np.float64)
        for row in tail_mat:
            w = w * np.exp(eta * np.clip(row, -0.04, 0.04))
            sw = float(np.sum(w))
            if sw > 1e-12:
                w /= sw
        w = np.clip(w, 0.005, 0.28)
        w /= float(np.sum(w))

        # Portfolio compounding drawdown check
        port_ret = sub @ w
        eq_c = np.cumprod(np.maximum(1.0 + port_ret, 1e-6))
        pk_c = np.maximum.accumulate(np.maximum(eq_c, 1.0))
        cur_comp_dd = float((pk_c[-1] - eq_c[-1]) / max(pk_c[-1], 1e-9))

        # Decay hazard strictly from 0..t-1 for ALL active & shadow sleeves
        all_cols = list(daily_1x.columns)
        haz_all = rolling_causal_decay_hazard(daily_1x[all_cols].fillna(0.0).to_numpy(dtype=np.float64))
        last_haz = {c: float(haz_all[-1, i]) for i, c in enumerate(all_cols)}

        # Regime-affinity tilt blending for active Champions
        affinities = regime_family_affinity_matrix()
        raw_tilted = np.zeros(len(champ_ids), dtype=np.float64)
        for i, sid in enumerate(champ_ids):
            rec = self.state["ACTIVE_CHAMPIONS"].get(sid, {})
            arch = str(rec.get("archetype", _infer_archetype(str(rec.get("family", "")))))
            aff_score = float(np.dot(last_probs, affinities.get(arch, np.full(5, 0.2))))
            hz = last_haz.get(sid, 0.0)
            damp = max(0.55, 1.0 - 0.35 * hz)
            raw_tilted[i] = w[i] * (0.65 + 1.75 * aff_score) * damp
        tsum = float(np.sum(raw_tilted))
        w_eff = (raw_tilted / tsum) if tsum > 1e-12 else w

        watch_count = 0
        demote_review_count = 0
        for i, sid in enumerate(champ_ids):
            rec = self.state["ACTIVE_CHAMPIONS"].get(sid)
            if rec is None:
                continue
            hz = round(last_haz.get(sid, 0.0), 4)
            dec = estimate_causal_alpha_decay(daily_1x[sid].fillna(0.0).to_numpy(dtype=np.float64))
            status = "PROBATION_DEMOTE_REVIEW" if hz >= 0.78 else ("WATCH" if hz >= 0.45 else "HEALTHY")
            if status == "WATCH":
                watch_count += 1
            elif status == "PROBATION_DEMOTE_REVIEW":
                demote_review_count += 1
            rec["exp3_weight"] = round(float(w_eff[i]), 6)
            rec["decay_hazard"] = hz
            rec["recent_sharpe"] = dec["recent_sharpe"]
            rec["half_life_days"] = dec["half_life_days"]
            rec["health_status"] = status

        for sid, rec in self.state["SHADOW_CHALLENGERS"].items():
            if sid in last_haz:
                rec["decay_hazard"] = round(last_haz[sid], 4)

        summary = {
            "as_of_day_id": int(daily_1x.index[-1]),
            "updated_utc": _utc_now(),
            "dominant_regime": PROB_REGIME_NAMES.get(dom_id, "SIDEWAYS_RANGE"),
            "regime_probs": {PROB_REGIME_NAMES[i]: round(float(last_probs[i]), 4) for i in range(5)},
            "entropy": round(float(reg["entropy"][-1]), 4),
            "crisis_prob": round(crisis_p, 4),
            "risk_throttle": round(throttle, 4),
            "kill_switch_status": ks_status,
            "current_comp_dd_pct": round(cur_comp_dd * 100.0, 2),
            "n_active_champions": len(champ_ids),
            "n_watch": watch_count,
            "n_probation_demote_review": demote_review_count,
        }
        self.state["last_daily_regime"] = summary
        self.save()
        return summary

    def run_weekly_discovery_funnel(
        self,
        bars: BarData,
        n_candidates: int = 48,
        seed: int = 2026,
        cost_model: CostModel | None = None,
    ) -> dict[str, Any]:
        """Run a 7-stage anti-overfitting Discovery funnel across all 43 families + Symbolic GP.

        CRITICAL SCIENTIFIC RULE:
          ALL `n_candidates` trials — including every failed candidate — are recorded in
          `cumulative_trials_logged` (and `ResearchLedger` when configured). Zero survivorship hiding.
        """
        rng = random.Random(int(seed))
        bank = build_feature_bank(bars, fred_df=None, hmm_train_end_idx=max(120, len(bars) // 4), fast_intraday=True, min_sl_dist=0.10)
        cm = cost_model or CostModel(
            base_spread_usd=0.25, rollover_spread_usd=0.50, slippage_per_side_usd=0.10,
            commission_rt_usd=0.05, swap_annual_long=0.0, swap_annual_short=0.0,
            cost_multiplier=1.0, cost_in_bps=0,
        )
        cm15 = CostModel(
            base_spread_usd=cm.base_spread_usd, rollover_spread_usd=cm.rollover_spread_usd,
            slippage_per_side_usd=cm.slippage_per_side_usd, commission_rt_usd=cm.commission_rt_usd,
            swap_annual_long=cm.swap_annual_long, swap_annual_short=cm.swap_annual_short,
            cost_multiplier=1.5, cost_in_bps=cm.cost_in_bps,
        )

        n_bars = len(bars)
        split_idx = int(n_bars * 0.65)
        stages = {
            "1_generated": 0,
            "2_valid_compiled": 0,
            "3_cost_1_5x_and_trades": 0,
            "4_oos_split_positive": 0,
            "5_exact_decimal_reconciled": 0,
            "6_plateau_stable": 0,
            "7_adversarial_passed_shadow_admitted": 0,
        }
        admitted: list[dict[str, Any]] = []
        affinities = regime_family_affinity_matrix()

        # Cover participant-behavior families + Symbolic GP + base/regime/macro families
        fam_cycle = list(PHASE11_ALPHA_NAMES) + ["symbolic_gp"] * 6 + list(ALL_43_FAMILIES)
        for i in range(int(n_candidates)):
            stages["1_generated"] += 1
            fam = fam_cycle[i] if i < len(fam_cycle) else rng.choice(ALL_43_FAMILIES + ("symbolic_gp",))
            if fam == "symbolic_gp":
                expr = random_expr(rng, max_depth=3, terminals=FEATURE_TERMINALS)
                em: dict[str, Any] = {"family": "symbolic_gp", "threshold": round(rng.uniform(0.15, 0.75), 2), "expr": expr.to_dict(), "formula": expr.to_formula()}
            else:
                em = {"family": fam, "threshold": round(rng.uniform(0.55, 1.35), 2)}

            sl_param = round(rng.uniform(1.0, 2.6), 2)
            tp_r = round(rng.uniform(1.6, 3.8), 2)
            g = StrategyGenome(
                entry_model=em,
                math_features={},
                long_conditions={"enabled": True},
                short_conditions={"enabled": True},
                market_regime={"enabled": False},
                timeframe={"entry_tf": bars.timeframe, "regime_tf": "4H", "risk_tf": bars.timeframe},
                session_filter={"session": "ALL_NON_ROLLOVER"},
                confirmation_filters=[],
                stop_loss_model={"model": "atr", "param": sl_param, "lookback": 14},
                take_profit_model={"enabled": True, "tp_r": tp_r},
                exit_model={
                    "be_enabled": False, "be_trigger_r": 0.0, "be_offset_r": 0.0,
                    "trail_enabled": False, "trail_mult": 0.0, "trail_start_r": 0.0,
                    "partial_enabled": False, "partial_tp_r": 0.0, "partial_tp_frac": 0.0,
                    "be_on_partial": False, "time_enabled": True, "max_hold_bars": rng.choice([16, 24, 36]),
                    "use_signal_exit": True, "use_regime_exit": False,
                },
                position_management={"order_type": 0, "order_offset_atr": 0.0, "cooldown_bars": rng.choice([0, 1, 2])},
                risk_management={"initial_capital": 100_000.0, "risk_pct": 0.01, "leverage": 30.0, "min_sl_dist": 0.10, "symbol": "ABM_SIM"},
                adaptation_model={"enabled": False},
            ).finalize()

            ok, _ = g.is_valid()
            if not ok:
                continue
            sig, sl, ex_l, ex_s, reg, params = compile_genome(g, bank)
            stages["2_valid_compiled"] += 1

            # Stage 3: Fast C AVX-512 backtest + 1.5x cost survival & minimum trade count
            res_is = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, split_idx, record_trades=False)
            res_15 = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm15, params, None, None, 0, n_bars, record_trades=False)
            if res_is.n_trades < 8 or res_is.total_net_r <= 0.0 or res_15.total_net_r <= 0.0:
                continue
            stages["3_cost_1_5x_and_trades"] += 1

            # Stage 4: Forward OOS chronological slice positive
            res_oos = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, split_idx, n_bars, record_trades=False)
            if res_oos.n_trades < 4 or res_oos.total_net_r <= 0.0:
                continue
            stages["4_oos_split_positive"] += 1

            # Stage 5: Exact Decimal reconciliation (< 1e-6)
            res_c_full = run_c_single(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, n_bars, record_trades=False)
            res_dec = run_exact_decimal_backtest(bank.bars, sig, sl, ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, n_bars, record_trades=False)
            recon_diff = abs(res_dec.total_net_r - res_c_full.total_net_r)
            if res_dec.n_trades != res_c_full.n_trades or recon_diff >= 1e-6:
                continue
            stages["5_exact_decimal_reconciled"] += 1

            # Stage 6: Parameter neighborhood plateau check (+/-15% SL)
            res_lo = run_c_single(bank.bars, sig, np.maximum(sl * 0.85, 0.10), ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, n_bars, record_trades=False)
            res_hi = run_c_single(bank.bars, sig, np.maximum(sl * 1.15, 0.10), ex_l, ex_s, bank.atr14, reg, cm, params, None, None, 0, n_bars, record_trades=False)
            if res_lo.total_net_r <= 0.0 or res_hi.total_net_r <= 0.0:
                continue
            stages["6_plateau_stable"] += 1

            # Stage 7: Adversarial game-theory stress gate
            dr = res_dec.daily_returns_fixed
            dr15 = res_15.daily_returns_fixed
            adv = adversarial_game_theory_stress_test(dr, daily_returns_cost15x=dr15 if len(dr15) == len(dr) else None, n_draws=60, seed=seed + i)
            if not adv["passed_adversarial_gate"]:
                continue
            stages["7_adversarial_passed_shadow_admitted"] += 1

            sid = f"DISCOVERED_{fam}_{g.genome_id}"
            arch = _infer_archetype(fam)
            cand_rec = {
                "sleeve_id": sid,
                "genome_id": g.genome_id,
                "symbol": "ABM_SIM",
                "asset_class": "Synthetic_ABM",
                "timeframe": bars.timeframe,
                "family": fam,
                "formula": em.get("formula", fam),
                "archetype": arch,
                "regime_affinity": {PROB_REGIME_NAMES[k]: round(float(affinities[arch][k]), 3) for k in range(5)},
                "net_r_is": round(float(res_is.total_net_r), 3),
                "net_r_oos": round(float(res_oos.total_net_r), 3),
                "net_r_15x": round(float(res_15.total_net_r), 3),
                "recon_diff_r": round(float(recon_diff), 10),
                "adversarial_survival": adv["adversarial_survival_score"],
                "decay_hazard": 0.0,
                "shadow_status": "NEWLY_DISCOVERED_PAPER_SHADOW",
                "source": "weekly_7stage_discovery_funnel",
                "admitted_utc": _utc_now(),
            }
            self.state["SHADOW_CHALLENGERS"][sid] = cand_rec
            admitted.append(cand_rec)

        # Record EVERY single trial (including all rejected candidates!)
        self.state["cumulative_trials_logged"] = int(self.state.get("cumulative_trials_logged", 0)) + int(n_candidates)
        report = {
            "run_utc": _utc_now(),
            "n_candidates": int(n_candidates),
            "stages": stages,
            "n_admitted": len(admitted),
            "admitted_ids": [a["sleeve_id"] for a in admitted],
        }
        self.state["discovery_funnel_history"].append(report)
        if self.ledger is not None:
            self.ledger.record_trial_batch(
                campaign_id="phase11_self_renewal_weekly",
                phase="weekly_7stage_discovery",
                timeframe=bars.timeframe,
                combinatorial_space="43fam_plus_symbolic_gp",
                unique_genomes=int(n_candidates),
                exact_backtests=int(n_candidates),
                runtime_sec=0.0,
                metadata={"stages": stages, "admitted": len(admitted)},
            )
        self.save()
        return report

    def run_arena_promotion_review(
        self,
        daily_1x: pd.DataFrame,
        daily_15x: pd.DataFrame | None = None,
        max_corr: float = 0.28,
        obs_per_year: float = 330.0,
    ) -> list[dict[str, Any]]:
        """Evaluate decaying ACTIVE_CHAMPIONS vs eligible SHADOW_CHALLENGERS (5-day purge)."""
        if daily_1x.empty:
            return []

        all_cols = list(daily_1x.columns)
        mat = daily_1x[all_cols].fillna(0.0).to_numpy(dtype=np.float64)
        mat15 = daily_15x.reindex(index=daily_1x.index, columns=all_cols).fillna(0.0).to_numpy(dtype=np.float64) if daily_15x is not None else None
        t_len = len(daily_1x)
        p_end = max(0, t_len - 5)
        lo126 = max(0, t_len - 126)
        lo63 = max(0, t_len - 63)
        haz_all = rolling_causal_decay_hazard(mat)
        active_mask = np.ones_like(mat, dtype=bool)
        col_idx = {c: i for i, c in enumerate(all_cols)}
        day_id_now = int(daily_1x.index[-1])

        proposals: list[dict[str, Any]] = []
        champ_ids = [sid for sid in self.state["ACTIVE_CHAMPIONS"] if sid in col_idx]
        shadow_ids = [sid for sid in self.state["SHADOW_CHALLENGERS"] if sid in col_idx]

        existing_ids = {p["proposal_id"] for p in self.state["PENDING_PROMOTION_PROPOSALS"]}
        for cid in champ_ids:
            j = col_idx[cid]
            haz_j = float(haz_all[-1, j])
            sh126_j = _sharpe_from_slice(mat[lo126:, j], obs_per_year)
            if haz_j < 0.78 or sh126_j >= -0.55:
                continue

            retained_idxs = [col_idx[x] for x in champ_ids if x != cid]
            best_tuple = None
            for kid in shadow_ids:
                k = col_idx[kid]
                haz_k = float(haz_all[-1, k])
                if haz_k >= 0.35 or p_end < 20:
                    continue
                if float(np.sum(mat[:p_end, k])) <= 0.0:
                    continue
                c15_ok = True if mat15 is None else (float(np.sum(mat15[:p_end, k])) > 0.0)
                if not c15_ok:
                    continue
                sh63_k = _sharpe_from_slice(mat[lo63:, k], obs_per_year)
                if sh63_k <= 0.25:
                    continue
                max_c = _max_abs_corr_against_retained(mat[:p_end], active_mask[:p_end], k, retained_idxs, min_overlap=30)
                if max_c >= max_corr:
                    continue
                exp_sh_k = _sharpe_from_slice(mat[:p_end, k], obs_per_year)
                score_k = 0.55 * sh63_k + 0.45 * exp_sh_k - 0.50 * haz_k - 0.30 * max_c
                tup = (score_k, kid, sh63_k, exp_sh_k, max_c, haz_k, c15_ok)
                if best_tuple is None or tup[0] > best_tuple[0]:
                    best_tuple = tup

            if best_tuple is not None:
                _, kid, sh63_k, exp_sh_k, max_c_k, haz_k, c15_ok = best_tuple
                prop = self.governance.evaluate_shadow_promotion(
                    day_id=day_id_now,
                    demoted_champion=cid,
                    promoted_challenger=kid,
                    champion_decay_hazard=haz_j,
                    champion_t126_sharpe=sh126_j,
                    challenger_t63_sharpe=sh63_k,
                    challenger_exp_sharpe=exp_sh_k,
                    challenger_max_corr=max_c_k,
                    challenger_cost15_ok=c15_ok,
                    challenger_decay_hazard=haz_k,
                    challenger_exp_sum_ok=True,
                    max_corr=max_corr,
                    notes="Awaiting explicit human_approval_token & 7-gate sign-off before roster rotation.",
                )
                d_prop = prop.to_dict()
                if d_prop["proposal_id"] not in existing_ids:
                    self.state["PENDING_PROMOTION_PROPOSALS"].append(d_prop)
                    existing_ids.add(d_prop["proposal_id"])
                proposals.append(d_prop)

        self.save()
        return proposals

    def approve_proposal_human_gated(
        self,
        proposal_id: str,
        gate_results: dict[str, bool],
        human_approval_token: str | None = None,
    ) -> dict[str, Any]:
        """Promote a validated Challenger and retire the Champion ONLY with token + all 7 gates."""
        target = next(
            (p for p in self.state["PENDING_PROMOTION_PROPOSALS"] if p["proposal_id"] == proposal_id),
            None,
        )
        if target is None:
            raise KeyError(f"Proposal ID not found: {proposal_id!r}")

        prop_obj = PromotionProposal(
            day_id=int(target["day_id"]),
            demoted_champion=str(target["demoted_champion"]),
            promoted_challenger=str(target["promoted_challenger"]),
            champion_decay_hazard=float(target["champion_decay_hazard"]),
            champion_t126_sharpe=float(target["champion_t126_sharpe"]),
            challenger_t63_sharpe=float(target["challenger_t63_sharpe"]),
            challenger_exp_sharpe=float(target["challenger_exp_sharpe"]),
            challenger_max_corr=float(target["challenger_max_corr"]),
            challenger_cost15_ok=bool(target["challenger_cost15_ok"]),
            gates_passed=dict(target["gates_passed"]),
            status=str(target["status"]),
            human_approved=bool(target.get("human_approved", False)),
            notes=str(target.get("notes", "")),
            proposal_id=str(target["proposal_id"]),
        )
        # Raises PermissionError if token missing or any of the 7 gates fails!
        receipt = self.governance.request_live_deployment(
            proposal=prop_obj,
            gate_results=gate_results,
            human_approval_token=human_approval_token,
        )

        old_id = prop_obj.demoted_champion
        new_id = prop_obj.promoted_challenger
        old_rec = self.state["ACTIVE_CHAMPIONS"].pop(old_id, None)
        freed_w = float(old_rec.get("exp3_weight", 0.05)) if old_rec else 0.05
        if old_rec is not None:
            old_rec["retired_utc"] = _utc_now()
            old_rec["retired_reason"] = f"demoted_by_{prop_obj.proposal_id}"
            old_rec["replacement_challenger"] = new_id
            self.state["RETIRED_ARCHIVE"].append(old_rec)

        new_rec = self.state["SHADOW_CHALLENGERS"].pop(new_id, {"sleeve_id": new_id})
        new_rec["exp3_weight"] = round(freed_w, 6)
        new_rec["health_status"] = "HEALTHY"
        new_rec["promoted_utc"] = _utc_now()
        new_rec["promoted_proposal_id"] = prop_obj.proposal_id
        self.state["ACTIVE_CHAMPIONS"][new_id] = new_rec

        target["human_approved"] = True
        target["status"] = "PROMOTED_WITH_HUMAN_APPROVAL"
        target["approval_receipt"] = receipt
        self.save()
        return receipt

    def export_markdown_dashboard(self, out_md: Path) -> Path:
        """Write operational human-readable status dashboard for continuous self-renewal."""
        reg = self.state.get("last_daily_regime", {})
        champs = list(self.state["ACTIVE_CHAMPIONS"].values())
        champs.sort(key=lambda x: -float(x.get("exp3_weight", 0.0)))
        shadows = list(self.state["SHADOW_CHALLENGERS"].values())
        props = self.state["PENDING_PROMOTION_PROPOSALS"]
        retired = self.state["RETIRED_ARCHIVE"]

        lines = [
            "# PROJECT XAU — Canlı Kendini Yenileyen Strateji Kontrol Paneli (`PAPER_ONLY`)",
            "",
            f"- **Güncelleme (UTC):** `{self.state['updated_utc']}` | **Mod:** `{self.state['mode']}` | **Otonom Canlı Kod Değişikliği:** `{self.state['allow_autonomous_live_code_mutation']}`",
            f"- **Kayıtlı Kümülatif Deneme (`N_trials`):** `{self.state['cumulative_trials_logged']:,}` (başarısız deneyler dahil!)",
            f"- **Aktif Champion:** `{len(champs)}` | **Shadow Challenger:** `{len(shadows)}` | **Bekleyen Terfi Teklifi:** `{len(props)}` | **Emekli Arşiv:** `{len(retired)}`",
            "",
        ]
        if reg:
            probs_txt = ", ".join(f"`{k}: {v:.2f}`" for k, v in reg.get("regime_probs", {}).items())
            lines += [
                "## 1. Güncel Olasılıksal Rejim & Risk Durumu",
                f"- **Baskın Rejim:** `{reg.get('dominant_regime')}` | **Kill-Switch:** `{reg.get('kill_switch_status')}` | **Risk Çarpanı:** `{reg.get('risk_throttle')}` | **CompDD:** `{reg.get('current_comp_dd_pct')}%`",
                f"- **5-Rejim Olasılık Dağılımı:** {probs_txt}",
                "",
            ]

        lines += [
            "## 2. Aktif Champion Kadrosu (Dinamik EXP3 Ağırlıklı)",
            "| Sleeve | Varlık | TF | Aile | Arketip | EXP3 Ağırlık | Decay Hazard | Sağlık |",
            "|---|---|---|---|---|---:|---:|---|",
        ]
        for c in champs:
            lines.append(
                f"| `{c['sleeve_id']}` | `{c.get('symbol')}` | `{c.get('timeframe')}` | `{c.get('family')}` | `{c.get('archetype')}` | "
                f"`{float(c.get('exp3_weight', 0.0))*100:.2f}%` | `{float(c.get('decay_hazard', 0.0)):.3f}` | `{c.get('health_status', 'HEALTHY')}` |"
            )

        if self.state["discovery_funnel_history"]:
            last_f = self.state["discovery_funnel_history"][-1]
            lines += ["", "## 3. Son Haftalık 7-Aşamalı Keşif Hunisi", "| Aşama | Kalan Aday |", "|---|---:|"]
            for st_k, st_v in last_f["stages"].items():
                lines.append(f"| `{st_k}` | `{st_v}` |")

        if props:
            lines += [
                "",
                "## 4. Bekleyen / İşlenen Terfi Teklifleri (İnsan Onaylı)",
                "| Proposal ID | Emekli Edilecek Champion | Önerilen Challenger | Hazard | T126 Sh | Ch T63 Sh | Corr | Durum |",
                "|---|---|---|---:|---:|---:|---:|---|",
            ]
            for p in props[-10:]:
                lines.append(
                    f"| `{p['proposal_id']}` | `{p['demoted_champion']}` | `{p['promoted_challenger']}` | "
                    f"`{p['champion_decay_hazard']:.2f}` | `{p['champion_t126_sharpe']:+.2f}` | `{p['challenger_t63_sharpe']:+.2f}` | "
                    f"`{p['challenger_max_corr']:.2f}` | `{p['status']}` |"
                )

        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_md
