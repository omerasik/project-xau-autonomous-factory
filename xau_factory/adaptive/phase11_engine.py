"""Phase 11 Continuous Champion-Challenger, Governance & Switching Meta-Backtest Engine.

Combines:
  - 6-tier operating cadence (`CADENCE_OPERATING_MODEL`)
  - Immutable PAPER_ONLY human-in-the-loop governance (`ChampionChallengerGovernance`)
  - Probabilistic 5-regime simplex risk throttle (`compute_daily_portfolio_regime_simplex`)
  - Strictly causal rolling decay hazard (`rolling_causal_decay_hazard`)
  - Intra-year Champion-Challenger Arena with 5-day purge, cost-1.5x, decay, & corr gates
  - Switching-mechanism meta-backtest comparing Phase 11 vs Phase 10 vs Frozen vs Naive Greedy

Strictly causal (prefix-invariant `atol=1e-12`), ZERO artificial daily loss clipping.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase10_engine import simulate_phase10_wfo_cov_exp3
from xau_factory.adaptive.phase3_router import _summarize_daily_series
from xau_factory.adaptive.phase4_engine import _build_causal_macro_states
from xau_factory.adaptive.phase6_meta_brain import _EXP3_MACRO_TILTS, _cov_portfolio_vol
from xau_factory.adaptive.phase7_wfo_engine import (
    _empty_p7_result,
    _normalize_schedule,
    compute_compounding_dd_metrics,
)
from xau_factory.adaptive.probabilistic_regimes import (
    PROB_REGIME_NAMES,
    compute_daily_portfolio_regime_simplex,
)
from xau_factory.discovery.alpha_decay_capacity import rolling_causal_decay_hazard

CADENCE_OPERATING_MODEL: dict[str, dict[str, Any]] = {
    "realtime": {
        "frequency": "tick_to_minute",
        "actions": [
            "Enforce execution spread/slippage guards and kill-switch checks",
            "Track live fill latency and intraday margin utilization",
            "Log shadow-order counterfactuals without altering active code",
        ],
        "inputs": ["live_quotes", "order_book_spreads", "broker_positions", "latency_telemetry"],
        "safety_gate": "hard_risk_limit_and_disconnect_circuit_breaker",
    },
    "hourly": {
        "frequency": "every_60m",
        "actions": [
            "Refresh short-horizon volatility, session liquidity, and bar integrity checks",
            "Reconcile paper/live fills against simulated execution expectations",
            "Raise anomaly alerts on data gaps or slippage drift",
        ],
        "inputs": ["m1_h1_bars", "reconciled_fills", "cost_drift_metrics"],
        "safety_gate": "data_freshness_and_reconciliation_tolerance",
    },
    "daily": {
        "frequency": "utc_day_close",
        "actions": [
            "Update causal EXP3 weights from strictly closed t-1 returns",
            "Update 5-regime probability simplex and covariance vol scaling",
            "Compute causal decay hazard, CompDD brake, and next-day pause flag",
        ],
        "inputs": ["closed_daily_sleeve_returns", "causal_macro_panel", "equity_comp_state"],
        "safety_gate": "strict_prefix_invariance_and_zero_loss_clipping",
    },
    "weekly": {
        "frequency": "every_5_trading_days",
        "actions": [
            "Audit Challenger shadow pool tracking error and correlation drift",
            "Verify transaction cost 1.5x resilience and CVaR tail behavior",
            "Publish institutional health digest and decay watchlist",
        ],
        "inputs": ["shadow_challenger_ledger", "cost_15x_returns", "pairwise_corr_matrix"],
        "safety_gate": "shadow_drift_and_cost_resilience_check",
    },
    "monthly": {
        "frequency": "every_21_to_63_days",
        "actions": [
            "Run Champion-Challenger Arena checkpoint with 5-day purge",
            "Generate audited PromotionProposal artifacts for decaying Champions",
            "Refresh alpha capacity and institutional 13-metric scorecard",
        ],
        "inputs": ["purged_expanding_returns", "rolling_decay_hazard", "capacity_telemetry"],
        "safety_gate": "paper_only_shadow_promotion_gates",
    },
    "quarterly": {
        "frequency": "every_63_to_252_days",
        "actions": [
            "Run nested walk-forward rebuild, CPCV/PBO, DSR, and adversarial stress suite",
            "Review 5 Structural Edges scorecard and cross-regime stability",
            "Submit eligible proposals for explicit human-approved controlled live transition",
        ],
        "inputs": ["full_wfo_audit", "cpcv_pbo_report", "adversarial_suite", "human_review_packet"],
        "safety_gate": "human_approval_token_and_all_7_live_gates",
    },
}

REQUIRED_LIVE_GATES: tuple[str, ...] = (
    "dsr_ge_min",
    "pbo_le_max",
    "cost_1_5x_positive",
    "cvar_95_within_limit",
    "corr_below_max",
    "adversarial_gate_passed",
    "paper_shadow_days_met",
)


def _compute_proposal_id(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class PromotionProposal:
    """Audited Champion-Challenger promotion proposal record."""

    day_id: int
    demoted_champion: str
    promoted_challenger: str
    champion_decay_hazard: float
    champion_t126_sharpe: float
    challenger_t63_sharpe: float
    challenger_exp_sharpe: float
    challenger_max_corr: float
    challenger_cost15_ok: bool
    gates_passed: dict[str, bool]
    status: str
    human_approved: bool = False
    notes: str = ""
    proposal_id: str = ""

    def __post_init__(self) -> None:
        if not self.proposal_id:
            payload = {
                "day_id": int(self.day_id),
                "demoted_champion": str(self.demoted_champion),
                "promoted_challenger": str(self.promoted_challenger),
                "champion_decay_hazard": round(float(self.champion_decay_hazard), 6),
                "champion_t126_sharpe": round(float(self.champion_t126_sharpe), 6),
                "challenger_t63_sharpe": round(float(self.challenger_t63_sharpe), 6),
                "challenger_exp_sharpe": round(float(self.challenger_exp_sharpe), 6),
                "challenger_max_corr": round(float(self.challenger_max_corr), 6),
                "challenger_cost15_ok": bool(self.challenger_cost15_ok),
                "gates_passed": {str(k): bool(v) for k, v in sorted(self.gates_passed.items())},
                "status": str(self.status),
                "notes": str(self.notes),
            }
            self.proposal_id = _compute_proposal_id(payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChampionChallengerGovernance:
    """Immutable PAPER_ONLY governance enforcing explicit human approval and all live gates."""

    mode: str = "PAPER_ONLY"
    allow_autonomous_live_code_mutation: bool = False

    def __post_init__(self) -> None:
        if self.mode != "PAPER_ONLY":
            raise PermissionError(f"Governance mode must remain 'PAPER_ONLY', got {self.mode!r}.")
        if self.allow_autonomous_live_code_mutation:
            raise PermissionError("Autonomous live code mutation is permanently disabled.")

    def evaluate_shadow_promotion(
        self,
        day_id: int,
        demoted_champion: str,
        promoted_challenger: str,
        champion_decay_hazard: float,
        champion_t126_sharpe: float,
        challenger_t63_sharpe: float,
        challenger_exp_sharpe: float,
        challenger_max_corr: float,
        challenger_cost15_ok: bool,
        challenger_decay_hazard: float = 0.0,
        challenger_exp_sum_ok: bool = True,
        max_corr: float = 0.28,
        min_champ_hazard: float = 0.78,
        max_champ_t126_sharpe: float = -0.55,
        min_challenger_t63_sharpe: float = 0.25,
        max_challenger_hazard: float = 0.35,
        notes: str = "",
    ) -> PromotionProposal:
        """Evaluate deterministic shadow-only Challenger promotion gates."""
        gates = {
            "champion_decay_triggered": bool(champion_decay_hazard >= min_champ_hazard),
            "champion_t126_below_floor": bool(champion_t126_sharpe < max_champ_t126_sharpe),
            "challenger_exp_positive": bool(challenger_exp_sum_ok),
            "challenger_cost15_positive": bool(challenger_cost15_ok),
            "challenger_t63_above_min": bool(challenger_t63_sharpe > min_challenger_t63_sharpe),
            "challenger_hazard_low": bool(challenger_decay_hazard < max_challenger_hazard),
            "challenger_corr_below_max": bool(challenger_max_corr < max_corr),
        }
        status = "SHADOW_PROMOTED_PAPER_ONLY" if all(gates.values()) else "REJECTED_GATE_FAIL"
        return PromotionProposal(
            day_id=int(day_id),
            demoted_champion=str(demoted_champion),
            promoted_challenger=str(promoted_challenger),
            champion_decay_hazard=round(float(champion_decay_hazard), 4),
            champion_t126_sharpe=round(float(champion_t126_sharpe), 4),
            challenger_t63_sharpe=round(float(challenger_t63_sharpe), 4),
            challenger_exp_sharpe=round(float(challenger_exp_sharpe), 4),
            challenger_max_corr=round(float(challenger_max_corr), 4),
            challenger_cost15_ok=bool(challenger_cost15_ok),
            gates_passed=gates,
            status=status,
            human_approved=False,
            notes=notes,
        )

    def request_live_deployment(
        self,
        proposal: PromotionProposal,
        gate_results: dict[str, bool],
        human_approval_token: str | None = None,
    ) -> dict[str, Any]:
        """Authorize a controlled live-transition receipt only with token AND all 7 gates True."""
        if self.allow_autonomous_live_code_mutation or self.mode != "PAPER_ONLY":
            raise PermissionError("Autonomous live code mutation is permanently forbidden.")
        token = human_approval_token.strip() if isinstance(human_approval_token, str) else ""
        if not token:
            raise PermissionError("Explicit non-empty human_approval_token is required for live deployment.")

        failed_gates = [g for g in REQUIRED_LIVE_GATES if not bool(gate_results.get(g, False))]
        if failed_gates:
            raise PermissionError(f"Live deployment rejected; failed required gates: {failed_gates}")

        return {
            "proposal_id": proposal.proposal_id,
            "status": "APPROVED_FOR_CONTROLLED_LIVE_TRANSITION",
            "mode": self.mode,
            "human_approved": True,
            "approval_token_sha256_prefix": hashlib.sha256(token.encode("utf-8")).hexdigest()[:16],
            "demoted_champion": proposal.demoted_champion,
            "promoted_challenger": proposal.promoted_challenger,
            "gates_verified": {g: True for g in REQUIRED_LIVE_GATES},
            "notes": "Receipt only; no autonomous live execution state was mutated.",
        }


def _comp_dd_multiplier_p11(cur_dd: float) -> float:
    """Strictly causal smooth proportional compounding-DD brake for Phase 11."""
    if cur_dd <= 0.028:
        return 1.0
    if cur_dd <= 0.058:
        return 1.0 - (cur_dd - 0.028) / 0.030 * 0.62  # 1.00 -> 0.38
    if cur_dd <= 0.078:
        return 0.38 - (cur_dd - 0.058) / 0.020 * 0.20  # 0.38 -> 0.18
    return 0.18


def _sharpe_from_slice(x: np.ndarray, obs_per_year: float = 330.0) -> float:
    if x.size < 2:
        return 0.0
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd <= 1e-12:
        return 0.0 if mu <= 0.0 else 1.0
    return float(mu / sd * math.sqrt(obs_per_year))


def _max_abs_corr_against_retained(
    mat_purged: np.ndarray,
    active_mask_purged: np.ndarray,
    cand_idx: int,
    retained_idxs: list[int],
    min_overlap: int = 40,
) -> float:
    max_c = 0.0
    for r_idx in retained_idxs:
        ov = active_mask_purged[:, cand_idx] & active_mask_purged[:, r_idx]
        if int(np.sum(ov)) < min_overlap:
            continue
        x = mat_purged[ov, cand_idx]
        y = mat_purged[ov, r_idx]
        sx = float(np.std(x, ddof=1))
        sy = float(np.std(y, ddof=1))
        if sx <= 1e-12 or sy <= 1e-12:
            continue
        c = abs(float(np.corrcoef(x, y)[0, 1]))
        if math.isfinite(c) and c > max_c:
            max_c = c
    return max_c


def _empty_p11_result() -> dict[str, Any]:
    out = _empty_p7_result(include_cash=False)
    out.update({
        "regime_prob_history": np.zeros((0, 5), dtype=np.float64),
        "regime_names": dict(PROB_REGIME_NAMES),
        "decay_hazard_mean_history": np.zeros(0, dtype=np.float64),
        "promotion_proposals": [],
        "challenger_swaps": 0,
    })
    return out


def simulate_phase11_champion_challenger_exp3(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    daily_df_cost15x: pd.DataFrame | None = None,
    enable_intra_year_challenger_swap: bool = True,
    review_step_days: int = 63,
    max_corr: float = 0.28,
    eta: float = 5.0,
    target_ann_vol: float = 0.282,
    max_scale: float = 6.6,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    decay_weight_damp: float = 0.35,
    crisis_throttle_strength: float = 0.35,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 11 router with probabilistic regime throttle, decay hazard & Champion-Challenger Arena."""
    cols = list(daily_df.columns)
    if daily_df.empty or not cols or not roster_schedule:
        return _empty_p11_result()

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    mat_c15: np.ndarray | None = None
    if daily_df_cost15x is not None:
        mat_c15 = daily_df_cost15x.reindex(index=daily_df.index, columns=cols).fillna(0.0).to_numpy(np.float64)

    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    classes = [(sleeve_classes or {}).get(c, "Other") for c in cols]
    active_mask = day_ids[:, None] >= starts[None, :]

    # Strictly causal precomputations (0..t-1 returns + causal macro)
    decay_hazard = np.clip(rolling_causal_decay_hazard(mat, active_mask=active_mask), 0.0, 1.0)
    reg_simplex = compute_daily_portfolio_regime_simplex(daily_df, macro_df_causal)
    probs_hist = np.asarray(reg_simplex["probs"], dtype=np.float64)
    risk_throttle = np.asarray(reg_simplex["risk_throttle"], dtype=np.float64)
    regime_names = dict(reg_simplex.get("regime_names", PROB_REGIME_NAMES))

    sched = _normalize_schedule(roster_schedule, col_to_idx, n_cols)
    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    gov = ChampionChallengerGovernance()
    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)
    decay_hazard_mean = np.zeros(n_days, dtype=np.float64)
    promotion_proposals: list[dict[str, Any]] = []

    cur_sched_idx = -1
    roster_mask = np.zeros(n_cols, dtype=bool)
    w0_cur = np.zeros(n_cols, dtype=np.float64)
    w_state = np.zeros(n_cols, dtype=np.float64)
    roster_switches = 0
    challenger_swaps = 0

    eq_comp = 1.0
    pk_comp = 1.0
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)
    step = max(int(review_step_days), 1)

    for t in range(n_days):
        # 1. Strictly causal EXP3 update using closed day t-1
        if t > 0 and cur_sched_idx >= 0 and np.any(roster_mask):
            prev_active = roster_mask & (day_ids[t - 1] >= starts)
            r_prev = np.clip(mat[t - 1], -0.04, 0.04)
            w_state = np.where(
                roster_mask,
                w_state * np.where(prev_active, np.exp(eta * r_prev), 1.0),
                0.0,
            )
            sw_s = float(np.sum(w_state))
            if sw_s > 1e-12:
                w_state /= sw_s
            w_state = np.where(
                roster_mask,
                (1.0 - reversion_alpha) * w_state + reversion_alpha * w0_cur,
                0.0,
            )
            w_state = np.where(roster_mask, np.clip(w_state, min_w_floor, max_w_cap), 0.0)
            sw_s = float(np.sum(w_state))
            if sw_s > 1e-12:
                w_state /= sw_s

        # 2. Annual WFO roster transition (identical 50/50 retained blend to Phase 10)
        next_idx = cur_sched_idx
        while next_idx + 1 < len(sched) and sched[next_idx + 1][0] <= int(day_ids[t]):
            next_idx += 1
        if next_idx != cur_sched_idx:
            _, new_mask, new_w0 = sched[next_idx]
            if cur_sched_idx < 0:
                w_state = new_w0.copy()
            else:
                retained = roster_mask & new_mask
                added = (~roster_mask) & new_mask
                w_new = np.zeros(n_cols, dtype=np.float64)
                w_new = np.where(retained, 0.50 * w_state + 0.50 * new_w0, w_new)
                w_new = np.where(added, new_w0, w_new)
                sw_n = float(np.sum(w_new))
                w_state = (w_new / sw_n) if sw_n > 1e-12 else new_w0.copy()
                roster_switches += 1
            roster_mask = new_mask.copy()
            w0_cur = new_w0.copy()
            cur_sched_idx = next_idx

        # 3. Continuous Champion-Challenger Arena (max 1 swap per checkpoint, 5-day purge)
        if (
            enable_intra_year_challenger_swap
            and t >= 180
            and (t % step == 0)
            and cur_sched_idx >= 0
            and np.any(roster_mask)
        ):
            p_end = max(0, t - 5)  # strictly <= t - 6 (5-day purge)
            lo126 = max(0, t - 126)
            lo63 = max(0, t - 63)

            worst_champ: tuple[float, float, int] | None = None  # (-hazard, sh126, j)
            for j in np.flatnonzero(roster_mask & active_mask[t]):
                haz_j = float(decay_hazard[t, j])
                if haz_j < 0.78:
                    continue
                m126 = active_mask[lo126:t, j]
                r126 = mat[lo126:t, j][m126]
                if r126.size < 60:
                    continue
                sh126 = _sharpe_from_slice(r126, obs_per_year_est)
                if sh126 >= -0.55:
                    continue
                key = (-haz_j, sh126, int(j))
                if worst_champ is None or key < worst_champ:
                    worst_champ = key

            if worst_champ is not None and p_end >= 40:
                haz_j = -worst_champ[0]
                sh126_j = worst_champ[1]
                j_idx = worst_champ[2]
                retained_idxs = [int(idx) for idx in np.flatnonzero(roster_mask) if int(idx) != j_idx]

                best_cand: tuple[float, int, float, float, float, float, bool] | None = None
                cand_pool = np.flatnonzero((~roster_mask) & active_mask[t])
                for k in cand_pool:
                    haz_k = float(decay_hazard[t, k])
                    if haz_k >= 0.35:
                        continue
                    mk_p = active_mask[:p_end, k]
                    rk_p = mat[:p_end, k][mk_p]
                    if rk_p.size < 20:
                        continue
                    exp_sum_p = float(np.sum(rk_p))
                    if exp_sum_p <= 0.0:
                        continue
                    c15_ok = True
                    if mat_c15 is not None:
                        c15_ok = float(np.sum(mat_c15[:p_end, k][mk_p])) > 0.0
                    if not c15_ok:
                        continue

                    m63 = active_mask[lo63:t, k]
                    r63 = mat[lo63:t, k][m63]
                    if r63.size < 30:
                        continue
                    sh63 = _sharpe_from_slice(r63, obs_per_year_est)
                    if sh63 <= 0.25:
                        continue

                    max_c = _max_abs_corr_against_retained(
                        mat[:p_end],
                        active_mask[:p_end],
                        int(k),
                        retained_idxs,
                        min_overlap=40,
                    )
                    if max_c >= max_corr:
                        continue

                    exp_sh_p = _sharpe_from_slice(rk_p, obs_per_year_est)
                    score_k = 0.55 * sh63 + 0.45 * exp_sh_p - 0.50 * haz_k - 0.30 * max_c
                    cand_tuple = (score_k, int(k), sh63, exp_sh_p, max_c, haz_k, c15_ok)
                    if best_cand is None or cand_tuple[0] > best_cand[0]:
                        best_cand = cand_tuple

                if best_cand is not None:
                    _, k_idx, sh63_k, exp_sh_k, max_c_k, haz_k, c15_ok_k = best_cand
                    proposal = gov.evaluate_shadow_promotion(
                        day_id=int(day_ids[t]),
                        demoted_champion=cols[j_idx],
                        promoted_challenger=cols[k_idx],
                        champion_decay_hazard=haz_j,
                        champion_t126_sharpe=sh126_j,
                        challenger_t63_sharpe=sh63_k,
                        challenger_exp_sharpe=exp_sh_k,
                        challenger_max_corr=max_c_k,
                        challenger_cost15_ok=c15_ok_k,
                        challenger_decay_hazard=haz_k,
                        challenger_exp_sum_ok=True,
                        max_corr=max_corr,
                        notes="Intra-year purged Champion-Challenger Arena shadow swap.",
                    )
                    if proposal.status == "SHADOW_PROMOTED_PAPER_ONLY":
                        promotion_proposals.append(proposal.to_dict())
                        freed_w = float(w_state[j_idx])
                        active_w0 = w0_cur[roster_mask & (w0_cur > 0.0)]
                        w0_med = float(np.median(active_w0)) if active_w0.size > 0 else freed_w
                        init_k_w = max(min_w_floor, min(freed_w, w0_med, max_w_cap))
                        roster_mask[j_idx] = False
                        roster_mask[k_idx] = True
                        w_state[j_idx] = 0.0
                        w_state[k_idx] = init_k_w
                        w0_cur[j_idx] = 0.0
                        w0_cur[k_idx] = init_k_w
                        sw0 = float(np.sum(w0_cur))
                        if sw0 > 1e-12:
                            w0_cur /= sw0
                        sw_s = float(np.sum(w_state))
                        if sw_s > 1e-12:
                            w_state /= sw_s
                        challenger_swaps += 1
                        roster_switches += 1

        # 4. Daily effective weights with causal macro tilt & decay damping
        m_st = str(macro_states[t])
        active_t = roster_mask & (day_ids[t] >= starts)
        tmap = _EXP3_MACRO_TILTS.get(m_st, {})
        tilt_vec = np.array([tmap.get(cl, 1.0) for cl in classes], dtype=np.float64)
        haz_t = decay_hazard[t]
        act_idx = np.flatnonzero(active_t)
        decay_hazard_mean[t] = float(np.mean(haz_t[act_idx])) if act_idx.size > 0 else 0.0

        decay_mult = 1.0 - decay_weight_damp * haz_t
        w_eff = np.where(active_t, w_state * tilt_vec * decay_mult, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        # 5. Volatility target, macro multiplier, regime crisis throttle, & CompDD brake
        if sw <= 1e-12:
            scales[t] = 0.0
            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = 0.0
        else:
            base_r_t = float(np.dot(w_eff, mat[t]))
            if t >= 15:
                port_vol_est = _cov_portfolio_vol(mat, t, w_eff, target_daily_vol)
                vol_scale = float(np.clip(target_daily_vol / port_vol_est, 0.25, max_scale))
            else:
                vol_scale = 1.0

            macro_mult = 0.72 if m_st == "HIGH_VIX_STRESS" else 1.0
            rt_t = float(np.clip(risk_throttle[t], 0.0, 1.0))
            crisis_mult = 1.0 - crisis_throttle_strength * (1.0 - rt_t)
            cur_dd_comp = max(0.0, (pk_comp - eq_comp) / max(pk_comp, 1e-9))
            dd_mult = _comp_dd_multiplier_p11(cur_dd_comp)
            eff_scale = vol_scale * macro_mult * crisis_mult * dd_mult
            scales[t] = eff_scale

            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = base_r_t * eff_scale
                if pause_next_day_thresh is not None and port_ret[t] <= pause_next_day_thresh:
                    skip_next = True

        eq_comp *= max(1.0 + port_ret[t], 1e-6)
        if eq_comp > pk_comp:
            pk_comp = eq_comp

    summary, annual_rows = _summarize_daily_series(
        port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap
    )
    summary.update(compute_compounding_dd_metrics(port_ret))
    summary["roster_switches"] = int(roster_switches)
    summary["challenger_swaps"] = int(challenger_swaps)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 1e-6)),
        "scales": scales,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "roster_switches": int(roster_switches),
        "summary": summary,
        "annual_years": annual_rows,
        "regime_prob_history": probs_hist,
        "regime_names": regime_names,
        "decay_hazard_mean_history": decay_hazard_mean,
        "promotion_proposals": promotion_proposals,
        "challenger_swaps": int(challenger_swaps),
    }


def _simulate_phase11_naive_greedy_switcher(
    daily_df: pd.DataFrame,
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    target_ann_vol: float = 0.282,
    max_scale: float = 6.6,
    obs_per_year_est: float = 330.0,
    pause_next_day_thresh: float | None = -0.03,
    initial_cap: float = 100_000.0,
    top_k: int = 12,
    rebal_days: int = 21,
) -> dict[str, Any]:
    """Uncorrelated/ungated ablation control: picks top-12 active sleeves by raw 21d return."""
    cols = list(daily_df.columns)
    if daily_df.empty or not cols:
        return _empty_p7_result(include_cash=False)

    day_ids = daily_df.index.to_numpy(np.int64)
    n_days = len(day_ids)
    n_cols = len(cols)
    mat = daily_df[cols].fillna(0.0).to_numpy(np.float64)
    starts = np.array([active_start_days.get(c, int(day_ids[0])) for c in cols], dtype=np.int64)
    active_mask = day_ids[:, None] >= starts[None, :]
    macro_states = _build_causal_macro_states(day_ids, macro_df_causal)

    port_ret = np.zeros(n_days, dtype=np.float64)
    w_hist = np.zeros((n_days, n_cols), dtype=np.float64)
    scales = np.zeros(n_days, dtype=np.float64)
    w_cur = np.zeros(n_cols, dtype=np.float64)
    roster_switches = 0

    eq_comp = 1.0
    pk_comp = 1.0
    paused_days = 0
    skip_next = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)

    for t in range(n_days):
        if t == 0:
            act0 = np.flatnonzero(active_mask[0])
            if act0.size > 0:
                pick = act0[: min(top_k, act0.size)]
                w_cur[:] = 0.0
                w_cur[pick] = 1.0 / float(pick.size)
        elif t >= rebal_days and (t % rebal_days == 0):
            act_t = np.flatnonzero(active_mask[t])
            if act_t.size > 0:
                lo = max(0, t - rebal_days)
                raw_ret = np.sum(mat[lo:t, act_t], axis=0)
                k_take = min(top_k, act_t.size)
                order = np.argsort(-raw_ret, kind="stable")[:k_take]
                pick = act_t[order]
                w_next = np.zeros(n_cols, dtype=np.float64)
                w_next[pick] = 1.0 / float(k_take)
                if not np.allclose(w_next, w_cur):
                    roster_switches += 1
                w_cur = w_next

        active_t = active_mask[t]
        w_eff = np.where(active_t, w_cur, 0.0)
        sw = float(np.sum(w_eff))
        if sw > 1e-12:
            w_eff = w_eff / sw
        w_hist[t] = w_eff

        if sw <= 1e-12:
            scales[t] = 0.0
            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = 0.0
        else:
            base_r_t = float(np.dot(w_eff, mat[t]))
            if t >= 15:
                port_vol_est = _cov_portfolio_vol(mat, t, w_eff, target_daily_vol)
                vol_scale = float(np.clip(target_daily_vol / port_vol_est, 0.25, max_scale))
            else:
                vol_scale = 1.0

            m_st = str(macro_states[t])
            macro_mult = 0.72 if m_st == "HIGH_VIX_STRESS" else 1.0
            cur_dd_comp = max(0.0, (pk_comp - eq_comp) / max(pk_comp, 1e-9))
            dd_mult = _comp_dd_multiplier_p11(cur_dd_comp)
            eff_scale = vol_scale * macro_mult * dd_mult
            scales[t] = eff_scale

            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                port_ret[t] = base_r_t * eff_scale
                if pause_next_day_thresh is not None and port_ret[t] <= pause_next_day_thresh:
                    skip_next = True

        eq_comp *= max(1.0 + port_ret[t], 1e-6)
        if eq_comp > pk_comp:
            pk_comp = eq_comp

    summary, annual_rows = _summarize_daily_series(
        port_ret, day_ids, paused_days=paused_days, initial_cap=initial_cap
    )
    summary.update(compute_compounding_dd_metrics(port_ret))
    summary["roster_switches"] = int(roster_switches)

    return {
        "daily_returns": port_ret,
        "day_ids": day_ids,
        "equity_fixed": initial_cap * (1.0 + np.cumsum(port_ret)),
        "equity_comp": initial_cap * np.cumprod(np.maximum(1.0 + port_ret, 1e-6)),
        "scales": scales,
        "weight_history": pd.DataFrame(w_hist, index=day_ids, columns=cols),
        "macro_regime_history": macro_states.tolist(),
        "roster_switches": int(roster_switches),
        "summary": summary,
        "annual_years": annual_rows,
    }


def _uplift_dict(target_sum: dict[str, Any], base_sum: dict[str, Any]) -> dict[str, float]:
    return {
        "sharpe_delta": round(float(target_sum.get("sharpe_ddof1", 0.0)) - float(base_sum.get("sharpe_ddof1", 0.0)), 4),
        "mean_annual_return_fixed_pct_delta": round(
            float(target_sum.get("mean_annual_return_fixed_pct", 0.0))
            - float(base_sum.get("mean_annual_return_fixed_pct", 0.0)),
            2,
        ),
        "cagr_comp_pct_delta": round(
            float(target_sum.get("cagr_comp_pct", 0.0)) - float(base_sum.get("cagr_comp_pct", 0.0)),
            2,
        ),
        "max_dd_comp_pct_delta": round(
            float(target_sum.get("max_dd_pct_compounding", 0.0))
            - float(base_sum.get("max_dd_pct_compounding", 0.0)),
            2,
        ),
    }


def run_switching_mechanism_meta_backtest(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    daily_df_cost15x: pd.DataFrame | None = None,
    frozen_cols: list[str] | None = None,
    frozen_w0: dict[str, float] | None = None,
    **p11_kwargs: Any,
) -> dict[str, Any]:
    """Compare 4 switching mechanisms on the exact same daily sleeve return panel."""
    p11_res = simulate_phase11_champion_challenger_exp3(
        daily_df=daily_df,
        roster_schedule=roster_schedule,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_df_cost15x,
        **p11_kwargs,
    )

    p10_keys = (
        "eta",
        "target_ann_vol",
        "max_scale",
        "obs_per_year_est",
        "min_w_floor",
        "max_w_cap",
        "reversion_alpha",
        "pause_next_day_thresh",
        "initial_cap",
    )
    p10_kw = {k: p11_kwargs[k] for k in p10_keys if k in p11_kwargs}
    p10_res = simulate_phase10_wfo_cov_exp3(
        daily_df=daily_df,
        roster_schedule=roster_schedule,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        sleeve_classes=sleeve_classes,
        **p10_kw,
    )

    if frozen_cols is not None and frozen_w0 is not None:
        init_cols = list(frozen_cols)
        init_w0 = dict(frozen_w0)
    elif roster_schedule:
        first_sched = sorted(roster_schedule, key=lambda x: int(x[0]))[0]
        init_cols = list(first_sched[1])
        init_w0 = dict(first_sched[2])
    else:
        init_cols = []
        init_w0 = {}

    frozen_sched = (
        [(int(daily_df.index[0]), init_cols, init_w0)]
        if (not daily_df.empty and init_cols)
        else []
    )
    frozen_kw = dict(p11_kwargs)
    frozen_kw["enable_intra_year_challenger_swap"] = False
    frozen_res = simulate_phase11_champion_challenger_exp3(
        daily_df=daily_df,
        roster_schedule=frozen_sched,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_df_cost15x,
        **frozen_kw,
    )

    naive_keys = ("target_ann_vol", "max_scale", "obs_per_year_est", "pause_next_day_thresh", "initial_cap")
    naive_kw = {k: p11_kwargs[k] for k in naive_keys if k in p11_kwargs}
    naive_res = _simulate_phase11_naive_greedy_switcher(
        daily_df=daily_df,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        **naive_kw,
    )

    # Evaluate forward 126-day Challenger-vs-Champion win rate strictly after each swap
    day_ids = daily_df.index.to_numpy(np.int64)
    day_pos = {int(d): i for i, d in enumerate(day_ids)}
    n_days = len(day_ids)
    wins = 0
    evaluated = 0
    for prop in p11_res["promotion_proposals"]:
        if prop.get("status") != "SHADOW_PROMOTED_PAPER_ONLY":
            continue
        t_idx = day_pos.get(int(prop["day_id"]))
        if t_idx is None or t_idx + 126 > n_days:
            continue
        champ = prop["demoted_champion"]
        chall = prop["promoted_challenger"]
        if champ not in daily_df.columns or chall not in daily_df.columns:
            continue
        fwd_champ = float(daily_df[champ].iloc[t_idx : t_idx + 126].fillna(0.0).sum())
        fwd_chall = float(daily_df[chall].iloc[t_idx : t_idx + 126].fillna(0.0).sum())
        evaluated += 1
        if fwd_chall > fwd_champ:
            wins += 1
    win_rate = round(float(wins / evaluated), 4) if evaluated > 0 else None

    s11 = p11_res["summary"]
    s10 = p10_res["summary"]
    sfr = frozen_res["summary"]
    snv = naive_res["summary"]

    uplift_frozen = _uplift_dict(s11, sfr)
    uplift_naive = _uplift_dict(s11, snv)
    uplift_p10 = _uplift_dict(s11, s10)

    beats_frozen = uplift_frozen["sharpe_delta"] > 0.0
    beats_naive = uplift_naive["sharpe_delta"] > 0.0
    if beats_frozen and beats_naive:
        meta_verdict = "PASS_CHAMPION_CHALLENGER_DOMINATES"
    elif beats_frozen or beats_naive:
        meta_verdict = "PARTIAL_UPLIFT"
    else:
        meta_verdict = "CONTROL_SUPERIOR"

    variants = {
        "PHASE11_CHAMPION_CHALLENGER_EXP3": p11_res,
        "PHASE10_WFO_COV_EXP3": p10_res,
        "PHASE11_FROZEN_CHAMPIONS_CONTROL": frozen_res,
        "PHASE11_NAIVE_GREEDY_SWITCHER": naive_res,
    }
    return {
        "variants": variants,
        "comparison_table": {name: res["summary"] for name, res in variants.items()},
        "challenger_promotion_win_rate": win_rate,
        "challenger_promotion_wins": wins,
        "challenger_promotion_evaluated": evaluated,
        "uplift_vs_frozen": uplift_frozen,
        "uplift_vs_naive_switcher": uplift_naive,
        "uplift_vs_phase10": uplift_p10,
        "meta_verdict": meta_verdict,
    }
