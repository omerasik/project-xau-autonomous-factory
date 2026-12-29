"""Phase 12 Recovery-Aware Champion-Challenger Engine & Fresh-Account Evaluator.

Addresses the Drawdown-Lock Starvation Trap observed in Phase 11 (where a cumulative
2004-2026 peak drawdown kept risk scaling pinned near 1.3x-2.1x throughout 2024-2026)
while remaining 100% strictly causal (prefix-invariant `atol=1e-12`), zero artificial
daily loss clipping, and strictly PAPER_ONLY.

Additions over Phase 11:
  - `_comp_dd_multiplier_p12`: smooth proportional DD brake with causal Recovery Unlock
    when drawdown is moderate-elevated (0.040 < DD <= 0.082), trailing 63d return is
    positive (> 0.004), and short-term vol ratio is calm (<= 1.15).
  - `_apply_class_risk_cap`: exact iterative water-filling cap across asset classes
    (applied only when >= 4 active classes exist).
  - `simulate_phase12_recovery_champion_challenger`: optional `fresh_dd_reset_day_id`
    to model opening a fresh $100k account without losing causal sleeve history.
  - `evaluate_fresh_account_windows`: side-by-side fresh vs cumulative evaluation with
    static & trailing rolling Prop-Firm challenge pass rates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from xau_factory.adaptive.phase11_engine import (
    ChampionChallengerGovernance,
    _max_abs_corr_against_retained,
    _sharpe_from_slice,
)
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
from xau_factory.portfolio.prop_portfolio import run_rolling_prop_challenge

NS_PER_DAY = 86_400_000_000_000


def _base_comp_dd_multiplier_p12(cur_dd: float) -> float:
    """Base strictly causal proportional compounding-DD brake."""
    if cur_dd <= 0.028:
        return 1.0
    if cur_dd <= 0.058:
        return 1.0 - (cur_dd - 0.028) / 0.030 * 0.58  # 1.00 -> 0.42
    if cur_dd <= 0.078:
        return 0.42 - (cur_dd - 0.058) / 0.020 * 0.22  # 0.42 -> 0.20
    return 0.20


def _comp_dd_multiplier_p12(
    cur_dd: float,
    trailing_63d_ret: float,
    realized_vol_ratio: float,
    enable_recovery_unlock: bool = True,
) -> float:
    """Causal compounding-DD multiplier with optional Recovery Unlock."""
    base_mult = _base_comp_dd_multiplier_p12(cur_dd)
    if (
        enable_recovery_unlock
        and 0.040 < cur_dd <= 0.082
        and trailing_63d_ret > 0.004
        and realized_vol_ratio <= 1.15
    ):
        unlock = min(0.28, 0.12 + 4.0 * max(0.0, trailing_63d_ret - 0.004))
        return float(min(0.82, base_mult + unlock))
    return float(base_mult)


def _apply_class_risk_cap(
    w: np.ndarray,
    classes: list[str],
    max_class_weight: float = 0.32,
) -> np.ndarray:
    """Iterative water-filling cap ensuring no single asset class exceeds `max_class_weight`.

    Applied only when >= 4 distinct active classes have positive weight so the cap
    remains mathematically feasible without distorting narrow portfolios.
    """
    out = np.array(w, dtype=np.float64, copy=True)
    tot = float(np.sum(out))
    if tot <= 1e-12 or max_class_weight >= 1.0:
        return out
    out /= tot

    active_idx = np.flatnonzero(out > 1e-12)
    if active_idx.size == 0:
        return out

    active_classes = sorted({classes[int(i)] for i in active_idx})
    if len(active_classes) < 4:
        return out

    # Ensure cap is feasible given number of active classes
    cap = max(float(max_class_weight), 1.0 / float(len(active_classes)) + 1e-9)
    cls_to_members: dict[str, np.ndarray] = {
        cl: np.array([int(i) for i in active_idx if classes[int(i)] == cl], dtype=np.int64)
        for cl in active_classes
    }

    capped: set[str] = set()
    for _ in range(15):
        excess = 0.0
        changed = False
        for cl in active_classes:
            if cl in capped:
                continue
            members = cls_to_members[cl]
            cw = float(np.sum(out[members]))
            if cw > cap + 1e-12:
                out[members] *= cap / cw
                excess += cw - cap
                capped.add(cl)
                changed = True
        if not changed or excess <= 1e-12:
            break
        free_classes = [cl for cl in active_classes if cl not in capped]
        if not free_classes:
            break
        free_idx = np.concatenate([cls_to_members[cl] for cl in free_classes])
        free_sum = float(np.sum(out[free_idx]))
        if free_sum <= 1e-12:
            break
        out[free_idx] *= (free_sum + excess) / free_sum

    s_final = float(np.sum(out))
    if s_final > 1e-12:
        out /= s_final
    return out


def _empty_p12_result(max_class_weight: float = 0.32) -> dict[str, Any]:
    out = _empty_p7_result(include_cash=False)
    out.update({
        "regime_prob_history": np.zeros((0, 5), dtype=np.float64),
        "regime_names": dict(PROB_REGIME_NAMES),
        "decay_hazard_mean_history": np.zeros(0, dtype=np.float64),
        "promotion_proposals": [],
        "challenger_swaps": 0,
        "recovery_unlock_days": 0,
        "max_class_weight": float(max_class_weight),
    })
    return out


def simulate_phase12_recovery_champion_challenger(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    daily_df_cost15x: pd.DataFrame | None = None,
    enable_intra_year_challenger_swap: bool = True,
    review_step_days: int = 252,
    max_corr: float = 0.28,
    eta: float = 5.0,
    target_ann_vol: float = 0.282,
    max_scale: float = 6.5,
    obs_per_year_est: float = 330.0,
    min_w_floor: float = 0.005,
    max_w_cap: float = 0.28,
    reversion_alpha: float = 0.005,
    pause_next_day_thresh: float | None = -0.03,
    decay_weight_damp: float = 0.08,
    crisis_throttle_strength: float = 0.15,
    max_class_weight: float = 0.32,
    enable_recovery_unlock: bool = True,
    fresh_dd_reset_day_id: int | None = None,
    initial_cap: float = 100_000.0,
) -> dict[str, Any]:
    """Flagship Phase 12 router with recovery-aware DD unlock, class risk cap & Champion-Challenger Arena."""
    cols = list(daily_df.columns)
    if daily_df.empty or not cols or not roster_schedule:
        return _empty_p12_result(max_class_weight=max_class_weight)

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
    recovery_unlock_days = 0

    eq_comp = 1.0
    pk_comp = 1.0
    paused_days = 0
    skip_next = False
    did_fresh_reset = False
    target_daily_vol = target_ann_vol / math.sqrt(obs_per_year_est)
    step = max(int(review_step_days), 1)

    for t in range(n_days):
        # Optional fresh $100k account equity/DD reset while preserving causal sleeve history
        if (
            fresh_dd_reset_day_id is not None
            and not did_fresh_reset
            and int(day_ids[t]) >= int(fresh_dd_reset_day_id)
        ):
            eq_comp = 1.0
            pk_comp = 1.0
            skip_next = False
            did_fresh_reset = True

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

        # 2. Annual WFO roster transition (50/50 retained blend)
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
            p_end = max(0, t - 5)
            lo126 = max(0, t - 126)
            lo63 = max(0, t - 63)

            worst_champ: tuple[float, float, int] | None = None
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
                    if float(np.sum(rk_p)) <= 0.0:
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
                        notes="Phase 12 intra-year purged Champion-Challenger Arena shadow swap.",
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

        # 4. Daily effective weights: macro tilt + decay damping + asset-class risk cap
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
            w_eff = _apply_class_risk_cap(w_eff / sw, classes, max_class_weight=max_class_weight)
        w_hist[t] = w_eff

        # 5. Volatility target, macro multiplier, regime crisis throttle, & recovery-aware DD brake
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

            trailing_63d_ret = float(np.sum(port_ret[max(0, t - 63) : t])) if t >= 20 else 0.0
            if t >= 40:
                sd21 = float(np.std(port_ret[t - 21 : t], ddof=1))
                sd126 = float(np.std(port_ret[max(0, t - 126) : t], ddof=1))
                realized_vol_ratio = (sd21 / sd126) if sd126 > 1e-12 else 1.0
            else:
                realized_vol_ratio = 1.0

            base_dd_mult = _base_comp_dd_multiplier_p12(cur_dd_comp)
            dd_mult = _comp_dd_multiplier_p12(
                cur_dd_comp,
                trailing_63d_ret,
                realized_vol_ratio,
                enable_recovery_unlock=enable_recovery_unlock,
            )
            if dd_mult > base_dd_mult + 1e-9:
                recovery_unlock_days += 1

            eff_scale = vol_scale * macro_mult * crisis_mult * dd_mult
            scales[t] = eff_scale

            if skip_next:
                port_ret[t] = 0.0
                paused_days += 1
                skip_next = False
            else:
                # Zero artificial daily loss clipping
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
    summary["recovery_unlock_days"] = int(recovery_unlock_days)
    summary["max_class_weight"] = float(max_class_weight)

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
        "recovery_unlock_days": int(recovery_unlock_days),
        "max_class_weight": float(max_class_weight),
    }


def _slice_window_metrics(rets: np.ndarray, dids: np.ndarray, scales: np.ndarray) -> dict[str, Any]:
    if rets.size < 5:
        return {
            "n_days": int(rets.size),
            "elapsed_years": 0.0,
            "total_return_pct": 0.0,
            "mean_ann_pct": 0.0,
            "sharpe_ddof1": 0.0,
            "max_dd_pct_compounding": 0.0,
            "worst_day_pct": 0.0,
            "mean_scale": 0.0,
            "prop_challenge_static": {"n_challenges": 0, "p1_pass_rate_pct": 0.0, "p1_p2_pass_rate_pct": 0.0},
            "prop_challenge_trailing": {"n_challenges": 0, "p1_pass_rate_pct": 0.0, "p1_p2_pass_rate_pct": 0.0},
        }
    elapsed = max((int(dids[-1]) - int(dids[0]) + 1) / 365.25, 1.0 / 365.25)
    obs = len(rets) / elapsed
    sd = float(np.std(rets, ddof=1))
    sh = float(np.mean(rets) / sd * math.sqrt(obs)) if sd > 1e-12 else 0.0
    tot = float(np.sum(rets) * 100.0)
    cdd = compute_compounding_dd_metrics(rets)
    return {
        "n_days": int(rets.size),
        "elapsed_years": round(elapsed, 3),
        "total_return_pct": round(tot, 2),
        "mean_ann_pct": round(tot / elapsed, 2),
        "sharpe_ddof1": round(sh, 4),
        "max_dd_pct_compounding": float(cdd["max_dd_pct_compounding"]),
        "worst_day_pct": round(float(np.min(rets) * 100.0), 2),
        "mean_scale": round(float(np.mean(scales)), 3),
        "prop_challenge_static": run_rolling_prop_challenge(rets, trailing=False),
        "prop_challenge_trailing": run_rolling_prop_challenge(rets, trailing=True),
    }


def evaluate_fresh_account_windows(
    daily_df: pd.DataFrame,
    roster_schedule: list[tuple[int, list[str], dict[str, float]]],
    active_start_days: dict[str, int],
    macro_df_causal: pd.DataFrame | None,
    sleeve_classes: dict[str, str],
    daily_df_cost15x: pd.DataFrame | None = None,
    start_dates: tuple[str, ...] = ("2022-01-01", "2024-01-01"),
    **sim_kwargs: Any,
) -> dict[str, Any]:
    """Compare fresh $100k accounts opened at `start_dates` against cumulative DD-carried path."""
    base_kw = dict(sim_kwargs)
    base_kw.pop("fresh_dd_reset_day_id", None)
    cum_res = simulate_phase12_recovery_champion_challenger(
        daily_df=daily_df,
        roster_schedule=roster_schedule,
        active_start_days=active_start_days,
        macro_df_causal=macro_df_causal,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_df_cost15x,
        fresh_dd_reset_day_id=None,
        **base_kw,
    )
    cum_dids = cum_res["day_ids"]
    cum_rets = cum_res["daily_returns"]
    cum_scales = cum_res["scales"]

    windows: dict[str, Any] = {}
    for sd_str in start_dates:
        reset_did = int(pd.Timestamp(sd_str, tz="UTC").value // NS_PER_DAY)
        fresh_res = simulate_phase12_recovery_champion_challenger(
            daily_df=daily_df,
            roster_schedule=roster_schedule,
            active_start_days=active_start_days,
            macro_df_causal=macro_df_causal,
            sleeve_classes=sleeve_classes,
            daily_df_cost15x=daily_df_cost15x,
            fresh_dd_reset_day_id=reset_did,
            **base_kw,
        )
        m_fresh = fresh_res["day_ids"] >= reset_did
        m_cum = cum_dids >= reset_did
        windows[sd_str] = {
            "reset_day_id": reset_did,
            "fresh_account": _slice_window_metrics(
                fresh_res["daily_returns"][m_fresh],
                fresh_res["day_ids"][m_fresh],
                fresh_res["scales"][m_fresh],
            ),
            "cumulative_dd_carried": _slice_window_metrics(
                cum_rets[m_cum],
                cum_dids[m_cum],
                cum_scales[m_cum],
            ),
            "fresh_daily_returns": fresh_res["daily_returns"][m_fresh].tolist(),
            "fresh_day_ids": fresh_res["day_ids"][m_fresh].tolist(),
        }
    return windows
