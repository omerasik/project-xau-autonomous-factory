"""Causal Double-ML Attribution & Invariant Symbolic Formula Discovery Engine.

Provides:
1. `causal_double_ml_attribution`: chronological purged cross-fitted Ridge Double-ML
   (Chernozhukov et al.) with HC1 robust standard errors and Peters-Buhlmann IRM
   sub-environment invariance scoring to separate genuine structural drivers from
   regime-confounded correlations.
2. `discover_symbolic_causal_formulas`: genetic programming over `xau_factory.genome.symbolic`
   ASTs scored by Invariant Causal Information Coefficient across 4 chronological
   sub-environments, validated via Double-ML attribution.
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

import numpy as np
from scipy import stats

from xau_factory.genome.symbolic import (
    ExprNode,
    crossover_expr,
    eval_expr,
    mutate_expr,
    random_expr,
)


def _ridge_fit_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
) -> np.ndarray:
    """Fold-safe standardized Ridge regression with intercept."""
    n_tr, p = x_tr.shape
    y_mean = float(np.mean(y_tr))
    if p == 0 or n_tr < 3:
        return np.full(len(x_val), y_mean, dtype=np.float64)

    x_mean = np.mean(x_tr, axis=0)
    x_std = np.std(x_tr, axis=0, ddof=0)
    keep = x_std > 1e-10
    if not np.any(keep):
        return np.full(len(x_val), y_mean, dtype=np.float64)

    xs_tr = (x_tr[:, keep] - x_mean[keep]) / x_std[keep]
    xs_val = (x_val[:, keep] - x_mean[keep]) / x_std[keep]
    pk = xs_tr.shape[1]

    alpha = max(1e-2, 0.05 * pk) if n_tr > 4 * pk else max(1.0, 0.5 * pk)
    gram = xs_tr.T @ xs_tr
    gram.flat[:: pk + 1] += alpha
    rhs = xs_tr.T @ (y_tr - y_mean)
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return y_mean + xs_val @ beta


def _ols_simple_hc1(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Simple OLS slope with intercept and HC1 heteroskedasticity-robust SE and t-stat."""
    n = len(x)
    if n < 4:
        return 0.0, 1.0, 0.0
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    xc = x - xm
    yc = y - ym
    denom = float(np.dot(xc, xc))
    if denom <= 1e-18:
        return 0.0, 1.0, 0.0
    beta = float(np.dot(xc, yc) / denom)
    eps = yc - beta * xc
    meat = float(np.dot(xc * eps, xc * eps))
    var_hc1 = (float(n) / max(n - 2, 1)) * meat / max(denom * denom, 1e-24)
    se = math.sqrt(max(var_hc1, 1e-24))
    t_stat = float(beta / se)
    return beta, se, t_stat


def causal_double_ml_attribution(
    treatment_signal: np.ndarray,
    forward_returns: np.ndarray,
    confounders: np.ndarray,
    confounder_names: Sequence[str] = (),
    n_folds: int = 5,
) -> dict[str, Any]:
    """Estimate causal treatment effect via purged chronological Ridge Double-ML.

    Orthogonalizes both `T` and `Y` against confounders `W` out-of-fold with purge gaps
    between train and validation blocks, computes HC1-robust inference on `(T_res, Y_res)`,
    and scores Peters-Buhlmann environmental invariance across 4 chronological chunks.
    """
    t_raw = np.asarray(treatment_signal, dtype=np.float64).ravel()
    y_raw = np.asarray(forward_returns, dtype=np.float64).ravel()
    w_raw = np.asarray(confounders, dtype=np.float64)
    if w_raw.ndim == 1:
        w_raw = w_raw.reshape(-1, 1)

    n_all = min(len(t_raw), len(y_raw), w_raw.shape[0])
    if n_all == 0:
        return _empty_dml_result(confounder_names)

    t_raw = t_raw[:n_all]
    y_raw = y_raw[:n_all]
    w_raw = w_raw[:n_all]

    valid = np.isfinite(t_raw) & np.isfinite(y_raw)
    if w_raw.shape[1] > 0:
        valid &= np.all(np.isfinite(w_raw), axis=1)

    t_vec = t_raw[valid]
    y_vec = y_raw[valid]
    w_mat = w_raw[valid]
    n = len(t_vec)

    k_folds = max(2, int(n_folds))
    if n < max(30, k_folds * 4) or float(np.std(t_vec)) <= 1e-12 or float(np.std(y_vec)) <= 1e-12:
        return _empty_dml_result(confounder_names, n_obs=n)

    raw_beta, _raw_se, raw_t_stat = _ols_simple_hc1(t_vec, y_vec)

    edges = np.linspace(0, n, k_folds + 1, dtype=int)
    purge = max(1, min(5, n // (k_folds * 10)))

    t_res = np.empty(n, dtype=np.float64)
    y_res = np.empty(n, dtype=np.float64)
    all_idx = np.arange(n)

    for f in range(k_folds):
        s, e = int(edges[f]), int(edges[f + 1])
        val_mask = (all_idx >= s) & (all_idx < e)
        tr_mask = (all_idx < s - purge) | (all_idx >= e + purge)
        if int(np.sum(tr_mask)) < max(10, w_mat.shape[1] + 2):
            tr_mask = ~val_mask

        t_hat = _ridge_fit_predict(w_mat[tr_mask], t_vec[tr_mask], w_mat[val_mask])
        y_hat = _ridge_fit_predict(w_mat[tr_mask], y_vec[tr_mask], w_mat[val_mask])
        t_res[val_mask] = t_vec[val_mask] - t_hat
        y_res[val_mask] = y_vec[val_mask] - y_hat

    # Out-of-fold R^2 explained by confounders
    t_var = float(np.sum((t_vec - float(np.mean(t_vec))) ** 2))
    y_var = float(np.sum((y_vec - float(np.mean(y_vec))) ** 2))
    r2_t = 1.0 - float(np.dot(t_res, t_res)) / max(t_var, 1e-18)
    r2_y = 1.0 - float(np.dot(y_res, y_res)) / max(y_var, 1e-18)

    # Partial-out Neyman-orthogonal causal slope & HC1 robust variance
    denom = float(np.dot(t_res, t_res))
    if denom <= 1e-18:
        theta_causal = 0.0
        se_robust = 1.0
        t_stat = 0.0
        p_value = 1.0
    else:
        theta_causal = float(np.dot(t_res, y_res) / denom)
        eps = y_res - theta_causal * t_res
        meat = float(np.dot(t_res * eps, t_res * eps))
        var_hc1 = (float(n) / max(n - 2, 1)) * meat / max(denom * denom, 1e-24)
        se_robust = math.sqrt(max(var_hc1, 1e-24))
        t_stat = float(theta_causal / se_robust)
        p_value = float(2.0 * stats.norm.sf(abs(t_stat)))

    if theta_causal * raw_beta > 0.0 and abs(raw_beta) > 1e-12:
        retention_ratio = float(abs(theta_causal) / max(abs(raw_beta), 1e-12))
    else:
        retention_ratio = 0.0

    # Peters-Buhlmann environmental invariance across 4 chronological sub-environments
    env_edges = np.linspace(0, n, 5, dtype=int)
    env_thetas: list[float] = []
    for e_idx in range(4):
        es, ee = int(env_edges[e_idx]), int(env_edges[e_idx + 1])
        if ee - es < 8:
            continue
        te = t_res[es:ee]
        ye = y_res[es:ee]
        de = float(np.dot(te, te))
        if de > 1e-12:
            env_thetas.append(float(np.dot(te, ye) / de))

    if len(env_thetas) >= 2 and abs(theta_causal) > 1e-12:
        et = np.asarray(env_thetas, dtype=np.float64)
        sign_match = float(np.mean(np.sign(et) == np.sign(theta_causal)))
        mean_abs = float(abs(np.mean(et)))
        std_et = float(np.std(et, ddof=1)) if len(et) > 1 else 0.0
        stability = 1.0 / (1.0 + std_et / (mean_abs + 1e-12))
        env_invariance_score = float(np.clip(0.55 * sign_match + 0.45 * stability, 0.0, 1.0))
    else:
        env_invariance_score = 0.0

    if abs(t_stat) >= 2.0 and retention_ratio >= 0.35 and env_invariance_score >= 0.50:
        mechanism = "GENUINE_STRUCTURAL_DRIVER"
    elif abs(raw_t_stat) >= 2.0 and (abs(t_stat) < 2.0 or retention_ratio < 0.35):
        mechanism = "CONFOUNDED_BY_REGIME"
    else:
        mechanism = "NOISE"

    return {
        "raw_beta": round(raw_beta, 6),
        "raw_t_stat": round(raw_t_stat, 4),
        "theta_causal": round(theta_causal, 6),
        "se_robust": round(se_robust, 6),
        "t_stat": round(t_stat, 4),
        "p_value": float(p_value),
        "retention_ratio": round(retention_ratio, 4),
        "env_invariance_score": round(env_invariance_score, 4),
        "env_thetas": [round(float(v), 6) for v in env_thetas],
        "confounder_r2_t": round(float(np.clip(r2_t, 0.0, 1.0)), 4),
        "confounder_r2_y": round(float(np.clip(r2_y, 0.0, 1.0)), 4),
        "confounder_names": list(confounder_names),
        "n_obs": int(n),
        "causal_mechanism": mechanism,
    }


def _empty_dml_result(confounder_names: Sequence[str] = (), n_obs: int = 0) -> dict[str, Any]:
    return {
        "raw_beta": 0.0,
        "raw_t_stat": 0.0,
        "theta_causal": 0.0,
        "se_robust": 1.0,
        "t_stat": 0.0,
        "p_value": 1.0,
        "retention_ratio": 0.0,
        "env_invariance_score": 0.0,
        "env_thetas": [],
        "confounder_r2_t": 0.0,
        "confounder_r2_y": 0.0,
        "confounder_names": list(confounder_names),
        "n_obs": int(n_obs),
        "causal_mechanism": "NOISE",
    }


def _sanitize_terminals(node: ExprNode, terminals: tuple[str, ...], term_set: set[str], rng: random.Random) -> ExprNode:
    """Ensure mutated/crossed AST leaves stay strictly inside available feature keys."""
    if node.kind == "feat" and node.value not in term_set:
        node.value = rng.choice(terminals)
    if node.left is not None:
        _sanitize_terminals(node.left, terminals, term_set, rng)
    if node.right is not None:
        _sanitize_terminals(node.right, terminals, term_set, rng)
    return node


def _build_lagged_return_confounders(y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build minimal strictly lagged trend & volatility confounders from returns alone."""
    n = len(y)
    yc = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    lag1 = np.zeros(n, dtype=np.float64)
    if n > 1:
        lag1[1:] = yc[:-1]
    abs_lag1 = np.abs(lag1)

    cs1 = np.concatenate(([0.0], np.cumsum(lag1)))
    cs2 = np.concatenate(([0.0], np.cumsum(lag1 * lag1)))

    trend5 = np.zeros(n, dtype=np.float64)
    vol20 = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    lo5 = np.maximum(0, idx - 4)
    cnt5 = (idx - lo5 + 1).astype(np.float64)
    trend5 = (cs1[idx + 1] - cs1[lo5]) / cnt5

    lo20 = np.maximum(0, idx - 19)
    cnt20 = (idx - lo20 + 1).astype(np.float64)
    m20 = (cs1[idx + 1] - cs1[lo20]) / cnt20
    v20 = np.maximum((cs2[idx + 1] - cs2[lo20]) / cnt20 - m20 * m20, 0.0)
    vol20 = np.sqrt(v20)

    w = np.column_stack([lag1, abs_lag1, trend5, vol20])
    return w, ["ret_lag1", "abs_ret_lag1", "lag_trend5", "lag_vol20"]


def _spearman_rank_z(x: np.ndarray) -> np.ndarray | None:
    if len(x) < 6:
        return None
    if float(np.std(x)) <= 1e-12:
        return None
    rk = stats.rankdata(x, method="average").astype(np.float64)
    rk -= float(np.mean(rk))
    norm = float(np.linalg.norm(rk))
    if norm <= 1e-12:
        return None
    return rk / norm


def _tournament_select(scored: list[tuple[float, ExprNode]], rng: random.Random, k: int = 3) -> ExprNode:
    sample = rng.sample(scored, k=min(k, len(scored)))
    sample.sort(key=lambda pair: pair[0], reverse=True)
    return sample[0][1]


def discover_symbolic_causal_formulas(
    feats: dict[str, np.ndarray],
    forward_returns: np.ndarray,
    confounders: np.ndarray | None = None,
    pop_size: int = 40,
    generations: int = 6,
    parsimony_coeff: float = 0.012,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Evolve symbolic AST signals maximizing Invariant Causal Information Coefficient.

    Uses `xau_factory.genome.symbolic` AST operators over strictly the supplied discovery
    feature dict, evaluates rank IC consistency across 4 chronological sub-environments,
    and validates top unique evolved formulas with `causal_double_ml_attribution`.
    """
    y_all = np.asarray(forward_returns, dtype=np.float64).ravel()
    n = len(y_all)
    if n < 40 or not feats:
        return []

    terminals = tuple(k for k, v in feats.items() if len(v) == n)
    if not terminals:
        return []
    term_set = set(terminals)

    clean_feats: dict[str, np.ndarray] = {
        k: np.nan_to_num(np.asarray(feats[k], dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        for k in terminals
    }

    valid_y = np.isfinite(y_all)
    valid_idx = np.flatnonzero(valid_y)
    if len(valid_idx) < 40:
        return []

    # Prepare 4 chronological sub-environments (precompute target rank-unit vectors once)
    env_edges = np.linspace(0, len(valid_idx), 5, dtype=int)
    env_data: list[tuple[np.ndarray, np.ndarray]] = []
    for e_i in range(4):
        es, ee = int(env_edges[e_i]), int(env_edges[e_i + 1])
        idx_e = valid_idx[es:ee]
        yz = _spearman_rank_z(y_all[idx_e])
        if yz is not None:
            env_data.append((idx_e, yz))
    if len(env_data) < 2:
        return []

    if confounders is None:
        w_mat, w_names = _build_lagged_return_confounders(y_all)
    else:
        w_mat = np.asarray(confounders, dtype=np.float64)
        if w_mat.ndim == 1:
            w_mat = w_mat.reshape(-1, 1)
        w_names = [f"w_{i}" for i in range(w_mat.shape[1])]

    rng = random.Random(int(seed))
    eval_cache: dict[str, tuple[float, float, float, float, list[float], np.ndarray | None]] = {}

    def _score_tree(node: ExprNode) -> tuple[float, float, float, float, list[float], np.ndarray | None]:
        formula = node.to_formula()
        cached = eval_cache.get(formula)
        if cached is not None:
            return cached

        sig = np.nan_to_num(eval_expr(node, clean_feats, n), nan=0.0, posinf=0.0, neginf=0.0)
        sig_valid = sig[valid_idx]
        if float(np.std(sig_valid)) <= 1e-9:
            res = (-2.0, 0.0, 0.0, 0.0, [], None)
            eval_cache[formula] = res
            return res

        ics: list[float] = []
        for idx_e, yz in env_data:
            sz = _spearman_rank_z(sig[idx_e])
            if sz is None:
                res = (-2.0, 0.0, 0.0, 0.0, [], None)
                eval_cache[formula] = res
                return res
            ics.append(float(np.dot(sz, yz)))

        ic_arr = np.asarray(ics, dtype=np.float64)
        mean_ic = float(np.mean(ic_arr))
        min_env_ic = float(np.min(ic_arr))
        std_ic = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
        # Reward consistent positive signed IC across all chronological environments
        fitness = 0.55 * mean_ic + 0.45 * min_env_ic - 0.35 * std_ic - float(parsimony_coeff) * node.size()
        res = (float(fitness), mean_ic, min_env_ic, std_ic, [round(v, 4) for v in ics], sig)
        eval_cache[formula] = res
        return res

    # Seed initial population with raw terminals + random ASTs for fast convergence
    p_size = max(12, int(pop_size))
    population: list[ExprNode] = [ExprNode("feat", t) for t in terminals[: max(1, p_size // 3)]]
    while len(population) < p_size:
        population.append(random_expr(rng, max_depth=3, terminals=terminals))

    best_by_formula: dict[str, tuple[float, ExprNode, float, float, list[float], np.ndarray]] = {}
    n_gens = max(1, int(generations))
    n_elite = max(2, min(6, p_size // 8))

    for gen in range(n_gens):
        scored_pop: list[tuple[float, ExprNode]] = []
        for node in population:
            fit, m_ic, mn_ic, _s_ic, ics, sig = _score_tree(node)
            scored_pop.append((fit, node))
            if sig is not None:
                f_str = node.to_formula()
                prev = best_by_formula.get(f_str)
                if prev is None or fit > prev[0]:
                    best_by_formula[f_str] = (fit, node.clone(), m_ic, mn_ic, ics, sig)

        scored_pop.sort(key=lambda pair: pair[0], reverse=True)
        if gen == n_gens - 1:
            break

        next_pop: list[ExprNode] = []
        seen_elite: set[str] = set()
        for _fit, node in scored_pop:
            fs = node.to_formula()
            if fs not in seen_elite:
                seen_elite.add(fs)
                next_pop.append(node.clone())
                if len(next_pop) >= n_elite:
                    break

        while len(next_pop) < p_size:
            u = rng.random()
            if u < 0.50:
                pa = _tournament_select(scored_pop, rng)
                pb = _tournament_select(scored_pop, rng)
                child = crossover_expr(pa, pb, rng, max_depth=4)
                child = _sanitize_terminals(child, terminals, term_set, rng)
            elif u < 0.85:
                pa = _tournament_select(scored_pop, rng)
                child = mutate_expr(pa, rng, max_depth=4)
                child = _sanitize_terminals(child, terminals, term_set, rng)
            else:
                child = random_expr(rng, max_depth=3, terminals=terminals)
            next_pop.append(child)
        population = next_pop

    ranked = sorted(best_by_formula.items(), key=lambda kv: kv[1][0], reverse=True)[:12]
    results: list[dict[str, Any]] = []
    for f_str, (fit, node, m_ic, mn_ic, ics, sig) in ranked:
        dml = causal_double_ml_attribution(sig, y_all, w_mat, confounder_names=w_names)
        results.append(
            {
                "formula": f_str,
                "expr_dict": node.to_dict(),
                "depth": int(node.depth()),
                "size": int(node.size()),
                "fitness": round(float(fit), 5),
                "mean_ic": round(float(m_ic), 4),
                "min_env_ic": round(float(mn_ic), 4),
                "env_ics": ics,
                "env_invariance_score": dml["env_invariance_score"],
                "theta_causal": dml["theta_causal"],
                "raw_beta": dml["raw_beta"],
                "retention_ratio": dml["retention_ratio"],
                "t_stat": dml["t_stat"],
                "p_value": dml["p_value"],
                "causal_mechanism": dml["causal_mechanism"],
            }
        )
    return results
