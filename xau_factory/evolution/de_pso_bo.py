"""Continuous local neighborhood optimizers: Differential Evolution (DE), PSO, and Random-TPE Surrogate.

Used to refine continuous hyperparameters (sl_param, tp_r, be_trigger_r, trail_mult)
strictly inside Discovery + penalize sharp isolated peaks in favor of flat stable plateaus!
"""

from __future__ import annotations

import copy
import random
from typing import Callable

import numpy as np


def differential_evolution_refine(
    eval_fn: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    pop_size: int = 16,
    generations: int = 6,
    seed: int = 42,
    f_weight: float = 0.6,
    cr: float = 0.75,
) -> tuple[np.ndarray, float, int]:
    """Bounded DE/rand/1/bin optimizer returning (best_vec, best_score, n_evals)."""
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)

    pop = lo + rng.random((pop_size, dim)) * (hi - lo)
    scores = np.array([eval_fn(ind) for ind in pop], dtype=np.float64)
    evals = pop_size

    for _ in range(generations):
        for i in range(pop_size):
            idxs = [j for j in range(pop_size) if j != i]
            a, b, c = rng.choice(idxs, size=3, replace=False)
            mutant = np.clip(pop[a] + f_weight * (pop[b] - pop[c]), lo, hi)
            cross = rng.random(dim) < cr
            cross[rng.integers(0, dim)] = True
            trial = np.where(cross, mutant, pop[i])
            sc = eval_fn(trial)
            evals += 1
            if sc > scores[i]:
                pop[i] = trial
                scores[i] = sc

    bi = int(np.argmax(scores))
    return pop[bi].copy(), float(scores[bi]), evals


def pso_refine(
    eval_fn: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    n_particles: int = 14,
    iters: int = 5,
    seed: int = 99,
) -> tuple[np.ndarray, float, int]:
    """Particle Swarm Optimization returning (best_vec, best_score, n_evals)."""
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo

    x = lo + rng.random((n_particles, dim)) * span
    v = rng.normal(0.0, 0.15, size=(n_particles, dim)) * span
    pbest_x = x.copy()
    pbest_s = np.array([eval_fn(ind) for ind in x], dtype=np.float64)
    evals = n_particles
    gi = int(np.argmax(pbest_s))
    gbest_x = pbest_x[gi].copy()
    gbest_s = float(pbest_s[gi])

    for _ in range(iters):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        v = 0.65 * v + 1.4 * r1 * (pbest_x - x) + 1.4 * r2 * (gbest_x - x)
        x = np.clip(x + v, lo, hi)
        for i in range(n_particles):
            sc = eval_fn(x[i])
            evals += 1
            if sc > pbest_s[i]:
                pbest_s[i] = sc
                pbest_x[i] = x[i].copy()
                if sc > gbest_s:
                    gbest_s = sc
                    gbest_x = x[i].copy()
    return gbest_x, gbest_s, evals
