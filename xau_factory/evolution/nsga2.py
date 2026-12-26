"""NSGA-II multi-objective Pareto ranking & crowding distance selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class CandidateScore:
    genome_id: str
    objectives: tuple[float, ...]   # ALL MAXIMIZED: (wfa_ann_r, oos_sharpe, -max_dd_r, consistency, stability)
    payload: dict[str, Any]


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    ge = True
    gt = False
    for xa, xb in zip(a, b):
        if xa < xb:
            ge = False
            break
        if xa > xb:
            gt = True
    return ge and gt


def fast_non_dominated_sort(pop: list[CandidateScore]) -> list[list[int]]:
    n = len(pop)
    dom_set: list[list[int]] = [[] for _ in range(n)]
    dom_cnt = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(pop[p].objectives, pop[q].objectives):
                dom_set[p].append(q)
            elif _dominates(pop[q].objectives, pop[p].objectives):
                dom_cnt[p] += 1
        if dom_cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dom_set[p]:
                dom_cnt[q] -= 1
                if dom_cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distance(pop: list[CandidateScore], front: list[int]) -> dict[int, float]:
    dist = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist
    m = len(pop[front[0]].objectives)
    for k in range(m):
        sf = sorted(front, key=lambda idx: pop[idx].objectives[k])
        dist[sf[0]] = float("inf")
        dist[sf[-1]] = float("inf")
        lo = pop[sf[0]].objectives[k]
        hi = pop[sf[-1]].objectives[k]
        span = hi - lo
        if span <= 1e-12:
            continue
        for j in range(1, len(sf) - 1):
            dist[sf[j]] += (pop[sf[j + 1]].objectives[k] - pop[sf[j - 1]].objectives[k]) / span
    return dist


def nsga2_select(pop: list[CandidateScore], k: int) -> list[CandidateScore]:
    if len(pop) <= k:
        return list(pop)
    fronts = fast_non_dominated_sort(pop)
    selected: list[CandidateScore] = []
    for f in fronts:
        if len(selected) + len(f) <= k:
            selected.extend(pop[i] for i in f)
        else:
            cd = crowding_distance(pop, f)
            f_sorted = sorted(f, key=lambda i: cd[i], reverse=True)
            rem = k - len(selected)
            selected.extend(pop[i] for i in f_sorted[:rem])
            break
    return selected
