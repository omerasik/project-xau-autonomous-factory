"""Causal Adaptive Market Intelligence: Mixture of Experts & Discounted Bandit Allocator.

Combines uncorrelated specialist strategies across regimes with an explicit
NO-TRADE / CASH gate whenever rolling realized expectancy <= 0.
Strictly causal: allocator weights at bar `t` update ONLY from trades closed strictly BEFORE `t`!
"""

from __future__ import annotations

import numpy as np

from xau_factory.backtest.models import TradeRecord


def causal_moe_equity(
    n_regimes: int,
    specialist_trades: dict[str, list[TradeRecord]],
    min_obs_per_regime: int = 8,
    decay: float = 0.96,
    allow_cash: bool = True,
) -> dict:
    """Walk chronologically through closed trades of candidate specialists.

    Before entering each trade in regime R, checks the exponentially weighted realized R
    of EVERY specialist in regime R from strictly EARLIER closed trades.
    Takes the trade ONLY if that specialist is the top-ranked positive specialist in regime R
    (or cash/NO-TRADE if none has positive rolling expectancy when allow_cash=True).
    """
    all_events: list[tuple[int, int, str, TradeRecord]] = []
    for name, trs in specialist_trades.items():
        for tr in trs:
            # Sort strictly by entry_ts_ns so decision happens at trade entry
            all_events.append((tr.entry_ts_ns, tr.exit_ts_ns, name, tr))
    all_events.sort(key=lambda x: (x[0], x[1], x[2]))

    # Track closed-trade history queue: (exit_ts_ns, specialist, regime, realized_r)
    pending_close: list[tuple[int, str, int, float]] = []
    ewma_sum: dict[tuple[str, int], float] = {}
    ewma_w: dict[tuple[str, int], float] = {}
    counts: dict[tuple[str, int], int] = {}

    selected_trades: list[TradeRecord] = []
    skipped_cash = 0
    skipped_not_best = 0
    active_end_ts = -1

    import heapq
    close_heap: list[tuple[int, str, int, float]] = []

    for ent_ts, ext_ts, name, tr in all_events:
        # Flush all trades strictly closed BEFORE this entry timestamp
        while close_heap and close_heap[0][0] <= ent_ts:
            _, s_name, s_reg, s_r = heapq.heappop(close_heap)
            key = (s_name, s_reg)
            ewma_sum[key] = ewma_sum.get(key, 0.0) * decay + s_r
            ewma_w[key] = ewma_w.get(key, 0.0) * decay + 1.0
            counts[key] = counts.get(key, 0) + 1

        # Push this trade's future close into heap for causal tracking of specialist skill
        heapq.heappush(close_heap, (ext_ts, name, tr.entry_regime, tr.realized_r))

        # Single-position portfolio guard (avoid overlapping risk > 1%)
        if ent_ts < active_end_ts:
            continue

        rg = tr.entry_regime
        # Determine best specialist in regime rg using ONLY past closed trades
        best_name: str | None = None
        best_exp = -1e9
        for s_name in specialist_trades.keys():
            key = (s_name, rg)
            c = counts.get(key, 0)
            if c < min_obs_per_regime:
                exp = 0.05  # neutral optimistic prior during cold start
            else:
                exp = ewma_sum[key] / max(ewma_w[key], 1e-9)
            if exp > best_exp:
                best_exp = exp
                best_name = s_name

        if allow_cash and counts.get((name, rg), 0) >= min_obs_per_regime and best_exp <= 0.0:
            skipped_cash += 1
            continue
        if name != best_name:
            skipped_not_best += 1
            continue

        selected_trades.append(tr)
        active_end_ts = ext_ts

    total_r = sum(t.realized_r for t in selected_trades)
    annual_r: dict[int, float] = {}
    eq = 0.0; pk = 0.0; mdd = 0.0
    for t in selected_trades:
        annual_r[t.exit_year] = annual_r.get(t.exit_year, 0.0) + t.realized_r
        eq += t.realized_r
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq

    return {
        "trades": selected_trades,
        "n_trades": len(selected_trades),
        "skipped_cash": skipped_cash,
        "skipped_not_best": skipped_not_best,
        "total_net_r": total_r,
        "max_dd_r": mdd,
        "annual_r": dict(sorted(annual_r.items())),
    }


def causal_bandit_allocator(
    specialist_trades: dict[str, list[TradeRecord]],
    decay: float = 0.95,
    explore_c: float = 0.25,
    allow_cash: bool = True,
) -> dict:
    """Discounted UCB bandit selector updating ONLY after trades close (strictly causal)."""
    import heapq
    import math

    all_events: list[tuple[int, int, str, TradeRecord]] = []
    for name, trs in specialist_trades.items():
        for tr in trs:
            all_events.append((tr.entry_ts_ns, tr.exit_ts_ns, name, tr))
    all_events.sort(key=lambda x: (x[0], x[1], x[2]))

    close_heap: list[tuple[int, str, float]] = []
    ewma_sum = {k: 0.0 for k in specialist_trades}
    ewma_n = {k: 0.0 for k in specialist_trades}
    total_closed = 0.0
    selected: list[TradeRecord] = []
    skipped_cash = 0
    active_end_ts = -1

    for ent_ts, ext_ts, name, tr in all_events:
        while close_heap and close_heap[0][0] <= ent_ts:
            _, sn, sr = heapq.heappop(close_heap)
            for k in ewma_sum:
                ewma_sum[k] *= decay
                ewma_n[k] *= decay
            ewma_sum[sn] += sr
            ewma_n[sn] += 1.0
            total_closed = total_closed * decay + 1.0

        heapq.heappush(close_heap, (ext_ts, name, tr.realized_r))
        if ent_ts < active_end_ts:
            continue

        scores: dict[str, float] = {}
        means: dict[str, float] = {}
        for k in specialist_trades:
            if ewma_n[k] < 5.0:
                means[k] = 0.05
                scores[k] = 0.50
            else:
                m = ewma_sum[k] / ewma_n[k]
                means[k] = m
                scores[k] = m + explore_c * math.sqrt(math.log(total_closed + 2.0) / ewma_n[k])

        best_k = max(scores, key=scores.get)  # type: ignore[arg-type]
        if allow_cash and ewma_n[best_k] >= 10.0 and means[best_k] <= 0.0:
            skipped_cash += 1
            continue
        if name != best_k:
            continue
        selected.append(tr)
        active_end_ts = ext_ts

    annual_r: dict[int, float] = {}
    eq = 0.0; pk = 0.0; mdd = 0.0
    for t in selected:
        annual_r[t.exit_year] = annual_r.get(t.exit_year, 0.0) + t.realized_r
        eq += t.realized_r
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq

    return {
        "trades": selected,
        "n_trades": len(selected),
        "skipped_cash": skipped_cash,
        "total_net_r": eq,
        "max_dd_r": mdd,
        "annual_r": dict(sorted(annual_r.items())),
    }
