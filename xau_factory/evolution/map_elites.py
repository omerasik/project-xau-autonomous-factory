"""Quality-Diversity MAP-Elites archive indexed by (timeframe, family, trade_freq_bucket)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class EliteCell:
    cell_key: tuple[str, str, int]
    fitness: float
    genome_dict: dict[str, Any]
    metrics: dict[str, Any]


class MapElitesArchive:
    """Preserves diverse high-performing strategies across timeframes, math families, and frequencies."""

    def __init__(self) -> None:
        self.cells: dict[tuple[str, str, int], EliteCell] = {}

    @staticmethod
    def freq_bucket(trades_per_year: float) -> int:
        if trades_per_year < 15:
            return 0
        if trades_per_year < 40:
            return 1
        if trades_per_year < 100:
            return 2
        if trades_per_year < 250:
            return 3
        return 4

    def try_insert(
        self,
        timeframe: str,
        family: str,
        trades_per_year: float,
        fitness: float,
        genome_dict: dict[str, Any],
        metrics: dict[str, Any],
    ) -> bool:
        key = (timeframe, family, self.freq_bucket(trades_per_year))
        cur = self.cells.get(key)
        if cur is None or fitness > cur.fitness:
            self.cells[key] = EliteCell(key, fitness, genome_dict, metrics)
            return True
        return False

    def top_k(self, k: int = 20) -> list[EliteCell]:
        return sorted(self.cells.values(), key=lambda c: c.fitness, reverse=True)[:k]

    def summary(self) -> dict[str, Any]:
        return {
            "filled_cells": len(self.cells),
            "top_fitness": round(max((c.fitness for c in self.cells.values()), default=0.0), 4),
            "timeframes": sorted({k[0] for k in self.cells}),
            "families": sorted({k[1] for k in self.cells}),
        }
