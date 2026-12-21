from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

@dataclass(frozen=True)
class VariantOutcome:
    name: str
    support: float
    opposition: float
    exposure: float
    polarization: float
    cost_usd: float = 0.0

class ParetoSummary(NamedTuple):
    frontier: list[VariantOutcome]
    dominated: list[VariantOutcome]
    pairwise_wins: dict[str, int]
    ranked: list[tuple[VariantOutcome, int]]

def compute_pareto_frontier(variants: list[VariantOutcome]) -> list[VariantOutcome]:
    frontier = []
    for i, v1 in enumerate(variants):
        is_dominated = False
        for j, v2 in enumerate(variants):
            if i == j:
                continue
            # Maximize support/exposure, minimize opposition/polarization
            if (v2.support >= v1.support and v2.exposure >= v1.exposure and
                v2.opposition <= v1.opposition and v2.polarization <= v1.polarization):
                if (v2.support > v1.support or v2.exposure > v1.exposure or
                    v2.opposition < v1.opposition or v2.polarization < v1.polarization):
                    is_dominated = True
                    break
        if not is_dominated:
            frontier.append(v1)
    return frontier

def tournament_rank(variants: list[VariantOutcome], weights: dict[str, float] | None = None) -> ParetoSummary:
    w = weights or {"support": 1.0, "exposure": 1.0, "opposition": -1.0, "polarization": -1.0}
    wins = {v.name: 0 for v in variants}
    
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            v1, v2 = variants[i], variants[j]
            score1 = (v1.support * w.get("support", 0) + v1.exposure * w.get("exposure", 0) +
                      v1.opposition * w.get("opposition", 0) + v1.polarization * w.get("polarization", 0))
            score2 = (v2.support * w.get("support", 0) + v2.exposure * w.get("exposure", 0) +
                      v2.opposition * w.get("opposition", 0) + v2.polarization * w.get("polarization", 0))
            if score1 >= score2:
                wins[v1.name] += 1
            else:
                wins[v2.name] += 1
                
    frontier = compute_pareto_frontier(variants)
    dominated = [v for v in variants if v not in frontier]
    ranked = sorted([(v, wins[v.name]) for v in variants], key=lambda x: x[1], reverse=True)
    
    return ParetoSummary(frontier, dominated, wins, ranked)

def render_tournament_markdown(summary: ParetoSummary) -> str:
    lines = ["# TOURNAMENT RANKING", "", "| Rank | Name | Wins |", "|---|---|---|"]
    for i, (v, wins) in enumerate(summary.ranked):
        lines.append(f"| {i+1} | {v.name} | {wins} |")
    lines.extend(["", "# PARETO FRONTIER", ""])
    for v in summary.frontier:
        lines.append(f"- {v.name} (S:{v.support:.2f} E:{v.exposure:.2f} O:{v.opposition:.2f} P:{v.polarization:.2f})")
    return "\n".join(lines)
