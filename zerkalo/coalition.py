from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Dict, List, Set

import networkx as nx


@dataclass(frozen=True)
class CoalitionSummary:
    coalition_id: int
    label: str
    members: List[int]
    mean_stance: float
    internal_edge_ratio: float
    cohesion: float


@dataclass(frozen=True)
class BridgeAgent:
    agent_id: int
    stance: float
    cross_coalition_edges: int
    bridge_score: float


@dataclass(frozen=True)
class EchoChamberReport:
    coalitions: List[CoalitionSummary]
    bridges: List[BridgeAgent]
    isolation_index: float
    assortativity: float
    choke_points: List[int]


def _calculate_assortativity(graph: nx.DiGraph) -> float:
    """Calculate degree assortativity manually to avoid numpy dependency.
    Uses Pearson correlation of degrees at either end of an edge.
    """
    if graph.number_of_edges() < 2:
        return 0.0

    degrees = dict(graph.degree())
    x: list[float] = []
    y: list[float] = []

    for u, v in graph.edges():
        x.append(float(degrees[u]))
        y.append(float(degrees[v]))

    if len(set(x)) <= 1 or len(set(y)) <= 1:
        return 0.0

    try:
        return statistics.correlation(x, y)
    except statistics.StatisticsError:
        return 0.0


def analyze_coalitions(
    graph: nx.DiGraph, stances: Dict[int, float], threshold: float = 0.2, top_bridges: int = 5
) -> EchoChamberReport:
    nodes = list(graph.nodes)
    if not nodes:
        return EchoChamberReport([], [], 0.0, 0.0, [])

    # Partition by stance sign (simple coalition heuristic)
    coalitions_map: Dict[int, int] = {}
    coalition_groups: Dict[int, List[int]] = {}

    for node in nodes:
        s = stances.get(node, 0.0)
        cid = 0 if s >= 0 else 1
        coalitions_map[node] = cid
        coalition_groups.setdefault(cid, []).append(node)

    summaries: List[CoalitionSummary] = []
    for cid, members in coalition_groups.items():
        sub = graph.subgraph(members)
        internal_count = sub.number_of_edges()
        
        # Total edges involving these members (in or out)
        total_involved = sum(1 for u, v in graph.edges if u in members or v in members)
        
        m_stances = [stances.get(m, 0.0) for m in members]
        mean_s = statistics.mean(m_stances) if m_stances else 0.0
        
        # Cohesion as density of the subgraph
        n_count = len(members)
        possible = n_count * (n_count - 1) if n_count > 1 else 1
        cohesion = internal_count / possible if n_count > 1 else 0.0

        summaries.append(
            CoalitionSummary(
                coalition_id=cid,
                label=f"Coalition_{'Pos' if cid == 0 else 'Neg'}",
                members=members,
                mean_stance=mean_s,
                internal_edge_ratio=internal_count / total_involved if total_involved > 0 else 1.0,
                cohesion=cohesion,
            )
        )

    # Bridge detection
    bridge_list: List[BridgeAgent] = []
    for node in nodes:
        my_cid = coalitions_map[node]
        # Successors (who they follow) and Predecessors (who follows them)
        neighbors = set(graph.successors(node)) | set(graph.predecessors(node))
        cross_edges = sum(1 for n in neighbors if coalitions_map.get(n) != my_cid)
        
        if cross_edges > 0:
            bridge_list.append(
                BridgeAgent(
                    agent_id=node,
                    stance=stances.get(node, 0.0),
                    cross_coalition_edges=cross_edges,
                    bridge_score=float(cross_edges),
                )
            )

    bridge_list.sort(key=lambda b: b.bridge_score, reverse=True)
    
    # Choke points: nodes with degree > 2 * mean degree
    all_degrees = [d for _, d in graph.degree()]
    avg_degree = statistics.mean(all_degrees) if all_degrees else 0
    choke_points = [n for n, d in graph.degree() if d > avg_degree * 2 and d > 1]

    return EchoChamberReport(
        coalitions=summaries,
        bridges=bridge_list[:top_bridges],
        isolation_index=1.0 - (len(bridge_list) / len(nodes)),
        assortativity=_calculate_assortativity(graph),
        choke_points=choke_points,
    )


def render_coalition_markdown(report: EchoChamberReport) -> str:
    out = [
        "| Coalition | Mean Stance | Cohesion | Internal Ratio |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for c in report.coalitions:
        out.append(f"| {c.label} | {c.mean_stance:.3f} | {c.cohesion:.3f} | {c.internal_edge_ratio:.3f} |")

    out.append("\n| Bridge Agent | Stance | Cross-Edges | Score |")
    out.append("| :--- | :--- | :--- | :--- |")
    for b in report.bridges:
        out.append(f"| {b.agent_id} | {b.stance:.3f} | {b.cross_coalition_edges} | {b.bridge_score:.1f} |")

    out.append(f"\n**Isolation Index:** {report.isolation_index:.3f}")
    out.append(f"**Assortativity:** {report.assortativity:.3f}")
    out.append(f"**Choke Points:** {', '.join(map(str, report.choke_points))}")

    return "\n".join(out)
