"""Information Cascade Tree & Depth Analyzer."""

from __future__ import annotations

import statistics
from typing import Any

import networkx as nx
from pydantic import BaseModel


class CascadeEvent(BaseModel):
    """A single event in an information cascade."""

    post_id: int
    parent_id: int | None
    author_id: int
    round: int
    sentiment: float


class CascadeMetrics(BaseModel):
    """Computed metrics for an information cascade tree."""

    root_id: int
    size: int
    max_depth: int
    structural_virality: float
    branching_factor: float
    half_life_round: int
    sentiment_drift: float


def build_cascades(events: list[CascadeEvent]) -> dict[int, nx.DiGraph]:
    """Group events into separate directed graphs (trees) based on parent links."""
    graphs: dict[int, nx.DiGraph] = {}
    event_map = {e.post_id: e for e in events}

    for e in events:
        # Trace back to find the root of this specific event
        root_id = e.post_id
        curr = e
        visited = {e.post_id}
        while curr.parent_id is not None and curr.parent_id in event_map:
            if curr.parent_id in visited:  # Cycle protection
                break
            curr = event_map[curr.parent_id]
            root_id = curr.post_id
            visited.add(root_id)

        if root_id not in graphs:
            graphs[root_id] = nx.DiGraph()

        graphs[root_id].add_node(e.post_id, **e.model_dump())
        if e.parent_id is not None and e.parent_id in event_map:
            graphs[root_id].add_edge(e.parent_id, e.post_id)

    return graphs


def compute_cascade_metrics(root_id: int, graph: nx.DiGraph) -> CascadeMetrics:
    """Compute structural and content metrics for a single cascade tree."""
    nodes_data: list[dict[str, Any]] = [d for _, d in graph.nodes(data=True)]
    size = len(nodes_data)
    if size == 0:
        raise ValueError("Cannot compute metrics for empty graph")

    # Depth from root
    depths = nx.shortest_path_length(graph, root_id)
    max_depth = max(depths.values()) if depths else 0

    # Structural Virality (Average distance between all pairs in undirected version)
    if size > 1:
        undirected = graph.to_undirected()
        path_lengths = dict(nx.all_pairs_shortest_path_length(undirected))
        total_dist = sum(sum(dists.values()) for dists in path_lengths.values())
        # Average distance: sum / (n * (n-1))
        structural_virality = total_dist / (size * (size - 1))
    else:
        structural_virality = 0.0

    # Branching Factor: average out-degree of internal nodes
    internal_nodes = [n for n, d in graph.out_degree() if d > 0]
    branching_factor = (
        statistics.mean(graph.out_degree(n) for n in internal_nodes)
        if internal_nodes
        else 0.0
    )

    # Half-life round: the round by which 50% of the cascade size was reached
    rounds = sorted(d["round"] for d in nodes_data)
    half_life_round = rounds[size // 2]

    # Sentiment Drift: average sentiment minus root sentiment
    root_sentiment = graph.nodes[root_id]["sentiment"]
    avg_sentiment = statistics.mean(d["sentiment"] for d in nodes_data)
    sentiment_drift = avg_sentiment - root_sentiment

    return CascadeMetrics(
        root_id=root_id,
        size=size,
        max_depth=max_depth,
        structural_virality=float(structural_virality),
        branching_factor=float(branching_factor),
        half_life_round=half_life_round,
        sentiment_drift=float(sentiment_drift),
    )


def render_cascade_markdown(metrics_list: list[CascadeMetrics]) -> str:
    """Render a monochrome markdown table of cascade metrics."""
    if not metrics_list:
        return "No cascades recorded."

    header = [
        "| ROOT | SIZE | DEPTH | VIRALITY | BRANCH | HALF-LIFE | DRIFT |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    for m in metrics_list:
        rows.append(
            f"| {m.root_id} | {m.size} | {m.max_depth} | {m.structural_virality:.2f} | "
            f"{m.branching_factor:.1f} | {m.half_life_round} | {m.sentiment_drift:+.2f} |"
        )

    return "\n".join(header + rows)
