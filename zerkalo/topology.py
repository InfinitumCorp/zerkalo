"""Step 3.5 — topology: model the structural influence graph of the synthetic public.

While resonance tracks sentiment, topology tracks the structural connectivity
and potential for information cascades based on network density and node centrality.
"""

from __future__ import annotations

import networkx as nx
from typing import Any

class TopologyEngine:
    """Calculates structural influence metrics for a given network of personas."""

    def __init__(self, nodes: list[str], edges: list[tuple[str, str]]):
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(nodes)
        self.graph.add_edges_from(edges)

    def get_influence_metrics(self) -> dict[str, float]:
        """Returns centrality metrics for the current network state."""
        if not self.graph.nodes:
            return {}
        
        # Eigenvector centrality measures influence based on connections to other influential nodes
        try:
            centrality = nx.eigenvector_centrality(self.graph, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            centrality = {n: 0.0 for n in self.graph.nodes}
            
        return {
            "density": nx.density(self.graph),
            "avg_centrality": sum(centrality.values()) / len(centrality) if centrality else 0.0,
            "max_centrality": max(centrality.values()) if centrality else 0.0
        }

    def get_bottleneck_nodes(self) -> list[str]:
        """Identifies nodes with high betweenness centrality."""
        betweenness = nx.betweenness_centrality(self.graph)
        threshold = 0.1
        return [n for n, val in betweenness.items() if val > threshold]
