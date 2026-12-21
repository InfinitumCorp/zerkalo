import pytest
from zerkalo.topology import TopologyEngine

def test_topology_metrics():
    nodes = ["A", "B", "C", "D"]
    edges = [("A", "B"), ("B", "C"), ("C", "D"), ("A", "C")]
    engine = TopologyEngine(nodes, edges)
    
    metrics = engine.get_influence_metrics()
    
    assert "density" in metrics
    assert "avg_centrality" in metrics
    assert 0.0 <= metrics["density"] <= 1.0
    assert metrics["avg_centrality"] >= 0.0

def test_bottleneck_detection():
    # A is a clear bridge
    nodes = ["A", "B", "C"]
    edges = [("B", "A"), ("A", "C")]
    engine = TopologyEngine(nodes, edges)
    
    bottlenecks = engine.get_bottleneck_nodes()
    assert "A" in bottlenecks
    assert "B" not in bottlenecks
    assert "C" not in bottlenecks

def test_empty_graph():
    engine = TopologyEngine([], [])
    assert engine.get_influence_metrics() == {}
    assert engine.get_bottleneck_nodes() == []
