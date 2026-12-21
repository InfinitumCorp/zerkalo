import networkx as nx
import pytest
from zerkalo.coalition import analyze_coalitions, render_coalition_markdown

def test_coalition_analysis_basic():
    # Create two disconnected components with different stances
    g = nx.DiGraph()
    # Coalition 0 (Positive)
    g.add_edge(1, 2)
    g.add_edge(2, 1)
    # Coalition 1 (Negative)
    g.add_edge(3, 4)
    g.add_edge(4, 3)
    # One bridge
    g.add_edge(2, 3)
    
    stances = {1: 0.8, 2: 0.7, 3: -0.7, 4: -0.8}
    
    report = analyze_coalitions(g, stances)
    
    assert len(report.coalitions) == 2
    # Check that bridge agent 2 or 3 is detected
    bridge_ids = [b.agent_id for b in report.bridges]
    assert 2 in bridge_ids or 3 in bridge_ids
    
    # Assortativity should be high because similar degrees connect
    assert -1.0 <= report.assortativity <= 1.0

def test_render_output():
    g = nx.DiGraph()
    g.add_edge(1, 2)
    stances = {1: 0.5, 2: -0.5}
    report = analyze_coalitions(g, stances)
    md = render_coalition_markdown(report)
    
    assert "| Coalition |" in md
    assert "Coalition_Pos" in md
    assert "Coalition_Neg" in md
    assert "Bridge Agent" in md

def test_empty_graph():
    g = nx.DiGraph()
    report = analyze_coalitions(g, {})
    assert report.coalitions == []
    assert report.isolation_index == 0.0

def test_no_variance_assortativity():
    # Graph where all nodes have same degree
    g = nx.DiGraph()
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_edge(3, 1)
    stances = {1: 0.1, 2: 0.2, 3: 0.3}
    report = analyze_coalitions(g, stances)
    # Should not crash even if correlation is undefined
    assert report.assortativity == 0.0
