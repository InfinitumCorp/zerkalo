import networkx as nx
import pytest
from zerkalo.counterfactual import Intervention, simulate_counterfactual

def test_remove_superspreaders():
    # 0 follows 1. 1 is a positive influencer.
    g = nx.DiGraph()
    g.add_edge(0, 1)
    # Initial: 0 is neutral, 1 is positive.
    stances = {0: 0.0, 1: 0.8}
    
    # Baseline: 0 should move towards 0.8.
    # Intervention: remove 1. 0 should stay at 0.0.
    inter = Intervention(kind="remove_superspreaders", target_agents=[1])
    res = simulate_counterfactual(g, stances, inter, rounds=5, confidence_bound=1.0)
    
    # Baseline mean will be higher because 0 moved towards 0.8
    assert res.intervened_support < res.baseline_support
    assert res.ate_support < 0

def test_counter_message():
    # 0 is very positive.
    g = nx.DiGraph()
    g.add_node(0)
    stances = {0: 1.0}
    
    # Intervention: pull 0 towards 0.0
    inter = Intervention(kind="counter_message", target_agents=[0], message_strength=0.5)
    res = simulate_counterfactual(g, stances, inter, rounds=1)
    
    # 1.0 + 0.5 * (0.0 - 1.0) = 0.5
    assert res.intervened_support == pytest.approx(0.5)
    assert res.baseline_support == 1.0

def test_delay_injection():
    g = nx.DiGraph()
    g.add_node(0)
    stances = {0: 1.0}
    
    # Intervention starts at round 2. Round 0 and 1 are baseline.
    inter = Intervention(
        kind="delay_injection", 
        target_agents=[0], 
        message_strength=0.5, 
        delay_rounds=2
    )
    
    # Round 0: no change (r=0 < 2)
    # Round 1: no change (r=1 < 2)
    # Round 2: change (r=2 >= 2)
    res = simulate_counterfactual(g, stances, inter, rounds=3)
    # After 3 rounds (0, 1, 2), stance is 0.5
    assert res.intervened_support == pytest.approx(0.5)

def test_dampen_echo_chambers():
    # 0 follows 1.
    g = nx.DiGraph()
    g.add_edge(0, 1)
    stances = {0: 0.0, 1: 1.0}
    
    # Damping = 0.1 (90% reduction in influence)
    inter = Intervention(kind="dampen_echo_chambers", target_agents=[1], edge_damping=0.1)
    res = simulate_counterfactual(g, stances, inter, rounds=1, confidence_bound=1.5)
    
    # Baseline: 0.0 + 1.0 * (1.0 - 0.0) * 0.2 = 0.2. Mean (0.2 + 1.0)/2 = 0.6
    # Intervened: 0.0 + 0.1 * (1.0 - 0.0) * 0.2 = 0.02. Mean (0.02 + 1.0)/2 = 0.51
    assert res.baseline_support == pytest.approx(0.6)
    assert res.intervened_support == pytest.approx(0.51)

def test_polarization_metric():
    g = nx.DiGraph()
    g.add_node(0)
    g.add_node(1)
    # Stances far apart
    stances = {0: -1.0, 1: 1.0}
    
    # No intervention, no edges -> polarization stays same
    inter = Intervention(kind="none")
    res = simulate_counterfactual(g, stances, inter, rounds=1)
    
    import statistics
    expected_pol = statistics.stdev([-1.0, 1.0])
    assert res.baseline_polarization == pytest.approx(expected_pol)
    assert res.ate_polarization == 0.0
