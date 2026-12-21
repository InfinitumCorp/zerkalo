import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_basic_calculation():
    timeline = [
        {"round": 1, "sentiment": 0.5, "support": 0.4},
        {"round": 2, "sentiment": 0.6, "support": 0.5},
        {"round": 3, "sentiment": 0.7, "support": 0.7}
    ]
    metrics = calculate_resonance(timeline)
    
    assert metrics["mean_sentiment"] == pytest.approx(0.6)
    assert metrics["echo_factor"] > 0
    assert 0 <= metrics["stability_index"] <= 1

def test_resonance_empty_input():
    metrics = calculate_resonance([])
    assert metrics["mean_sentiment"] == 0.0
    assert metrics["echo_factor"] == 0.0
    assert metrics["stability_index"] == 1.0

def test_resonance_stability_inverse_volatility():
    # Two points: one shift. stdev(sentiments) works, stdev(shifts) would fail.
    stable = calculate_resonance([
        {"sentiment": 0.1, "support": 0.5}, 
        {"sentiment": 0.1, "support": 0.5}
    ])
    volatile = calculate_resonance([
        {"sentiment": 0.9, "support": 0.5}, 
        {"sentiment": -0.9, "support": 0.5}
    ])
    
    assert stable["stability_index"] > volatile["stability_index"]
    assert stable["volatility"] < volatile["volatility"]

def test_resonance_single_point():
    metrics = calculate_resonance([{"sentiment": 0.5, "support": 0.5}])
    assert metrics["mean_sentiment"] == 0.5
    assert metrics["volatility"] == 0.0
    assert metrics["echo_factor"] == 0.0
