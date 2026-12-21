import pytest
from zerkalo.resonance import calculate_resonance, analyze_resonance

def test_resonance_calculation():
    # Perfect alignment
    assert calculate_resonance(0.5, 0.5, 0.0) == 1.0
    # Total opposition
    assert calculate_resonance(1.0, -1.0, 0.0) == -1.0
    # High volatility reduces resonance
    assert calculate_resonance(0.5, 0.6, 0.5) < calculate_resonance(0.5, 0.6, 0.1)

def test_analyze_resonance():
    segments = [
        {"id": "A", "bias": 0.8, "volatility": 0.1},
        {"id": "B", "bias": -0.8, "volatility": 0.2}
    ]
    message = {"sentiment": 0.7}
    results = analyze_resonance(message, segments)
    
    assert len(results) == 2
    assert results[0].segment_id == "A"
    assert results[0].alignment > 0.8
    assert results[1].alignment < 0.0
