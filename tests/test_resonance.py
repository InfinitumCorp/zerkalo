import pytest
from zerkalo.resonance import calculate_resonance, ResonanceMetrics

def test_resonance_calculation_bounds():
    fault_lines = ["economic_instability", "trust_in_institutions"]
    metrics = calculate_resonance("Test message", fault_lines, 0.9)
    
    assert isinstance(metrics, ResonanceMetrics)
    assert -1.0 <= metrics.alignment <= 1.0
    assert 0.0 <= metrics.amplification_factor <= 5.0
    assert 0.0 <= metrics.suppression_risk <= 1.0

def test_resonance_neutral_sentiment():
    metrics = calculate_resonance("Neutral", [], 0.0)
    assert metrics.alignment == 0.0
    assert metrics.amplification_factor == 1.0
    assert metrics.suppression_risk == 0.5
