import pytest
from zerkalo.resonance import calculate_resonance, ResonanceMetrics

def test_resonance_calculation_empty():
    metrics = calculate_resonance([], {})
    assert metrics.penetration == 0.0
    assert metrics.amplification == 0.0

def test_resonance_calculation_valid():
    timeline = [
        {"support": 0.6, "oppose": 0.2, "activity": 0.8},
        {"support": 0.7, "oppose": 0.1, "activity": 0.9}
    ]
    metrics = calculate_resonance(timeline, {})
    assert isinstance(metrics, ResonanceMetrics)
    assert metrics.penetration > 0.8
    assert metrics.amplification > 0.4
    assert metrics.dissonance < 0.6
