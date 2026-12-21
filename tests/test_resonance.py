import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation_basic():
    timeline = [
        {"round": 0, "support": 0.5},
        {"round": 1, "support": 0.55},
        {"round": 2, "support": 0.6},
        {"round": 3, "support": 0.58},
    ]
    metrics = calculate_resonance(timeline)
    assert metrics.mean_amplitude > 0
    assert isinstance(metrics.is_resonant, bool)

def test_resonance_empty_timeline():
    metrics = calculate_resonance([])
    assert metrics.mean_amplitude == 0.0
    assert metrics.is_resonant is False

def test_resonance_flat_line():
    timeline = [{"round": i, "support": 0.5} for i in range(5)]
    metrics = calculate_resonance(timeline)
    assert metrics.mean_amplitude == 0.0
    assert metrics.is_resonant is False
