import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation_empty():
    res = calculate_resonance([])
    assert res.amplitude == 0
    assert res.persistence == 0

def test_resonance_calculation_growth():
    timeline = [
        {"round": 0, "support": 0.1},
        {"round": 1, "support": 0.3},
        {"round": 2, "support": 0.6},
        {"round": 3, "support": 0.5}
    ]
    res = calculate_resonance(timeline)
    assert res.amplitude > 0
    assert res.persistence > 0
    assert res.diffusion > 0

def test_resonance_bounds():
    timeline = [{"round": i, "support": 0.5} for i in range(5)]
    res = calculate_resonance(timeline)
    assert 0.0 <= res.amplitude <= 1.0
    assert 0.0 <= res.persistence <= 1.0
