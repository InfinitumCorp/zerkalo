import pytest
from zerkalo.resonance import ResonanceEngine

def test_resonance_calculation():
    timeline = [
        {"round": 1, "support": 0.2},
        {"round": 2, "support": 0.3},
        {"round": 3, "support": 0.25}
    ]
    
    engine = ResonanceEngine()
    metrics = engine.calculate(timeline)
    
    assert 0.0 <= metrics.persistence <= 1.0
    assert 0.0 <= metrics.amplification <= 10.0
    assert metrics.persistence > 0
    assert metrics.decay_rate > 0

def test_resonance_empty_timeline():
    engine = ResonanceEngine()
    metrics = engine.calculate([])
    assert metrics.persistence == 0.0
    assert metrics.amplification == 1.0
