import pytest
from zerkalo.resonance import ResonanceEngine

def test_resonance_calculation():
    engine = ResonanceEngine()
    
    # Perfect alignment
    res1 = engine.calculate([1.0, 0.0], [1.0, 0.0])
    assert res1.score == 1.0
    
    # Perfect opposition
    res2 = engine.calculate([1.0, 0.0], [-1.0, 0.0])
    assert res2.score == -1.0
    
    # Orthogonal
    res3 = engine.calculate([1.0, 0.0], [0.0, 1.0])
    assert res3.score == 0.0

def test_resonance_invalid_input():
    engine = ResonanceEngine()
    res = engine.calculate([1.0], [1.0, 0.0])
    assert res.score == 0.0
    assert "mismatch" in res.reasoning
