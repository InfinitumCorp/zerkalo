import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation():
    # Perfect alignment
    msg = [1.0, 0.0]
    public = [[1.0, 0.0], [1.0, 0.0]]
    res = calculate_resonance(msg, public)
    assert res.alignment_score == 1.0
    assert res.volatility_index == 0.0
    
    # Mixed alignment
    msg = [1.0, 0.0]
    public = [[1.0, 0.0], [-1.0, 0.0]]
    res = calculate_resonance(msg, public)
    assert res.alignment_score == 0.0
    assert res.volatility_index > 0.0
    
    # Empty input
    res = calculate_resonance([1.0], [])
    assert res.alignment_score == 0.0
    assert res.confidence == 0.0
