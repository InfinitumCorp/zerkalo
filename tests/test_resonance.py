import pytest
from zerkalo.resonance import calculate_resonance, ResonanceMetric

def test_resonance_calculation():
    history = [
        {"message_id": "m1", "impact": 0.8},
        {"message_id": "m1", "impact": 0.6},
        {"message_id": "m2", "impact": 0.2},
    ]
    
    results = calculate_resonance(history)
    assert len(results) == 2
    
    m1 = next(r for r in results if r.message_id == "m1")
    assert m1.amplification == 0.7
    assert m1.persistence > 0
    
    m2 = next(r for r in results if r.message_id == "m2")
    assert m2.amplification == 0.2

def test_empty_history():
    assert calculate_resonance([]) == []

def test_decay_logic():
    history = [
        {"message_id": "m1", "impact": 1.0},
        {"message_id": "m1", "impact": 0.5},
    ]
    results = calculate_resonance(history)
    assert results[0].decay_rate > 0
