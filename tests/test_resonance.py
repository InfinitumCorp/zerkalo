import pytest
from zerkalo.resonance import calculate_resonance, ResonanceMetrics

def test_resonance_calculation():
    timeline = [
        {"message_id": "m1", "support": 0.1},
        {"message_id": "m1", "support": 0.3},
        {"message_id": "m1", "support": 0.2},
    ]
    results = calculate_resonance(timeline)
    assert len(results) == 1
    assert isinstance(results[0], ResonanceMetrics)
    assert results[0].message_id == "m1"
    assert results[0].persistence > 0
    assert results[0].amplification >= 0

def test_empty_timeline():
    results = calculate_resonance([])
    assert results == []

def test_single_entry():
    timeline = [{"message_id": "m1", "support": 0.5}]
    results = calculate_resonance(timeline)
    assert results[0].persistence == 0.0
    assert results[0].amplification == 0.0
