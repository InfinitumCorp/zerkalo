import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation():
    timeline = [
        {"round": 1, "messages": [{"id": "m1", "impact": 0.8}]},
        {"round": 2, "messages": [{"id": "m1", "impact": 0.6}]},
        {"round": 3, "messages": [{"id": "m1", "impact": 0.4}]}
    ]
    metrics = calculate_resonance(timeline)
    assert len(metrics) == 1
    assert metrics[0].message_id == "m1"
    assert metrics[0].persistence == 1.0
    assert metrics[0].decay_rate > 0

def test_empty_timeline():
    assert calculate_resonance([]) == []

def test_no_messages():
    timeline = [{"round": 1, "messages": []}]
    assert calculate_resonance(timeline) == []
