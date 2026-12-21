"""Tests for the sync module."""

from zerkalo.sync import calculate_sync

def test_calculate_sync_basic():
    source = {
        "p1": {"sentiment": 0.5, "intensity": 0.2},
        "p2": {"sentiment": -0.1, "intensity": 0.8}
    }
    target = {
        "p1": {"sentiment": 0.7, "intensity": 0.3},
        "p2": {"sentiment": -0.1, "intensity": 0.8}
    }
    
    deltas = calculate_sync(source, target)
    
    # p1 should have a delta, p2 should be ignored as drift is 0
    assert len(deltas) == 1
    assert deltas[0].persona_id == "p1"
    assert abs(deltas[0].adjustment_vector["sentiment"] - 0.2) < 1e-9
    assert abs(deltas[0].adjustment_vector["intensity"] - 0.1) < 1e-9
    assert deltas[0].drift_magnitude > 0

def test_calculate_sync_empty():
    assert calculate_sync({}, {}) == []

def test_calculate_sync_missing_persona():
    source = {"p1": {"val": 1.0}}
    target = {"p2": {"val": 1.0}}
    assert calculate_sync(source, target) == []
