import pytest
from zerkalo.inertia import InertiaState, calculate_drift, assess_stability

def test_drift_calculation():
    s1 = InertiaState(round_id=1, sentiment_vector={"a": 0.5}, belief_anchors=[], volatility=0.1)
    s2 = InertiaState(round_id=2, sentiment_vector={"a": 0.8}, belief_anchors=[], volatility=0.1)
    
    drift = calculate_drift(s1, s2)
    assert drift == pytest.approx(0.3)

def test_stability_assessment():
    history = [
        InertiaState(round_id=1, sentiment_vector={"a": 0.0}, belief_anchors=[], volatility=0.0),
        InertiaState(round_id=2, sentiment_vector={"a": 0.2}, belief_anchors=[], volatility=0.0),
        InertiaState(round_id=3, sentiment_vector={"a": 0.4}, belief_anchors=[], volatility=0.0),
    ]
    # Drift 0->0.2 (0.2) + 0.2->0.4 (0.2) = 0.4 total / 2 intervals = 0.2
    stability = assess_stability(history)
    assert stability == pytest.approx(0.2)

def test_empty_history():
    assert assess_stability([]) == 0.0
    assert assess_stability([InertiaState(round_id=1, sentiment_vector={}, belief_anchors=[], volatility=0.0)]) == 0.0
