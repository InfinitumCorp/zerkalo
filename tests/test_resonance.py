import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation():
    timeline = [
        {"round": 1, "messages": [{"id": "m1", "impact": 0.8}, {"id": "m2", "impact": 0.2}]},
        {"round": 2, "messages": [{"id": "m1", "impact": 0.6}, {"id": "m3", "impact": 0.9}]},
        {"round": 3, "messages": [{"id": "m1", "impact": 0.4}]}
    ]
    
    report = calculate_resonance(timeline)
    
    assert len(report.metrics) == 3
    m1 = next(m for m in report.metrics if m.message_id == "m1")
    assert m1.persistence_score == 1.0
    assert m1.amplification_factor == pytest.approx(0.6)
    assert m1.decay_rate > 0

def test_empty_timeline():
    report = calculate_resonance([])
    assert len(report.metrics) == 0
