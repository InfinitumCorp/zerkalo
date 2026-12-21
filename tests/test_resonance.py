import pytest
from zerkalo.resonance import ResonanceMetric, calculate_resonance

def test_resonance_metric_validation():
    m = ResonanceMetric(message_id="test", persistence=0.5, amplification=1.2, decay_rate=0.1)
    assert m.persistence == 0.5
    with pytest.raises(ValueError):
        ResonanceMetric(message_id="bad", persistence=1.5, amplification=1.0, decay_rate=0.0)

def test_calculate_resonance_empty():
    report = calculate_resonance([])
    assert report.mean_persistence == 0.0
    assert len(report.metrics) == 0
