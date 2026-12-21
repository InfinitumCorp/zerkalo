import pytest
from zerkalo.drift import calculate_drift, DriftMetrics

def test_drift_calculation_identity():
    state = {"aggression": 0.5, "openness": 0.5}
    metrics = calculate_drift(state, state)
    assert metrics.mean_persona_shift == 0.0

def test_drift_calculation_divergence():
    initial = {"aggression": 0.1, "openness": 0.1}
    current = {"aggression": 0.9, "openness": 0.9}
    metrics = calculate_drift(initial, current)
    assert metrics.mean_persona_shift > 0.5

def test_drift_invalid_types():
    initial = {"key": "string"}
    current = {"key": "string"}
    metrics = calculate_drift(initial, current)
    assert isinstance(metrics, DriftMetrics)
    assert metrics.mean_persona_shift == 0.0
