import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_empty():
    res = calculate_resonance({})
    assert res["mean_sentiment"] == 0.0
    assert res["cohesion"] == 0.0

def test_resonance_uniform():
    data = {"a": 0.5, "b": 0.5, "c": 0.5}
    res = calculate_resonance(data)
    assert res["mean_sentiment"] == 0.5
    assert res["variance"] == 0.0
    assert res["cohesion"] == 1.0

def test_resonance_polarized():
    data = {"a": -1.0, "b": 1.0}
    res = calculate_resonance(data)
    assert res["mean_sentiment"] == 0.0
    assert res["polarization"] == 1.0
    assert res["cohesion"] < 1.0
