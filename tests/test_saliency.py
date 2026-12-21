import pytest
from zerkalo.saliency import calculate_saliency

def test_saliency_calculation():
    timeline = [
        {"round": 1, "content": "The economy is failing", "sentiment": -0.8},
        {"round": 2, "content": "Weather is nice", "sentiment": 0.2},
        {"round": 3, "content": "The economy needs reform", "sentiment": -0.5},
    ]
    
    metrics = calculate_saliency(timeline, "economy")
    
    assert metrics.focus_score == pytest.approx(2/3)
    assert metrics.density == pytest.approx(0.65)
    assert metrics.noise_ratio == pytest.approx(1/3)

def test_saliency_empty_timeline():
    metrics = calculate_saliency([], "test")
    assert metrics.focus_score == 0.0
    assert metrics.noise_ratio == 1.0

def test_saliency_no_matches():
    timeline = [{"content": "nothing here"}]
    metrics = calculate_saliency(timeline, "economy")
    assert metrics.focus_score == 0.0
    assert metrics.noise_ratio == 1.0
