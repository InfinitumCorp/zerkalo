import pytest
from zerkalo.resonance import calculate_resonance, analyze_run_resonance

def test_calculate_resonance():
    assert calculate_resonance(0.5, 0.5) == 0.25
    assert calculate_resonance(-0.5, 0.5) == -0.25
    assert calculate_resonance(1.0, 1.0) == 1.0
    assert calculate_resonance(-1.0, 1.0) == -1.0

def test_analyze_run_resonance():
    timeline = [
        {"round": 1, "resonance": 0.2},
        {"round": 2, "resonance": 0.4},
        {"round": 3, "resonance": 0.3}
    ]
    report = analyze_run_resonance(timeline)
    assert report.mean_alignment == pytest.approx(0.3)
    assert report.peak_intensity == 0.4
    assert report.volatility == 0.1

def test_empty_timeline():
    report = analyze_run_resonance([])
    assert report.mean_alignment == 0.0
    assert report.peak_intensity == 0.0
    assert report.volatility == 0.0
