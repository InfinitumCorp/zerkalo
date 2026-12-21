import pytest
from zerkalo.spectral import analyze_signal

def test_spectral_analysis_basic():
    timeline = [
        {"support": 0.5},
        {"support": 0.55},
        {"support": 0.52},
        {"support": 0.58}
    ]
    result = analyze_signal(timeline)
    assert "dominant_frequency" in result
    assert 0.0 <= result["signal_coherence"] <= 1.0

def test_spectral_empty_timeline():
    result = analyze_signal([])
    assert result["signal_coherence"] == 0.0

def test_spectral_flat_signal():
    timeline = [{"support": 0.5}, {"support": 0.5}]
    result = analyze_signal(timeline)
    assert result["noise_floor"] == 0.0
