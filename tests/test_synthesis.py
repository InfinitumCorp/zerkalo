import pytest
from zerkalo.synthesis import synthesize_signals

def test_synthesis_empty_timeline():
    result = synthesize_signals([])
    assert result.signal_strength == 0.0
    assert result.coherence == 0.0
    assert result.noise_floor == 1.0

def test_synthesis_stable_timeline():
    timeline = [{"support": 0.5}, {"support": 0.5}, {"support": 0.5}]
    result = synthesize_signals(timeline)
    assert result.signal_strength == 0.0
    assert result.coherence == 0.5
    assert result.dominant_themes == ["fragmentation"]

def test_synthesis_volatile_timeline():
    timeline = [{"support": 0.1}, {"support": 0.9}, {"support": 0.2}, {"support": 0.8}]
    result = synthesize_signals(timeline)
    assert result.signal_strength > 0.1
    assert result.coherence > 0.5
    assert "consensus" in result.dominant_themes
