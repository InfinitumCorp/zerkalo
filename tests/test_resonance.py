import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation():
    runs = [
        {"themes": ["polarization", "economic_anxiety"]},
        {"themes": ["polarization", "media_distrust"]},
        {"themes": ["polarization", "economic_anxiety"]}
    ]
    
    report = calculate_resonance(runs)
    
    # polarization appears in 3/3 runs
    polarization = next(s for s in report.signals if s.pattern_id == "polarization")
    assert polarization.consistency == 1.0
    
    # economic_anxiety appears in 2/3 runs
    econ = next(s for s in report.signals if s.pattern_id == "economic_anxiety")
    assert econ.consistency > 0.6
    
    assert len(report.signals) >= 2

def test_empty_resonance():
    report = calculate_resonance([])
    assert report.confidence_score == 0.0
    assert len(report.signals) == 0
