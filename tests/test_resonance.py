import pytest
from zerkalo.resonance import calculate_resonance, analyze_impact

def test_calculate_resonance():
    # High support, low volatility
    assert calculate_resonance(0.8, 0.2, 0.1) == pytest.approx(0.54)
    # High volatility dampens resonance
    assert calculate_resonance(0.8, 0.2, 0.9) == pytest.approx(0.06)

def test_analyze_impact():
    proposition = "Universal Basic Income"
    fault_lines = ["Economic Inequality", "Government Trust"]
    metrics = {
        "support": 0.6,
        "opposition": 0.3,
        "volatility": 0.2,
        "intensity": 0.7,
        "alignment": 0.8
    }
    
    report = analyze_impact(proposition, fault_lines, metrics)
    
    assert report.proposition == proposition
    assert len(report.scores) == 2
    assert report.overall_resonance == pytest.approx(0.24)
    assert report.scores[0].fault_line == "Economic Inequality"
    assert report.scores[0].intensity == 0.7
