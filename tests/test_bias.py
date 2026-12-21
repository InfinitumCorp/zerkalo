import pytest
from zerkalo.bias import analyze_run

def test_bias_analysis_basic():
    summary = {"segment_activity": {"A": 10, "B": 10}}
    timeline = [{"support": 0.5}, {"support": 0.5}]
    
    report = analyze_run(summary, timeline)
    
    assert report.acquiescence == 0.5
    assert report.polarization == 0.0
    assert report.participation_skew == 0.0
    assert report.fidelity_score == 1.0

def test_bias_analysis_skewed():
    summary = {"segment_activity": {"A": 90, "B": 10}}
    timeline = [{"support": 0.8}, {"support": 0.2}]
    
    report = analyze_run(summary, timeline)
    
    assert report.participation_skew > 0.0
    assert report.polarization > 0.0
    assert report.fidelity_score < 1.0
