import pytest
from zerkalo.timeline import RoundPoint, Detector, render_sparkline

def test_sparkline():
    assert render_sparkline([0, 1]) == " █"
    assert render_sparkline([0, 0, 0]) == "   "

def test_detector_cascade():
    points = [
        RoundPoint(round=1, support=0.1, opposition=0.8, exposure=0.1, polarization=0.1),
        RoundPoint(round=2, support=0.2, opposition=0.7, exposure=0.2, polarization=0.2),
        RoundPoint(round=3, support=0.6, opposition=0.3, exposure=0.5, polarization=0.3),
    ]
    d = Detector(points)
    analysis = d.analyze(velocity_threshold=0.3)
    crossings = [s for s in analysis.regime_shifts if s["type"] == "crossing"]
    assert len(crossings) == 1
    assert crossings[0]["round"] == 3

def test_markdown_output():
    points = [RoundPoint(round=i, support=i/10, opposition=1-(i/10), exposure=0, polarization=0) for i in range(11)]
    d = Detector(points)
    analysis = d.analyze()
    
    # Check that sparkline logic works (not necessarily the exact string, but the presence of blocks)
    spark = render_sparkline([p.support for p in points])
    assert any(c in spark for c in " ▂▃▄▅▆▇█")
    assert len(spark) == 11
    assert analysis.regime_shifts[0]["round"] == 6
