import pytest
from zerkalo.watchdog import evaluate_watchdog, render_watchdog_markdown

def test_watchdog_backfire():
    baseline = {"support": 0.5, "exposure": 0.2}
    forecast = {"support": 0.4, "exposure": 0.3}
    report = evaluate_watchdog(baseline, forecast)
    assert any(a.code == "BOOMERANG_BACKFIRE" for a in report.alerts)
    assert report.passed is True

def test_watchdog_revolt():
    baseline = {"support": 0.5, "exposure": 0.2}
    forecast = {"support": 0.5, "exposure": 0.2}
    shifts = {"youth": 0.25}
    report = evaluate_watchdog(baseline, forecast, segment_shifts=shifts)
    assert any(a.code == "SEGMENT_REVOLT" for a in report.alerts)

def test_watchdog_markdown_rendering():
    baseline = {"support": 0.5, "exposure": 0.2}
    forecast = {"support": 0.4, "exposure": 0.3}
    report = evaluate_watchdog(baseline, forecast)
    md = render_watchdog_markdown(report)
    assert "# WATCHDOG DIAGNOSTIC REPORT" in md
    assert "BOOMERANG_BACKFIRE" in md
