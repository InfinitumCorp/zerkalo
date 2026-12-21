import pytest
from zerkalo.convergence import analyze_convergence

def test_convergence_stability():
    # Stable data
    timeline = [{"support": 0.5}, {"support": 0.51}, {"support": 0.49}]
    metrics = analyze_convergence(timeline)
    assert metrics["is_stable"] is True
    assert metrics["variance"] < 0.01

def test_convergence_volatility():
    # Volatile data
    timeline = [{"support": 0.1}, {"support": 0.9}, {"support": 0.2}]
    metrics = analyze_convergence(timeline)
    assert metrics["is_stable"] is False
    assert metrics["variance"] > 0.1

def test_convergence_trend():
    # Upward trend
    timeline = [{"support": 0.2}, {"support": 0.4}, {"support": 0.6}]
    metrics = analyze_convergence(timeline)
    assert metrics["trend"] == pytest.approx(0.4)

def test_convergence_empty():
    metrics = analyze_convergence([])
    assert metrics["is_stable"] is True
    assert metrics["variance"] == 0.0
