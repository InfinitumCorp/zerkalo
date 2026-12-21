import pytest
from zerkalo.stress_test import StressTester, StressResult, summarize_stress_test

def mock_simulation(config: dict) -> dict:
    """
    A mock simulation function.
    If 'friction' is provided in override, support drops quadratically.
    """
    overrides = config.get("override", {})
    friction = overrides.get("friction", 0.0)
    
    # Base support is 0.5. Friction reduces it.
    # Support = 0.5 - (friction^2)
    support = 0.5 - (friction ** 2)
    
    # Ensure support stays in [0, 1]
    support = max(0.0, min(1.0, support))
    
    return {"support": support}

def test_stress_tester_tipping_points():
    tester = StressTester(mock_simulation)
    
    # Test friction from 0.0 to 1.0
    # At friction 0.5, support is 0.25. At 0.6, support is 0.14.
    # Delta is 0.11 (Critical)
    results = tester.find_tipping_points(
        param_name="friction",
        range_min=0.0,
        range_max=1.0,
        steps=11,
        metric_key="support"
    )
    
    assert len(results) > 0
    # Check if we caught a critical point
    # With 11 steps, step size is 0.1.
    # f=0.5 -> s=0.25. f=0.6 -> s=0.14. Delta=0.11.
    has_critical = any(r.is_critical for r in results)
    assert has_critical is True

def test_stress_tester_no_critical_points():
    # A linear simulation shouldn't trigger the 0.1 delta threshold 
    # if steps are high enough.
    def linear_sim(config: dict) -> dict:
        f = config.get("override", {}).get("friction", 0.0)
        return {"support": f * 0.1} # Max delta per 0.1 step is 0.01

    tester = StressTester(linear_sim)
    results = tester.find_tipping_points("friction", 0.0, 1.0, steps=11)
    
    for r in results:
        assert r.is_critical is False

def test_summarize_stress_test():
    results = [
        StressResult("friction", 0.5, "support", 0.2, 0.15, True),
        StressResult("friction", 0.6, "support", 0.05, -0.15, True),
    ]
    summary = summarize_stress_test(results)
    assert "CRITICAL BOUNDARIES DETECTED" in summary
    assert "friction at 0.500" in summary
    assert "shift by +0.150" in summary

def test_empty_results():
    assert summarize_stress_test([]) == "No stress test results recorded."
