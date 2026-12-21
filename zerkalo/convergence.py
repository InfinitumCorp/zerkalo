"""Measure the stability and convergence of simulation outcomes over time.

This module calculates the variance and trend of support metrics across rounds
to determine if the synthetic public has reached a stable state or remains
in a state of flux.
"""

from __future__ import annotations

from typing import TypedDict
import statistics

class ConvergenceMetrics(TypedDict):
    variance: float
    trend: float
    is_stable: bool

def analyze_convergence(timeline: list[dict[str, float]]) -> ConvergenceMetrics:
    """Analyze the stability of support values across simulation rounds.
    
    Args:
        timeline: List of dicts containing 'support' values.
        
    Returns:
        ConvergenceMetrics containing variance, linear trend, and stability flag.
    """
    if len(timeline) < 2:
        return {"variance": 0.0, "trend": 0.0, "is_stable": True}

    supports = [t.get("support", 0.0) for t in timeline]
    
    # Variance of support
    var = statistics.variance(supports) if len(supports) > 1 else 0.0
    
    # Simple linear trend (slope between first and last)
    trend = supports[-1] - supports[0]
    
    # Stable if variance is low (threshold 0.01)
    is_stable = var < 0.01
    
    return {
        "variance": float(var),
        "trend": float(trend),
        "is_stable": is_stable
    }
