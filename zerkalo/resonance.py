"""Resonance analysis for Zerkalo.

Measures the alignment of sentiment across segments to identify echo chambers
and cross-segment consensus patterns.
"""

from __future__ import annotations

from typing import TypedDict


class ResonanceMetrics(TypedDict):
    """Alignment metrics for a simulation round."""
    mean_sentiment: float
    variance: float
    polarization: float
    cohesion: float


def calculate_resonance(segment_sentiments: dict[str, float]) -> ResonanceMetrics:
    """Calculate resonance metrics for a set of segment sentiments using stdlib.

    Args:
        segment_sentiments: Mapping of segment IDs to sentiment scores [-1.0, 1.0].

    Returns:
        ResonanceMetrics dictionary.
    """
    if not segment_sentiments:
        return {"mean_sentiment": 0.0, "variance": 0.0, "polarization": 0.0, "cohesion": 0.0}

    values = list(segment_sentiments.values())
    n = len(values)
    
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n
    
    # Polarization: average absolute distance from neutral (0.0)
    polarization = sum(abs(x) for x in values) / n
    
    # Cohesion: inverse of variance (normalized to [0, 1])
    cohesion = 1.0 - min(1.0, variance)

    return {
        "mean_sentiment": float(mean),
        "variance": float(variance),
        "polarization": float(polarization),
        "cohesion": float(cohesion),
    }
