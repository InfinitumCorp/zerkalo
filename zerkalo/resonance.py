"""Resonance analysis for Zerkalo simulations.

Calculates the 'echo' factor of synthetic public discourse by measuring the
correlation between message sentiment and subsequent population sentiment shifts.
"""

from __future__ import annotations

from typing import TypedDict
import statistics

class ResonanceMetrics(TypedDict):
    """Metrics quantifying the impact of discourse on population state."""
    mean_sentiment: float
    volatility: float
    echo_factor: float
    stability_index: float

def calculate_resonance(timeline: list[dict]) -> ResonanceMetrics:
    """Analyze the resonance of a simulation timeline.
    
    The echo_factor measures how much the population sentiment 'tracks' 
    the input message sentiment over time.
    """
    if not timeline or len(timeline) < 2:
        # Default values for insufficient data
        mean_s = statistics.mean([t.get("sentiment", 0.0) for t in timeline]) if timeline else 0.0
        return {
            "mean_sentiment": float(mean_s),
            "volatility": 0.0,
            "echo_factor": 0.0,
            "stability_index": 1.0
        }

    sentiments = [t.get("sentiment", 0.0) for t in timeline]
    supports = [t.get("support", 0.0) for t in timeline]
    
    mean_s = statistics.mean(sentiments)
    volatility = statistics.stdev(sentiments)
    
    # Calculate correlation between message sentiment and support shift
    # shifts[i] is the change in support after seeing sentiments[i]
    shifts = [supports[i+1] - supports[i] for i in range(len(supports) - 1)]
    relevant_sentiments = sentiments[:-1]
    
    # Simple correlation proxy: mean shift weighted by sentiment
    # We don't need stdev of shifts for a simple weighted mean
    if not shifts:
        echo_factor = 0.0
    else:
        echo_factor = statistics.mean(s * sh for s, sh in zip(relevant_sentiments, shifts))
        
    stability_index = 1.0 / (1.0 + volatility)
    
    return {
        "mean_sentiment": float(mean_s),
        "volatility": float(volatility),
        "echo_factor": float(echo_factor),
        "stability_index": float(stability_index)
    }
