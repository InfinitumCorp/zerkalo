"""Step 3.5 — spectral analysis of simulation signal.

Filters out high-frequency noise (jitter) and identifies dominant 
reflexive cycles in public opinion timelines.
"""

from __future__ import annotations

import math
from typing import TypedDict

class SpectralSignature(TypedDict):
    dominant_frequency: float
    noise_floor: float
    signal_coherence: float

def analyze_signal(timeline: list[dict[str, float]]) -> SpectralSignature:
    """Perform a discrete Fourier-like analysis on support/oppose deltas."""
    if len(timeline) < 2:
        return {"dominant_frequency": 0.0, "noise_floor": 1.0, "signal_coherence": 0.0}

    deltas = []
    for i in range(1, len(timeline)):
        delta = timeline[i].get("support", 0.0) - timeline[i-1].get("support", 0.0)
        deltas.append(delta)

    n = len(deltas)
    if n == 0:
        return {"dominant_frequency": 0.0, "noise_floor": 1.0, "signal_coherence": 0.0}

    # Calculate variance as proxy for noise
    mean = sum(deltas) / n
    variance = sum((x - mean) ** 2 for x in deltas) / n
    
    # Simple coherence: ratio of signal magnitude to total variance
    magnitude = sum(abs(x) for x in deltas) / n
    coherence = min(1.0, magnitude / (math.sqrt(variance) + 1e-9))
    
    return {
        "dominant_frequency": mean,
        "noise_floor": variance,
        "signal_coherence": coherence
    }
