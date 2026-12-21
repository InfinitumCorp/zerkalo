"""Measure ideological distance and clustering within the synthetic public.

Polarity quantifies the 'distance' between segments based on their response
vectors, identifying if the public is converging, diverging, or fragmenting.
"""

from __future__ import annotations

import math
from typing import Any

def calculate_cosine_distance(v1: list[float], v2: list[float]) -> float:
    """Calculate 1 - cosine similarity between two vectors using stdlib."""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    
    if norm_a == 0 or norm_b == 0:
        return 1.0
    
    similarity = dot_product / (norm_a * norm_b)
    # Clamp to handle floating point precision errors
    return float(max(0.0, min(1.0, 1.0 - similarity)))

def analyze_polarity(segment_responses: dict[str, list[float]]) -> dict[str, float]:
    """Analyze the ideological spread of the public.
    
    Returns:
        - 'mean_distance': Average distance between all segment pairs.
        - 'max_distance': The distance between the two most polarized segments.
        - 'dispersion': Standard deviation of all pairwise distances.
    """
    segments = list(segment_responses.keys())
    if len(segments) < 2:
        return {"mean_distance": 0.0, "max_distance": 0.0, "dispersion": 0.0}

    distances = []
    for i in range(len(segments)):
        for j in range(i + 1, len(segments)):
            d = calculate_cosine_distance(
                segment_responses[segments[i]], 
                segment_responses[segments[j]]
            )
            distances.append(d)

    mean = sum(distances) / len(distances)
    variance = sum((d - mean) ** 2 for d in distances) / len(distances)
    
    return {
        "mean_distance": float(mean),
        "max_distance": float(max(distances)),
        "dispersion": float(math.sqrt(variance))
    }
