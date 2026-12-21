"""Step 3.5 — Sieve: Filter simulation signal from noise.

The Sieve module identifies and suppresses transient artifacts in synthetic 
public opinion data that do not correlate with the underlying fault lines.
"""

from __future__ import annotations

from typing import Any

from .schemas import _ModelOutput


class SieveResult(_ModelOutput):
    """Result of a signal-to-noise filtering operation."""
    filtered_count: int
    noise_threshold: float
    signal_strength: float


def filter_noise(data: list[dict[str, Any]], threshold: float = 0.15) -> tuple[list[dict[str, Any]], SieveResult]:
    """
    Filters out simulation events where the 'impact' or 'resonance' metrics 
    fall below the specified threshold, effectively cleaning the timeline.
    """
    clean_data = []
    noise_count = 0
    
    for entry in data:
        # Extract signal metrics if present, default to 0.0 if missing
        signal = float(entry.get("impact", 0.0))
        
        if abs(signal) >= threshold:
            clean_data.append(entry)
        else:
            noise_count += 1
            
    total = len(data)
    signal_strength = (total - noise_count) / total if total > 0 else 0.0
    
    result = SieveResult(
        filtered_count=noise_count,
        noise_threshold=threshold,
        signal_strength=signal_strength
    )
    
    return clean_data, result
