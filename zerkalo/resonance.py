"""Resonance analysis: quantifying the persistence and amplification of messages.

This module tracks how specific message vectors propagate through the synthetic
public, measuring the 'echo' effect across simulation rounds.
"""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetric(BaseModel):
    """Quantifies the impact of a message vector over time."""
    message_id: str
    persistence: float = Field(..., ge=0.0, le=1.0)
    amplification: float = Field(..., ge=0.0)
    decay_rate: float = Field(..., ge=0.0, le=1.0)

class ResonanceReport(BaseModel):
    """Aggregated resonance data for a simulation run."""
    run_id: str
    metrics: list[ResonanceMetric]

def calculate_resonance(history: list[dict]) -> list[ResonanceMetric]:
    """Calculate resonance metrics based on message propagation history."""
    if not history:
        return []

    # Group by message_id
    messages: dict[str, list[float]] = {}
    for entry in history:
        mid = entry.get("message_id", "unknown")
        impact = entry.get("impact", 0.0)
        if mid not in messages:
            messages[mid] = []
        messages[mid].append(impact)

    results = []
    for mid, impacts in messages.items():
        n = len(impacts)
        if n == 0:
            continue
            
        persistence = min(1.0, n / 10.0)  # Normalized over 10 rounds
        amplification = sum(impacts) / n if n > 0 else 0.0
        decay = 1.0 - (impacts[-1] / max(impacts) if max(impacts) > 0 else 1.0)
        
        results.append(ResonanceMetric(
            message_id=mid,
            persistence=persistence,
            amplification=amplification,
            decay_rate=decay
        ))
    return results
