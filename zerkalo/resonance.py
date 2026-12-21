"""Resonance analysis for message propagation.

Measures how effectively a message penetrates synthetic public segments
by calculating the alignment between message intent and segment sentiment.
"""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Calculated resonance scores for a simulation run."""
    penetration: float = Field(..., ge=0.0, le=1.0)
    amplification: float = Field(..., ge=-1.0, le=1.0)
    dissonance: float = Field(..., ge=0.0, le=1.0)

class ResonanceReport(BaseModel):
    """Structured resonance analysis output."""
    metrics: ResonanceMetrics
    summary: str
    key_segments: list[str]

def calculate_resonance(timeline: list[dict], segment_data: dict) -> ResonanceMetrics:
    """Calculate resonance based on timeline support shifts and segment density."""
    if not timeline:
        return ResonanceMetrics(penetration=0.0, amplification=0.0, dissonance=0.0)

    # Calculate mean support shift
    shifts = [t.get("support", 0.0) - t.get("oppose", 0.0) for t in timeline]
    avg_shift = sum(shifts) / len(shifts)
    
    # Calculate penetration as normalized activity
    penetration = min(1.0, sum(t.get("activity", 0.0) for t in timeline) / len(timeline))
    
    return ResonanceMetrics(
        penetration=penetration,
        amplification=avg_shift,
        dissonance=1.0 - abs(avg_shift)
    )
