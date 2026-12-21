"""Resonance analysis: measuring the amplification of signals across synthetic publics."""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Quantified impact of a message across the simulation timeline."""
    amplitude: float = Field(..., ge=0.0, le=1.0)
    persistence: float = Field(..., ge=0.0, le=1.0)
    diffusion: float = Field(..., ge=0.0, le=1.0)
    feedback_loop_index: float = Field(..., ge=0.0, le=1.0)

def calculate_resonance(timeline: list[dict]) -> ResonanceMetrics:
    """
    Analyzes the timeline to determine how effectively a message resonated.
    Amplitude: Peak support delta.
    Persistence: Duration of support above baseline.
    Diffusion: Rate of change in support across rounds.
    Feedback: Variance in support stability.
    """
    if not timeline:
        return ResonanceMetrics(amplitude=0, persistence=0, diffusion=0, feedback_loop_index=0)

    supports = [t.get("support", 0.0) for t in timeline]
    peak = max(supports)
    baseline = supports[0]
    
    amplitude = max(0.0, peak - baseline)
    persistence = sum(1 for s in supports if s >= (baseline + amplitude * 0.5)) / len(supports)
    
    diffs = [abs(supports[i] - supports[i-1]) for i in range(1, len(supports))]
    diffusion = sum(diffs) / len(diffs) if diffs else 0.0
    
    # Feedback loop index: inverse of variance in support changes
    variance = sum((d - diffusion) ** 2 for d in diffs) / len(diffs) if len(diffs) > 1 else 1.0
    feedback = 1.0 / (1.0 + variance)
    
    return ResonanceMetrics(
        amplitude=float(min(1.0, amplitude)),
        persistence=float(persistence),
        diffusion=float(min(1.0, diffusion)),
        feedback_loop_index=float(feedback)
    )
