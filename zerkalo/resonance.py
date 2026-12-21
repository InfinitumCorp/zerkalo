"""Resonance analysis: quantifying the persistence and amplification of messages.

This module calculates the 'echo' factor of simulation messages, determining
how effectively a message penetrates the synthetic public's latent state.
"""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Quantified impact of a message across simulation rounds."""
    persistence: float = Field(..., ge=0.0, le=1.0)
    amplification: float = Field(..., ge=0.0, le=10.0)
    decay_rate: float = Field(..., ge=0.0, le=1.0)

class ResonanceEngine:
    """Calculates resonance based on support delta and timeline entropy."""
    
    @staticmethod
    def calculate(timeline: list[dict]) -> ResonanceMetrics:
        if len(timeline) < 2:
            return ResonanceMetrics(persistence=0.0, amplification=1.0, decay_rate=0.0)
        
        deltas = []
        for i in range(1, len(timeline)):
            prev = timeline[i-1].get("support", 0.0)
            curr = timeline[i].get("support", 0.0)
            deltas.append(curr - prev)
            
        persistence = sum(1 for d in deltas if d > 0) / len(deltas)
        amplification = max(abs(d) for d in deltas) * 10.0
        decay_rate = abs(deltas[-1]) if deltas else 0.0
        
        return ResonanceMetrics(
            persistence=float(persistence),
            amplification=float(amplification),
            decay_rate=float(decay_rate)
        )
