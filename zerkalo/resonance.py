"""Resonance analysis: measuring the persistence and amplification of signals."""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetric(BaseModel):
    """Quantifies how a message signal persists across simulation rounds."""
    message_id: str
    persistence: float = Field(..., ge=0.0, le=1.0)
    amplification: float = Field(..., ge=0.0)
    decay_rate: float = Field(..., ge=0.0, le=1.0)

class ResonanceReport(BaseModel):
    """Aggregated resonance data for a simulation run."""
    run_id: str
    metrics: list[ResonanceMetric]
    mean_persistence: float

def calculate_resonance(timeline: list[dict]) -> list[ResonanceMetric]:
    """Analyze signal propagation across rounds."""
    if not timeline:
        return []
    
    # Track signal strength per message across rounds
    signals: dict[str, list[float]] = {}
    for entry in timeline:
        msgs = entry.get("messages", [])
        for m in msgs:
            mid = m.get("id", "unknown")
            strength = m.get("impact", 0.0)
            if mid not in signals:
                signals[mid] = []
            signals[mid].append(strength)
            
    results = []
    for mid, strengths in signals.items():
        n = len(strengths)
        persistence = sum(1 for s in strengths if s > 0.1) / n
        amplification = max(strengths) / (strengths[0] if strengths[0] > 0 else 0.1)
        decay = (strengths[0] - strengths[-1]) / strengths[0] if strengths[0] > 0 else 0.0
        
        results.append(ResonanceMetric(
            message_id=mid,
            persistence=float(persistence),
            amplification=float(amplification),
            decay_rate=max(0.0, float(decay))
        ))
    return results
