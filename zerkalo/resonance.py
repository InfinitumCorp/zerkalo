"""Resonance analysis: quantifying the persistence and amplification of messages.

This module tracks how specific message vectors propagate through the synthetic
public, measuring the 'echo' effect across simulation rounds.
"""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetric(BaseModel):
    """Quantifies the persistence of a message vector."""
    message_id: str
    amplification_factor: float = Field(..., ge=0.0)
    decay_rate: float = Field(..., ge=0.0, le=1.0)
    persistence_score: float = Field(..., ge=0.0, le=1.0)

class ResonanceReport(BaseModel):
    """Aggregated resonance data for a simulation run."""
    run_id: str
    metrics: list[ResonanceMetric]

def calculate_resonance(timeline: list[dict]) -> ResonanceReport:
    """Analyze message propagation across simulation rounds."""
    if not timeline:
        return ResonanceReport(run_id="unknown", metrics=[])

    # Extract unique messages and their support delta per round
    message_impacts: dict[str, list[float]] = {}
    for entry in timeline:
        msgs = entry.get("messages", [])
        for msg in msgs:
            mid = msg.get("id", "unknown")
            impact = msg.get("impact", 0.0)
            if mid not in message_impacts:
                message_impacts[mid] = []
            message_impacts[mid].append(impact)

    metrics = []
    for mid, impacts in message_impacts.items():
        if not impacts:
            continue
        
        avg_impact = sum(impacts) / len(impacts)
        # Persistence: how often the message reappears
        persistence = len(impacts) / len(timeline)
        # Decay: simple linear slope of impact over time
        decay = 1.0 - (impacts[-1] / max(impacts) if max(impacts) > 0 else 1.0)
        
        metrics.append(ResonanceMetric(
            message_id=mid,
            amplification_factor=avg_impact,
            decay_rate=decay,
            persistence_score=persistence
        ))

    return ResonanceReport(run_id="current", metrics=metrics)
