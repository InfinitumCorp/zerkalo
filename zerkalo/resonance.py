"""Resonance analysis: quantifying the persistence and amplification of messages.

This module calculates the 'resonance score' of messages across simulation rounds,
tracking how initial sentiment shifts propagate through the synthetic public.
"""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Calculated resonance metrics for a specific message sequence."""
    message_id: str
    persistence: float = Field(..., ge=0.0, le=1.0)
    amplification: float = Field(..., ge=0.0)
    decay_rate: float = Field(..., ge=0.0, le=1.0)

def calculate_resonance(timeline: list[dict]) -> list[ResonanceMetrics]:
    """Analyze message impact across rounds.
    
    Persistence: Ratio of rounds where message influence > 0.
    Amplification: Average change in support delta per round.
    Decay: Rate at which influence drops after peak.
    """
    results = []
    # Group by message_id if present in timeline entries
    messages = {}
    for entry in timeline:
        msg_id = entry.get("message_id", "default")
        if msg_id not in messages:
            messages[msg_id] = []
        messages[msg_id].append(entry)

    for mid, entries in messages.items():
        if len(entries) < 2:
            results.append(ResonanceMetrics(message_id=mid, persistence=0.0, amplification=0.0, decay_rate=0.0))
            continue

        supports = [e.get("support", 0.0) for e in entries]
        persistence = len([s for s in supports if s > 0]) / len(supports)
        
        deltas = [supports[i] - supports[i-1] for i in range(1, len(supports))]
        amplification = sum(d for d in deltas if d > 0) / len(deltas)
        
        peak_idx = supports.index(max(supports))
        decay = 0.0
        if peak_idx < len(supports) - 1:
            decay = (supports[peak_idx] - supports[-1]) / (len(supports) - peak_idx)
            
        results.append(ResonanceMetrics(
            message_id=mid,
            persistence=persistence,
            amplification=amplification,
            decay_rate=decay
        ))
    return results
