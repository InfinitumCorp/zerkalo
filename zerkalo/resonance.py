"""Resonance engine: measures the alignment between message vectors and audience segments."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

class ResonanceScore(BaseModel):
    """Alignment score between a message and a segment."""
    segment_id: str
    alignment: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str

class ResonanceEngine:
    """Calculates how well a message resonates with specific world segments."""
    
    def __init__(self, world_data: dict[str, Any]):
        self.world = world_data
        self.segments = world_data.get("segments", {})

    def calculate(self, message_vector: dict[str, float]) -> list[ResonanceScore]:
        """
        Computes resonance scores using weighted average of dimension alignment.
        """
        results = []
        for sid, segment in self.segments.items():
            profile = segment.get("profile", {})
            weighted_sum = 0.0
            total_weight = 0.0
            
            for dim, intensity in message_vector.items():
                if dim in profile:
                    # Weight is the absolute intensity of the message dimension
                    weight = abs(intensity)
                    # Contribution is the product of intensities
                    weighted_sum += (intensity * profile[dim]) * weight
                    total_weight += weight
            
            final_score = weighted_sum / total_weight if total_weight > 0 else 0.0
            results.append(ResonanceScore(
                segment_id=sid,
                alignment=max(-1.0, min(1.0, final_score)),
                confidence=0.85,
                reasoning=f"Calculated against {len(profile)} dimensions."
            ))
        return results
