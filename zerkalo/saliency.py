"""Step 3.5 — measure information density and focus.

Saliency quantifies how much a specific narrative or event dominates the 
synthetic public's attention relative to the background noise of the simulation.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

class SaliencyMetrics(BaseModel):
    """Metrics representing the focus and density of a narrative."""
    focus_score: float = Field(..., ge=0.0, le=1.0)
    density: float = Field(..., ge=0.0)
    noise_ratio: float = Field(..., ge=0.0, le=1.0)

def calculate_saliency(timeline: list[dict[str, Any]], target_topic: str) -> SaliencyMetrics:
    """
    Calculates the saliency of a target topic within the simulation timeline.
    
    Focus score: Proportion of rounds where the topic is mentioned.
    Density: Average sentiment intensity per mention.
    Noise ratio: Inverse of focus, representing background chatter.
    """
    if not timeline:
        return SaliencyMetrics(focus_score=0.0, density=0.0, noise_ratio=1.0)

    mentions = [
        t for t in timeline 
        if target_topic.lower() in str(t.get("content", "")).lower()
    ]
    
    focus = len(mentions) / len(timeline)
    
    if not mentions:
        return SaliencyMetrics(focus_score=0.0, density=0.0, noise_ratio=1.0)
        
    total_intensity = sum(abs(m.get("sentiment", 0.0)) for m in mentions)
    density = total_intensity / len(mentions)
    
    return SaliencyMetrics(
        focus_score=focus,
        density=density,
        noise_ratio=1.0 - focus
    )
