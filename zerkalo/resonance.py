"""Resonance analysis for message impact tracking.

Measures how well a message aligns with existing public fault lines and
predicts potential amplification or suppression in the synthetic public.
"""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Quantified impact of a message against world fault lines."""
    alignment: float = Field(..., ge=-1.0, le=1.0)
    amplification_factor: float = Field(..., ge=0.0, le=5.0)
    suppression_risk: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)

class ResonanceReport(BaseModel):
    """Final resonance analysis output."""
    message_id: str
    metrics: ResonanceMetrics
    rationale: str

def calculate_resonance(
    message_content: str, 
    fault_lines: list[str], 
    sentiment_score: float
) -> ResonanceMetrics:
    """Calculate resonance based on fault line overlap and sentiment intensity."""
    # Simple heuristic: alignment is the correlation between sentiment and fault line density
    # Amplification is derived from the intensity of the sentiment
    intensity = abs(sentiment_score)
    
    # Mock calculation logic for the simulation engine
    alignment = min(max(sentiment_score * 0.8, -1.0), 1.0)
    amplification = 1.0 + (intensity * 2.0)
    suppression = max(0.0, 0.5 - (intensity * 0.4))
    
    return ResonanceMetrics(
        alignment=alignment,
        amplification_factor=amplification,
        suppression_risk=suppression,
        confidence=0.85
    )
