"""Resonance analysis: quantifying the alignment between synthetic public segments and message vectors."""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel, Field

class ResonanceScore(BaseModel):
    """Quantified alignment between a message and a segment's internal state."""
    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str

class ResonanceEngine:
    """Calculates how well a message vector resonates with a segment's belief distribution."""
    
    @staticmethod
    def calculate(segment_beliefs: list[float], message_vector: list[float]) -> ResonanceScore:
        """
        Computes cosine similarity between belief distribution and message vector.
        
        Args:
            segment_beliefs: Normalized vector of belief weights.
            message_vector: Normalized vector of message intent.
        """
        if not segment_beliefs or not message_vector or len(segment_beliefs) != len(message_vector):
            return ResonanceScore(score=0.0, confidence=0.0, reasoning="Dimension mismatch.")
            
        dot_product = sum(s * m for s, m in zip(segment_beliefs, message_vector))
        magnitude_s = sum(s**2 for s in segment_beliefs)**0.5
        magnitude_m = sum(m**2 for m in message_vector)**0.5
        
        if magnitude_s == 0 or magnitude_m == 0:
            return ResonanceScore(score=0.0, confidence=0.0, reasoning="Zero magnitude vector.")
            
        score = dot_product / (magnitude_s * magnitude_m)
        return ResonanceScore(
            score=round(score, 4),
            confidence=0.95,
            reasoning="Calculated via cosine similarity of normalized belief vectors."
        )
