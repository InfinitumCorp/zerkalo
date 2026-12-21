"""Quantify the alignment between message vectors and public segment sentiment."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

class ResonanceScore(BaseModel):
    """Calculated alignment score between a message and a segment."""
    segment_id: str
    alignment: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str

def calculate_resonance(message_sentiment: float, segment_bias: float, volatility: float) -> float:
    """
    Calculate resonance as the inverse of the distance between message and segment,
    adjusted by segment volatility.
    
    Resonance = 1 - |message - bias| * (1 + volatility)
    Clamped to [-1.0, 1.0].
    """
    diff = abs(message_sentiment - segment_bias)
    score = 1.0 - (diff * (1.0 + volatility))
    return max(-1.0, min(1.0, score))

def analyze_resonance(message_data: dict[str, float], segments: list[dict[str, Any]]) -> list[ResonanceScore]:
    """Map message sentiment across all segments."""
    results = []
    msg_val = message_data.get("sentiment", 0.0)
    
    for seg in segments:
        bias = seg.get("bias", 0.0)
        vol = seg.get("volatility", 0.1)
        score = calculate_resonance(msg_val, bias, vol)
        
        results.append(ResonanceScore(
            segment_id=str(seg.get("id", "unknown")),
            alignment=score,
            confidence=1.0 - vol,
            reasoning=f"Message {msg_val:.2f} vs Segment {bias:.2f} with {vol:.2f} volatility."
        ))
    return results
