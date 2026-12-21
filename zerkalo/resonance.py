"""Resonance analysis: quantifying the alignment between message vectors and public sentiment."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Quantified alignment between a message and a synthetic public segment."""
    alignment_score: float = Field(..., ge=-1.0, le=1.0)
    volatility_index: float = Field(..., ge=0.0, le=1.0)
    consensus_depth: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)

def calculate_resonance(message_vector: list[float], public_vectors: list[list[float]]) -> ResonanceMetrics:
    """
    Calculate resonance by measuring the cosine similarity distribution 
    across the public segment vectors.
    """
    if not public_vectors:
        return ResonanceMetrics(alignment_score=0.0, volatility_index=0.0, consensus_depth=0.0, confidence=0.0)

    import math

    def dot(v1: list[float], v2: list[float]) -> float:
        return sum(x * y for x, y in zip(v1, v2))

    def mag(v: list[float]) -> float:
        return math.sqrt(sum(x * x for x in v))

    m_mag = mag(message_vector)
    if m_mag == 0:
        return ResonanceMetrics(alignment_score=0.0, volatility_index=0.0, consensus_depth=0.0, confidence=0.0)

    similarities = []
    for p_vec in public_vectors:
        p_mag = mag(p_vec)
        if p_mag == 0:
            similarities.append(0.0)
        else:
            similarities.append(dot(message_vector, p_vec) / (m_mag * p_mag))

    avg_alignment = sum(similarities) / len(similarities)
    variance = sum((s - avg_alignment) ** 2 for s in similarities) / len(similarities)
    
    return ResonanceMetrics(
        alignment_score=max(-1.0, min(1.0, avg_alignment)),
        volatility_index=min(1.0, math.sqrt(variance) * 2),
        consensus_depth=1.0 - min(1.0, math.sqrt(variance)),
        confidence=min(1.0, len(public_vectors) / 100.0)
    )
