"""Quantify the alignment between message vectors and persona cluster centroids."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

class ResonanceScore(BaseModel):
    """Alignment metric between a message and a persona segment."""
    score: float  # [-1.0, 1.0]
    confidence: float  # [0.0, 1.0]
    reasoning: str

def calculate_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def evaluate_resonance(message_embedding: list[float], cluster_centroid: list[float]) -> ResonanceScore:
    """Evaluate how well a message resonates with a specific persona cluster."""
    similarity = calculate_cosine_similarity(message_embedding, cluster_centroid)
    
    # Confidence is based on vector magnitude (signal strength)
    norm_msg = math.sqrt(sum(x * x for x in message_embedding))
    confidence = min(1.0, norm_msg)
    
    return ResonanceScore(
        score=float(similarity),
        confidence=float(confidence),
        reasoning=f"Cosine similarity of {similarity:.3f} with cluster centroid."
    )
