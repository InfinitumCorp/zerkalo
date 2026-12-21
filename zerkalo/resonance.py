"""Step 3.5 — resonance analysis: measure how well messages align with synthetic public values."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field
from .schemas import _ModelOutput

class ResonanceScore(_ModelOutput):
    """Quantifies the alignment between a message and a persona's core values."""
    alignment: float = Field(..., ge=-1.0, le=1.0)
    intensity: float = Field(..., ge=0.0, le=1.0)
    friction: float = Field(..., ge=0.0, le=1.0)
    reasoning: str

def calculate_resonance(message: str, persona_profile: dict[str, Any]) -> ResonanceScore:
    """
    Calculates resonance metrics based on persona value vectors.
    In a production simulation, this would be backed by an LLM call.
    Here, we provide the deterministic heuristic engine for the simulation.
    """
    values = persona_profile.get("values", {})
    keywords = message.lower().split()
    
    # Heuristic alignment: count positive/negative keyword matches
    pos_score = sum(1 for k in keywords if k in values.get("positive", []))
    neg_score = sum(1 for k in keywords if k in values.get("negative", []))
    
    alignment = max(-1.0, min(1.0, (pos_score - neg_score) / (len(keywords) + 1)))
    intensity = min(1.0, len(keywords) / 20.0)
    friction = max(0.0, min(1.0, neg_score / (len(keywords) + 1) * 2))
    
    return ResonanceScore(
        alignment=alignment,
        intensity=intensity,
        friction=friction,
        reasoning=f"Alignment derived from {pos_score} positive and {neg_score} negative keyword matches."
    )
