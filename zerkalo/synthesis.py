"""Step 3.5 — Synthesis: Filter and aggregate simulation signals.

Reduces high-dimensional simulation outputs into coherent narrative vectors
by calculating the signal-to-noise ratio across persona clusters.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class SynthesisResult(BaseModel):
    """Aggregated signal strength and narrative coherence score."""
    signal_strength: float = Field(..., ge=0.0, le=1.0)
    coherence: float = Field(..., ge=0.0, le=1.0)
    dominant_themes: list[str]
    noise_floor: float = Field(..., ge=0.0, le=1.0)


def synthesize_signals(timeline: list[dict[str, Any]], threshold: float = 0.2) -> SynthesisResult:
    """
    Analyzes simulation timeline to extract dominant narrative signals.
    Filters out low-impact noise based on the provided threshold.
    """
    if not timeline:
        return SynthesisResult(
            signal_strength=0.0,
            coherence=0.0,
            dominant_themes=[],
            noise_floor=1.0
        )

    # Calculate signal variance across rounds
    supports = [t.get("support", 0.0) for t in timeline if "support" in t]
    if not supports:
        return SynthesisResult(signal_strength=0.0, coherence=0.0, dominant_themes=[], noise_floor=1.0)

    avg_support = sum(supports) / len(supports)
    variance = sum((s - avg_support) ** 2 for s in supports) / len(supports)
    
    # Signal strength is normalized variance
    signal_strength = min(1.0, variance * 10)
    
    # Coherence is inverse of noise floor
    noise_floor = max(0.0, min(1.0, 1.0 - signal_strength))
    coherence = 1.0 - (noise_floor * 0.5)

    return SynthesisResult(
        signal_strength=signal_strength,
        coherence=coherence,
        dominant_themes=["consensus"] if signal_strength > threshold else ["fragmentation"],
        noise_floor=noise_floor
    )
