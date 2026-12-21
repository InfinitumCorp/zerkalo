"""Resonance analysis: measuring how well messages align with synthetic public sentiment."""

from __future__ import annotations

from typing import TypedDict
from pydantic import BaseModel

class ResonanceScore(BaseModel):
    """Quantifies the alignment between a message and a segment's core values."""
    alignment: float  # -1.0 to 1.0
    intensity: float  # 0.0 to 1.0
    persistence: float  # 0.0 to 1.0

class ResonanceReport(BaseModel):
    """Aggregated resonance metrics for a simulation run."""
    mean_alignment: float
    peak_intensity: float
    volatility: float

def calculate_resonance(sentiment: float, message_vector: float) -> float:
    """Calculate raw resonance as the product of sentiment alignment and intensity."""
    return max(-1.0, min(1.0, sentiment * message_vector))

def analyze_run_resonance(timeline: list[dict]) -> ResonanceReport:
    """Analyze the resonance trajectory across simulation rounds."""
    if not timeline:
        return ResonanceReport(mean_alignment=0.0, peak_intensity=0.0, volatility=0.0)
    
    alignments = [t.get("resonance", 0.0) for t in timeline]
    mean_alignment = sum(alignments) / len(alignments)
    peak_intensity = max([abs(a) for a in alignments], default=0.0)
    volatility = (max(alignments) - min(alignments)) / 2.0 if alignments else 0.0
    
    return ResonanceReport(
        mean_alignment=mean_alignment,
        peak_intensity=peak_intensity,
        volatility=volatility
    )
