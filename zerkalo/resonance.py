"""Resonance analysis for message impact tracking.

Measures how well a message aligns with the underlying fault lines
of a synthetic public, quantifying the 'stickiness' of a proposition.
"""

from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel, Field

from .schemas import _ModelOutput


class ResonanceScore(BaseModel):
    """Quantified impact of a message against a specific fault line."""
    fault_line: str
    intensity: float = Field(..., ge=-1.0, le=1.0)
    alignment: float = Field(..., ge=0.0, le=1.0)
    reasoning: str


class ResonanceReport(_ModelOutput):
    """Aggregated resonance analysis for a simulation run."""
    proposition: str
    scores: list[ResonanceScore]
    overall_resonance: float = Field(..., ge=-1.0, le=1.0)


def calculate_resonance(support: float, opposition: float, volatility: float) -> float:
    """Calculate raw resonance score based on simulation metrics."""
    # Resonance is the net support adjusted by the dampening effect of volatility
    net_support = support - opposition
    return net_support * (1.0 - volatility)


def analyze_impact(proposition: str, fault_lines: list[str], metrics: dict) -> ResonanceReport:
    """Generate a resonance report based on simulation outcomes."""
    scores = []
    for fl in fault_lines:
        # Mock analysis logic for fault line interaction
        scores.append(
            ResonanceScore(
                fault_line=fl,
                intensity=metrics.get("intensity", 0.0),
                alignment=metrics.get("alignment", 0.5),
                reasoning=f"Interaction observed between {proposition} and {fl}."
            )
        )
    
    return ResonanceReport(
        proposition=proposition,
        scores=scores,
        overall_resonance=calculate_resonance(
            metrics.get("support", 0.0),
            metrics.get("opposition", 0.0),
            metrics.get("volatility", 0.0)
        )
    )
