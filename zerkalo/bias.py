"""Bias detection and simulation fidelity metrics.

Analyzes simulation outputs to detect common LLM artifacts like acquiescence bias,
demographic skew in participation, and polarization collapse.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .schemas import clamp


class BiasReport(BaseModel):
    """Statistical analysis of potential biases in a simulation run."""

    acquiescence: float
    """Tendency of the synthetic public to agree with the proposition (0.0 to 1.0)."""

    polarization: float
    """Degree of divergence in opinions (0.0 = consensus, 1.0 = total split)."""

    participation_skew: float
    """How much a few segments dominate the conversation (0.0 = equal, 1.0 = monopoly)."""

    fidelity_score: float
    """Overall confidence in the simulation's neutrality (0.0 to 1.0)."""


def analyze_run(summary: dict[str, Any], timeline: list[dict[str, Any]]) -> BiasReport:
    """Calculate bias metrics from simulation summary and timeline data."""
    if not timeline:
        return BiasReport(
            acquiescence=0.5,
            polarization=0.0,
            participation_skew=0.0,
            fidelity_score=0.5,
        )

    # Acquiescence: average support across all rounds
    avg_support = sum(t.get("support", 0.5) for t in timeline) / len(timeline)
    
    # Polarization: variance of support
    supports = [t.get("support", 0.5) for t in timeline]
    variance = sum((s - avg_support) ** 2 for s in supports) / len(supports)
    polarization = clamp(variance * 4.0, 0.0, 1.0)

    # Participation Skew: simple Gini-like proxy based on segment activity
    segments = summary.get("segment_activity", {})
    if segments:
        counts = list(segments.values())
        total = sum(counts)
        avg = total / len(counts)
        skew = sum(abs(c - avg) for c in counts) / (total + 1e-9)
        participation_skew = clamp(skew, 0.0, 1.0)
    else:
        participation_skew = 0.0

    fidelity = clamp(1.0 - (polarization * 0.3 + participation_skew * 0.3), 0.0, 1.0)

    return BiasReport(
        acquiescence=clamp(avg_support, 0.0, 1.0),
        polarization=polarization,
        participation_skew=participation_skew,
        fidelity_score=fidelity,
    )
