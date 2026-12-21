"""Resonance analysis for cross-simulation signal alignment.

Identifies consistent patterns across multiple Zerkalo runs to distinguish
stochastic noise from structural systemic bias.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field
from .schemas import _ModelOutput

class ResonanceSignal(_ModelOutput):
    """A detected pattern across simulation runs."""
    pattern_id: str
    strength: float = Field(..., ge=0.0, le=1.0)
    consistency: float = Field(..., ge=0.0, le=1.0)
    description: str

class ResonanceReport(_ModelOutput):
    """Aggregated resonance analysis."""
    signals: list[ResonanceSignal]
    confidence_score: float = Field(..., ge=0.0, le=1.0)

def calculate_resonance(runs: list[dict[str, Any]]) -> ResonanceReport:
    """Analyze multiple run summaries for recurring themes."""
    if not runs:
        return ResonanceReport(signals=[], confidence_score=0.0)

    # Simple frequency-based signal detection
    theme_counts: dict[str, int] = {}
    for run in runs:
        themes = run.get("themes", [])
        for theme in themes:
            theme_counts[theme] = theme_counts.get(theme, 0) + 1

    signals = []
    total_runs = len(runs)
    for theme, count in theme_counts.items():
        consistency = count / total_runs
        if consistency > 0.3:  # Threshold for signal significance
            signals.append(ResonanceSignal(
                pattern_id=theme.lower().replace(" ", "_"),
                strength=consistency,
                consistency=consistency,
                description=f"Recurring theme observed in {count} of {total_runs} simulations."
            ))

    return ResonanceReport(
        signals=signals,
        confidence_score=sum(s.strength for s in signals) / len(signals) if signals else 0.0
    )
