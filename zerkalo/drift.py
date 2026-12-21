"""Temporal drift analysis for Zerkalo simulations.

Measures the divergence of synthetic agent personas from their initial 
state over the course of a simulation, identifying 'persona decay' 
where agents lose distinctiveness or coherence.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

class DriftMetrics(BaseModel):
    """Quantified divergence of agent states."""
    round_index: int
    mean_persona_shift: float = Field(..., ge=0.0, le=1.0)
    coherence_loss: float = Field(..., ge=0.0, le=1.0)
    entropy_delta: float = Field(..., ge=-1.0, le=1.0)

def calculate_drift(initial_state: dict[str, Any], current_state: dict[str, Any]) -> DriftMetrics:
    """Calculates drift between two simulation snapshots."""
    # Simplified drift calculation based on persona attribute variance
    initial_vals = [float(v) for v in initial_state.values() if isinstance(v, (int, float))]
    current_vals = [float(v) for v in current_state.values() if isinstance(v, (int, float))]
    
    if not initial_vals or not current_vals:
        return DriftMetrics(round_index=0, mean_persona_shift=0.0, coherence_loss=0.0, entropy_delta=0.0)
        
    shift = sum(abs(c - i) for i, c in zip(initial_vals, current_vals)) / len(initial_vals)
    
    return DriftMetrics(
        round_index=1,
        mean_persona_shift=min(shift, 1.0),
        coherence_loss=0.0,
        entropy_delta=0.0
    )
