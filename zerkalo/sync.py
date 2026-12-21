"""Step 5 — cross-simulation state synchronization.

Enables the alignment of synthetic public personas across disparate simulation 
runs by calculating the delta between target and source state vectors.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel

class SyncDelta(BaseModel):
    """Represents the transformation required to align persona state."""
    persona_id: str
    drift_magnitude: float
    adjustment_vector: dict[str, float]

def calculate_sync(source_state: dict[str, Any], target_state: dict[str, Any]) -> list[SyncDelta]:
    """
    Computes the delta between two persona states.
    
    Expects states to be dictionaries of persona_id -> {attribute: value}.
    Only numeric attributes are considered for vector adjustment.
    Only personas with non-zero drift are returned.
    """
    deltas = []
    
    for pid, attrs in target_state.items():
        if pid not in source_state:
            continue
            
        src_attrs = source_state[pid]
        adjustment = {}
        total_drift = 0.0
        
        for key, val in attrs.items():
            if isinstance(val, (int, float)) and key in src_attrs:
                diff = val - float(src_attrs[key])
                if diff != 0:
                    adjustment[key] = diff
                    total_drift += abs(diff)
        
        if adjustment:
            deltas.append(SyncDelta(
                persona_id=pid,
                drift_magnitude=total_drift / len(adjustment),
                adjustment_vector=adjustment
            ))
            
    return deltas
