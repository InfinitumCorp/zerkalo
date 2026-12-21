"""Step 3.5 — track state drift: measure how much the synthetic public's internal
logic shifts between simulation rounds, independent of the proposition outcome.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel

class InertiaState(BaseModel):
    """Snapshot of the internal state of a persona or segment."""
    round_id: int
    sentiment_vector: dict[str, float]
    belief_anchors: list[str]
    volatility: float

def calculate_drift(prev: InertiaState, current: InertiaState) -> float:
    """Calculate the Euclidean distance between sentiment vectors to quantify drift."""
    keys = set(prev.sentiment_vector.keys()) | set(current.sentiment_vector.keys())
    squared_diff = 0.0
    for k in keys:
        v1 = prev.sentiment_vector.get(k, 0.0)
        v2 = current.sentiment_vector.get(k, 0.0)
        squared_diff += (v1 - v2) ** 2
    return squared_diff ** 0.5

def assess_stability(history: list[InertiaState]) -> float:
    """Return the average drift across the simulation timeline."""
    if len(history) < 2:
        return 0.0
    total_drift = sum(
        calculate_drift(history[i], history[i+1]) 
        for i in range(len(history) - 1)
    )
    return total_drift / (len(history) - 1)
