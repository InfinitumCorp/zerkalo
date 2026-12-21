"""Temporal memory tracking and decay for simulated public messaging."""

from __future__ import annotations

from typing import Any, Dict, List
from pydantic import BaseModel, Field


class MemoryRecord(BaseModel):
    """Represents a recorded message impact at a specific simulation step."""

    step: int
    payload: Dict[str, Any]
    retention: float = Field(default=1.0, ge=0.0, le=1.0)


class ResonanceDecayEngine:
    """Tracks how public memory and message impacts decay over simulation rounds."""

    def __init__(self, half_life_rounds: int = 3, max_capacity: int = 20) -> None:
        self.half_life_rounds = max(1, half_life_rounds)
        self.max_capacity = max_capacity
        self.memory: List[MemoryRecord] = []

    def record_impact(self, step: int, payload: Dict[str, Any]) -> None:
        """Records a new message impact and applies temporal decay to existing memories."""
        decay_factor = 0.5 ** (1.0 / self.half_life_rounds)

        for record in self.memory:
            record.retention *= decay_factor

        self.memory.append(MemoryRecord(step=step, payload=payload, retention=1.0))

        if len(self.memory) > self.max_capacity:
            self.memory.pop(0)

    def synthesize_retained_state(self) -> Dict[str, float]:
        """Synthesizes numeric metrics from memory records weighted by current retention."""
        aggregated: Dict[str, float] = {}
        total_retention = sum(rec.retention for rec in self.memory)

        if total_retention == 0.0:
            return {}

        for record in self.memory:
            weight = record.retention / total_retention
            for key, val in record.payload.items():
                if isinstance(val, (int, float)):
                    aggregated[key] = aggregated.get(key, 0.0) + float(val) * weight

        return aggregated
