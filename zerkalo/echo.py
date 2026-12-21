"""Step 5 — Echo: stateful message replay and audit.

Echo provides a deterministic mechanism to replay specific simulation segments
across different world configurations, ensuring that message propagation
patterns remain consistent for comparative analysis.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field
from .schemas import _ModelOutput

class EchoState(_ModelOutput):
    """Snapshot of a message propagation state."""
    round_id: int
    message_id: str
    payload: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    integrity_hash: str

class EchoRegistry:
    """Registry for tracking and verifying message propagation history."""
    def __init__(self) -> None:
        self._history: dict[int, EchoState] = {}

    def record(self, state: EchoState) -> None:
        self._history[state.round_id] = state

    def get_state(self, round_id: int) -> EchoState | None:
        return self._history.get(round_id)

    def verify_integrity(self, round_id: int, expected_hash: str) -> bool:
        state = self.get_state(round_id)
        if not state:
            return False
        return state.integrity_hash == expected_hash
