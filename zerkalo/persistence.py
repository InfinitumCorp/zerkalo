"""State management for simulation snapshots.

Allows saving and restoring the internal state of the Zerkalo engine to enable
long-running simulations, checkpointing, and deterministic recovery.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import scrub


class SnapshotManager:
    """Handles serialization and deserialization of simulation state."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, state: dict[str, Any]) -> Path:
        """Persist state to a JSON file."""
        path = self.run_dir / f"{name}.json"
        scrubbed = scrub(state)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(scrubbed, f, indent=2, ensure_ascii=False)
        return path

    def load(self, name: str) -> dict[str, Any]:
        """Load state from a JSON file."""
        path = self.run_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Snapshot {name} not found in {self.run_dir}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
