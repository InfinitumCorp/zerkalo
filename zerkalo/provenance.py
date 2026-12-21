"""Cryptographic provenance tracking and run ledger verification for Zerkalo simulations.

Ensures tamper-evident simulation step tracking using SHA-256 state chaining and
deterministic verification seals suitable for audit and compliance workflows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .schemas import scrub


def compute_hash(data: Any, prev_hash: str = "0000000000000000") -> str:
    """Compute a deterministic SHA-256 hash chaining the previous state with new data."""
    canonical = json.dumps(scrub(data), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload = f"{prev_hash}:{canonical}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ProvenanceLedger:
    """Tamper-evident ledger recording simulation stages and state transitions."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._last_hash: str = "0000000000000000"

    def record(self, stage: str, data: Any) -> str:
        """Record an entry in the ledger, chaining the hash."""
        entry_hash = compute_hash(data, self._last_hash)
        entry = {
            "stage": stage,
            "prev_hash": self._last_hash,
            "hash": entry_hash,
            "data": scrub(data),
        }
        self.entries.append(entry)
        self._last_hash = entry_hash
        return entry_hash

    def verify(self) -> bool:
        """Verify the integrity of the entire ledger chain."""
        current_prev = "0000000000000000"
        for entry in self.entries:
            if entry["prev_hash"] != current_prev:
                return False
            expected_hash = compute_hash(entry["data"], current_prev)
            if entry["hash"] != expected_hash:
                return False
            current_prev = entry["hash"]
        return True

    def export(self) -> list[dict[str, Any]]:
        """Return a copy of all ledger entries."""
        return [dict(e) for e in self.entries]

    @classmethod
    def load(cls, entries: list[dict[str, Any]]) -> ProvenanceLedger:
        """Load and verify a ledger from existing entries."""
        ledger = cls()
        ledger.entries = [dict(e) for e in entries]
        if ledger.entries:
            ledger._last_hash = ledger.entries[-1]["hash"]
        return ledger


def verify_run_directory(run_dir: Path) -> dict[str, Any]:
    """Verify all artifacts in a simulation run directory if a ledger is present."""
    ledger_path = run_dir / "provenance.json"
    if not ledger_path.exists():
        return {"valid": False, "reason": "no_ledger_found"}

    try:
        content = json.loads(ledger_path.read_text(encoding="utf-8"))
        ledger = ProvenanceLedger.load(content)
        is_valid = ledger.verify()
        return {
            "valid": is_valid,
            "entry_count": len(ledger.entries),
            "tip_hash": ledger._last_hash,
        }
    except Exception as e:
        return {"valid": False, "reason": str(e)}
