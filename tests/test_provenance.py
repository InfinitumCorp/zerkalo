"""Tests for the provenance ledger and tamper-evident run verification module."""

from __future__ import annotations

from pathlib import Path
import json

from zerkalo.provenance import ProvenanceLedger, compute_hash, verify_run_directory


def test_compute_hash_determinism() -> None:
    data1 = {"round": 1, "support": 0.55}
    data2 = {"support": 0.55, "round": 1}
    h1 = compute_hash(data1)
    h2 = compute_hash(data2)
    assert h1 == h2
    assert len(h1) == 64


def test_ledger_recording_and_verification() -> None:
    ledger = ProvenanceLedger()
    h1 = ledger.record("init", {"config": "test"})
    h2 = ledger.record("step_1", {"support": 0.6})

    assert len(ledger.entries) == 2
    assert ledger.verify() is True

    # Tamper with entry data
    ledger.entries[0]["data"]["config"] = "tampered"
    assert ledger.verify() is False


def test_verify_run_directory_missing(tmp_path: Path) -> None:
    res = verify_run_directory(tmp_path)
    assert res["valid"] is False
    assert res["reason"] == "no_ledger_found"


def test_verify_run_directory_valid(tmp_path: Path) -> None:
    ledger = ProvenanceLedger()
    ledger.record("init", {"world": "alpha"})
    ledger.record("complete", {"status": "ok"})

    ledger_path = tmp_path / "provenance.json"
    ledger_path.write_text(json.dumps(ledger.export(), indent=2), encoding="utf-8")

    res = verify_run_directory(tmp_path)
    assert res["valid"] is True
    assert res["entry_count"] == 2
