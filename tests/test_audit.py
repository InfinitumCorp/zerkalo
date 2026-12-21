"""Tests for the Zerkalo audit module."""

import json
from pathlib import Path
import pytest
from zerkalo.audit import canonical_hash, audit_runs, render_audit_markdown, ConfigDrift

def test_canonical_hash_determinism():
    """Ensure hash is independent of key order."""
    data1 = {"a": 1, "b": {"c": 2, "d": 3}}
    data2 = {"b": {"d": 3, "c": 2}, "a": 1}
    assert canonical_hash(data1) == canonical_hash(data2)

def test_audit_identical_runs(tmp_path):
    """Two identical runs should pass audit."""
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    
    summary = {
        "scenario": "test",
        "baseline_support": 0.5,
        "final_support": 0.6,
        "support_delta": 0.1,
        "agents": 100
    }
    
    (run_a / "summary.json").write_text(json.dumps(summary))
    (run_b / "summary.json").write_text(json.dumps(summary))
    
    result = audit_runs(run_a, run_b)
    assert result.reproducible is True
    assert not result.drifts
    assert not result.metric_deltas

def test_audit_drift_detection(tmp_path):
    """Detect structural and metric drifts."""
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    
    summary_a = {
        "scenario": "test",
        "baseline_support": 0.5,
        "final_support": 0.6,
        "agents": 100
    }
    summary_b = {
        "scenario": "test-v2",
        "baseline_support": 0.5,
        "final_support": 0.60001,
        "agents": 100
    }
    
    (run_a / "summary.json").write_text(json.dumps(summary_a))
    (run_b / "summary.json").write_text(json.dumps(summary_b))
    
    # Use small tolerance to trigger metric delta
    result = audit_runs(run_a, run_b, tolerance=1e-9)
    assert result.reproducible is False
    assert any(d.path == "scenario" for d in result.drifts)
    assert "final_support" in result.metric_deltas

def test_render_markdown():
    """Check markdown rendering format."""
    from zerkalo.audit import AuditResult
    
    result = AuditResult(
        reproducible=False,
        left_hash="abc",
        right_hash="def",
        drifts=[ConfigDrift(path="scenario", left="A", right="B")],
        metric_deltas={"final_support": 0.01},
        summary="Audit DRIFT DETECTED: 1 structural drifts, 1 metric deltas."
    )
    
    md = render_audit_markdown(result)
    assert "# Zerkalo Audit Report" in md
    assert "**Status:** FAILED" in md
    assert "| scenario | A | B |" in md
    assert "| final_support | +0.010000 |" in md

def test_audit_missing_files(tmp_path):
    """Handle missing summary files gracefully."""
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    
    result = audit_runs(run_a, run_b)
    assert result.reproducible is True # Both empty is technically identical
    assert result.left_hash == result.right_hash
