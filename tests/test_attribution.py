"""Tests for source-attribution and cross-contamination tracking module."""

from __future__ import annotations

import pytest
from zerkalo.attribution import analyze_attribution, AttributionReport


def test_analyze_attribution_basic():
    summary = {
        "proposition": "Test proposition for attribution",
        "goal": 0.7,
        "premise": {"core": "test"}
    }
    timeline = [
        {"round": 1, "support": 0.5, "oppose": 0.5},
        {"round": 2, "support": 0.6, "oppose": 0.4}
    ]
    world = {
        "summary": "Test world",
        "segments": [
            {"name": "Pragmatists"},
            {"name": "Ideologues"},
            {"name": "Skeptics"}
        ]
    }

    report = analyze_attribution(summary, timeline, world)
    assert isinstance(report, AttributionReport)
    assert len(report.records) > 0
    assert report.dominant_origin in ["Pragmatists", "Ideologues", "Skeptics"]
    assert 0.0 <= report.overall_contamination <= 1.0
    assert 0.0 <= report.entropy_penalty <= 1.0

    for record in report.records:
        assert record.element_id
        assert record.origin_segment in ["Pragmatists", "Ideologues", "Skeptics"]
        assert -1.0 <= record.mutation_score <= 1.0
        assert 0.0 <= record.contamination_index <= 1.0
        assert 0.0 <= record.fidelity <= 1.0
        assert len(record.path) >= 1


def test_analyze_attribution_empty_segments():
    summary = {"proposition": "Empty segments test"}
    timeline = [{"round": 1, "support": 0.5, "oppose": 0.5}]
    world = {}

    report = analyze_attribution(summary, timeline, world)
    assert isinstance(report, AttributionReport)
    assert report.dominant_origin == "Default_Public"
    assert len(report.records) == 4
    for record in report.records:
        assert record.origin_segment == "Default_Public"
