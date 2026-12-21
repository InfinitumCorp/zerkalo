"""Unit tests for the impact_analysis module."""

import json
from pathlib import Path

import pytest

from zerkalo.impact_analysis import ImpactAnalysis, _shannon_entropy, calculate_impact


@pytest.fixture
def mock_timeline(tmp_path: Path) -> Path:
    timeline_data = [
        {"round": 1, "support": 0.3, "oppose": 0.7, "message_id": "msg1", "engagement": 10, "sentiment": 0.5},
        {"round": 2, "support": 0.4, "oppose": 0.6, "message_id": "msg1", "engagement": 15, "sentiment": 0.6},
        {"round": 3, "support": 0.5, "oppose": 0.5, "message_id": "msg1", "engagement": 20, "sentiment": 0.7},
    ]
    timeline_file = tmp_path / "timeline.json"
    timeline_file.write_text(json.dumps(timeline_data), encoding="utf-8")
    return timeline_file


def test_impact_analysis_from_timeline(mock_timeline: Path):
    timeline_data = json.loads(mock_timeline.read_text(encoding="utf-8"))
    impact = ImpactAnalysis.from_timeline(timeline_data, "msg1")
    assert impact.message_id == "msg1"
    assert impact.engagement_score == 15.0
    assert impact.sentiment_score == 0.6
    assert impact.influence_score == pytest.approx(0.2)
    assert impact.normalized_influence == pytest.approx(0.2)


def test_calculate_impact(mock_timeline: Path):
    impact = calculate_impact(mock_timeline, "msg1")
    assert impact.message_id == "msg1"
    assert impact.engagement_score == 15.0
    assert impact.sentiment_score == 0.6
    assert impact.influence_score == pytest.approx(0.2)


def test_entropy_change(mock_timeline: Path):
    impact = calculate_impact(mock_timeline, "msg1")
    expected = _shannon_entropy([0.3, 0.4, 0.5])
    assert impact.entropy_change == pytest.approx(expected)


def test_missing_message_id(mock_timeline: Path):
    impact = calculate_impact(mock_timeline, "unknown")
    assert impact.engagement_score == 0.0
    assert impact.sentiment_score == 0.0
    assert impact.influence_score == pytest.approx(0.2)


def test_empty_timeline():
    impact = ImpactAnalysis.from_timeline([], "msg1")
    assert impact.engagement_score == 0.0
    assert impact.sentiment_score == 0.0
    assert impact.influence_score == 0.0
    assert impact.entropy_change == 0.0


def test_shannon_entropy_zero_mass():
    assert _shannon_entropy([]) == 0.0
    assert _shannon_entropy([0.0, 0.0]) == 0.0
