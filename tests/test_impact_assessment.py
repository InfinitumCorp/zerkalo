"""Unit tests for the impact_assessment module."""

from __future__ import annotations

import copy

import pytest

from zerkalo.entropy import analyze_timeline_entropy
from zerkalo.impact_assessment import (
    ImpactAssessment,
    assess_impact,
    scalar_entropy,
    shift_timeline,
)


def _timeline() -> list[dict]:
    return [
        {"round": 1, "support": 0.40, "oppose": 0.60},
        {"round": 2, "support": 0.45, "oppose": 0.55},
        {"round": 3, "support": 0.50, "oppose": 0.50},
    ]


def _summary() -> dict:
    return {
        "proposition": "New policy proposal",
        "goal": "50% support",
        "premise": {"key": "value"},
    }


def test_scalar_entropy_handles_scalar():
    assert scalar_entropy(0.25) == pytest.approx(0.25)
    assert scalar_entropy(3) == pytest.approx(3.0)


def test_scalar_entropy_handles_list_of_numbers():
    assert scalar_entropy([0.2, 0.4, 0.6]) == pytest.approx(0.4)


def test_scalar_entropy_handles_list_of_dicts():
    value = [{"round": 1, "entropy": 0.2}, {"round": 2, "entropy": 0.4}]
    assert scalar_entropy(value) == pytest.approx(0.3)


def test_scalar_entropy_handles_mapping():
    assert scalar_entropy({"mean": 0.5, "per_round": [0.4, 0.6]}) == pytest.approx(0.5)


def test_scalar_entropy_empty_is_zero():
    assert scalar_entropy([]) == 0.0
    assert scalar_entropy({}) == 0.0
    assert scalar_entropy(None) == 0.0


def test_impact_description_confidence_buckets():
    high = ImpactAssessment(
        action="Increase funding",
        predicted_impact=0.15,
        confidence_level=0.85,
        entropy_before=0.5,
        entropy_after=0.65,
    )
    assert high.impact_description == (
        "The predicted impact of the action 'Increase funding' is 0.15 with a high confidence level. "
        "Entropy changed from 0.50 to 0.65."
    )

    moderate = high.model_copy(update={"confidence_level": 0.6})
    assert "moderate confidence level" in moderate.impact_description

    low = high.model_copy(update={"confidence_level": 0.2})
    assert "low confidence level" in low.impact_description


def test_shift_timeline_clamps_to_unit_interval():
    timeline = [{"round": 1, "support": 0.98, "oppose": 0.02}]
    shifted = shift_timeline(timeline, 0.05)
    assert shifted[0]["support"] == pytest.approx(1.0)
    assert shifted[0]["oppose"] == pytest.approx(0.0)
    # original untouched
    assert timeline[0]["support"] == pytest.approx(0.98)


def test_assess_impact_consistency():
    timeline = _timeline()
    summary = _summary()
    before = copy.deepcopy(timeline)

    impact = assess_impact("Increase funding", summary, timeline)

    assert impact.action == "Increase funding"
    assert impact.entropy_before == pytest.approx(
        scalar_entropy(analyze_timeline_entropy(timeline))
    )
    assert impact.entropy_after == pytest.approx(
        scalar_entropy(analyze_timeline_entropy(shift_timeline(timeline, 0.05)))
    )
    assert impact.predicted_impact == pytest.approx(
        impact.entropy_after - impact.entropy_before
    )
    assert impact.confidence_level == pytest.approx(0.75)
    assert timeline == before


def test_assess_impact_empty_timeline():
    impact = assess_impact("No-op", _summary(), [])
    assert impact.entropy_before == 0.0
    assert impact.entropy_after == 0.0
    assert impact.predicted_impact == 0.0
    assert impact.confidence_level == pytest.approx(0.6)


def test_assess_impact_without_premise_lowers_confidence():
    timeline = _timeline()
    with_premise = assess_impact("A", _summary(), timeline)
    without_premise = assess_impact("A", {"proposition": "x"}, timeline)
    assert without_premise.confidence_level < with_premise.confidence_level
