"""Impact assessment: estimate how a proposed action shifts the simulated public.

Given a run's timeline (per-round support/oppose), this module applies a simple,
deterministic perturbation representing an action and reports the resulting change
in timeline entropy as a scalar impact estimate.
"""

from __future__ import annotations

from typing import Any, List

from pydantic import BaseModel

from .entropy import analyze_timeline_entropy
from .schemas import clamp

DEFAULT_SHIFT = 0.05


def _as_float(value: Any) -> float | None:
    """Return ``value`` as a float when it is a real number, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _num(value: Any, default: float = 0.0) -> float:
    """Best-effort numeric coercion used when reading timeline fields."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def scalar_entropy(value: Any) -> float:
    """Collapse whatever ``analyze_timeline_entropy`` returns into a single number.

    The entropy helper may return a scalar, a per-round list, or a mapping with a
    summary field. We take the first numeric summary we can find, falling back to
    the mean of numeric leaves, and finally to ``0.0`` for empty input.
    """
    direct = _as_float(value)
    if direct is not None:
        return direct

    if isinstance(value, dict):
        for key in ("entropy", "mean", "value", "score", "total"):
            if key in value:
                return scalar_entropy(value[key])
        numbers = [n for n in (_as_float(v) for v in value.values()) if n is not None]
        return sum(numbers) / len(numbers) if numbers else 0.0

    if isinstance(value, (list, tuple)):
        numbers = [scalar_entropy(v) for v in value]
        return sum(numbers) / len(numbers) if numbers else 0.0

    return 0.0


def _entropy_of(timeline: List[dict]) -> float:
    """Scalar entropy for a timeline, guarding the empty case."""
    if not timeline:
        return 0.0
    return scalar_entropy(analyze_timeline_entropy(timeline))


def shift_timeline(timeline: List[dict], shift: float = DEFAULT_SHIFT) -> List[dict]:
    """Return a copy of ``timeline`` with support raised and oppose lowered by ``shift``.

    Values are clamped to ``[0.0, 1.0]`` and the input list is never mutated.
    """
    shifted: List[dict] = []
    for entry in timeline:
        new_entry = dict(entry)
        if "support" in new_entry:
            new_entry["support"] = clamp(_num(new_entry["support"]) + shift, 0.0, 1.0)
        if "oppose" in new_entry:
            new_entry["oppose"] = clamp(_num(new_entry["oppose"]) - shift, 0.0, 1.0)
        shifted.append(new_entry)
    return shifted


def _confidence(timeline: List[dict], summary: dict) -> float:
    """Deterministic confidence score in ``[0.0, 1.0]``.

    More rounds and a stated premise both raise confidence; the formula is fixed so
    results are reproducible across runs.
    """
    base = 0.5 + 0.05 * len(timeline)
    if isinstance(summary, dict) and summary.get("premise"):
        base += 0.1
    return round(min(1.0, max(0.0, base)), 4)


class ImpactAssessment(BaseModel):
    action: str
    predicted_impact: float
    confidence_level: float
    entropy_before: float
    entropy_after: float

    @property
    def impact_description(self) -> str:
        """Human-readable summary of the predicted impact and confidence."""
        if self.confidence_level >= 0.8:
            confidence_desc = "high"
        elif self.confidence_level >= 0.5:
            confidence_desc = "moderate"
        else:
            confidence_desc = "low"

        return (
            f"The predicted impact of the action '{self.action}' is {self.predicted_impact:.2f} "
            f"with a {confidence_desc} confidence level. Entropy changed from {self.entropy_before:.2f} "
            f"to {self.entropy_after:.2f}."
        )


def assess_impact(
    action: str,
    summary: dict,
    timeline: List[dict],
    shift: float = DEFAULT_SHIFT,
) -> ImpactAssessment:
    """Assess the impact of ``action`` on the simulation timeline.

    The action is modelled as a uniform ``shift`` applied to every round's support
    and oppose shares. The predicted impact is the resulting change in scalar
    timeline entropy.
    """
    entropy_before = _entropy_of(timeline)
    simulated = shift_timeline(timeline, shift)
    entropy_after = _entropy_of(simulated)
    predicted_impact = entropy_after - entropy_before
    confidence_level = _confidence(timeline, summary)

    return ImpactAssessment(
        action=action,
        predicted_impact=predicted_impact,
        confidence_level=confidence_level,
        entropy_before=entropy_before,
        entropy_after=entropy_after,
    )
