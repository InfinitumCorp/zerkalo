"""Impact Analysis Module for Evaluating Message Influence.

Provides deterministic metrics describing how a specific message influenced
public opinion across a simulation timeline: engagement, sentiment, net
support shift, and the Shannon entropy of the support distribution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .schemas import clamp


def _shannon_entropy(values: list[float]) -> float:
    """Shannon entropy (base 2) of a non-negative distribution. Returns 0.0 for empty/zero mass."""
    total = sum(values)
    if total <= 0.0:
        return 0.0
    h = 0.0
    for v in values:
        if v > 0.0:
            p = v / total
            h -= p * math.log2(p)
    return h


class ImpactAnalysis(BaseModel):
    """Per-message impact summary derived from a simulation timeline."""

    message_id: str
    engagement_score: float
    sentiment_score: float
    influence_score: float
    entropy_change: float

    @property
    def normalized_influence(self) -> float:
        """Influence score clamped into [-1, 1]."""
        return clamp(self.influence_score)

    @classmethod
    def from_timeline(cls, timeline: list[dict[str, Any]], message_id: str) -> "ImpactAnalysis":
        """Build an ImpactAnalysis from a timeline and a target message id."""
        if not timeline:
            return cls(
                message_id=message_id,
                engagement_score=0.0,
                sentiment_score=0.0,
                influence_score=0.0,
                entropy_change=0.0,
            )

        initial_support = float(timeline[0].get("support", 0.0))
        final_support = float(timeline[-1].get("support", 0.0))
        influence_score = final_support - initial_support

        relevant = [p for p in timeline if p.get("message_id") == message_id]
        if relevant:
            engagement_score = sum(float(p.get("engagement", 0.0)) for p in relevant) / len(relevant)
            sentiment_score = sum(float(p.get("sentiment", 0.0)) for p in relevant) / len(relevant)
        else:
            engagement_score = 0.0
            sentiment_score = 0.0

        supports = [float(p.get("support", 0.0)) for p in timeline]
        entropy_change = _shannon_entropy(supports)

        return cls(
            message_id=message_id,
            engagement_score=engagement_score,
            sentiment_score=sentiment_score,
            influence_score=influence_score,
            entropy_change=entropy_change,
        )


def calculate_impact(timeline_path: Path, message_id: str) -> ImpactAnalysis:
    """Load a timeline JSON file and compute the impact of a specific message."""
    data = json.loads(Path(timeline_path).read_text(encoding="utf-8"))
    return ImpactAnalysis.from_timeline(data, message_id)
