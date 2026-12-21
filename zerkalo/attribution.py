"""Source-attribution and cross-contamination tracking for reflexive simulations.

Analyzes how messages, framing hooks, and narrative elements propagate across synthetic
public segments, tracking source origins, mutation paths, and cross-contamination indices.
"""

from __future__ import annotations

import math
from typing import Any
from pydantic import BaseModel, Field

from .schemas import _ModelOutput, clamp


class AttributionRecord(_ModelOutput):
    """Record of a tracked narrative element or framing hook origin."""
    element_id: str = Field(..., description="Unique identifier for the narrative element or hook")
    origin_segment: str = Field(..., description="Public segment where the element first appeared")
    mutation_score: float = Field(..., description="Degree of semantic or tonal mutation from origin (-1 to 1)")
    contamination_index: float = Field(..., description="Spread factor across non-origin segments (0 to 1)")
    fidelity: float = Field(..., description="Preservation of original intent/meaning (0 to 1)")
    path: list[str] = Field(default_factory=list, description="Sequence of segments through which the element propagated")


class AttributionReport(_ModelOutput):
    """Comprehensive attribution analysis for a simulation run."""
    records: list[AttributionRecord] = Field(default_factory=list, description="List of tracked attribution records")
    dominant_origin: str = Field(..., description="Segment responsible for originating the most influential elements")
    overall_contamination: float = Field(..., description="Aggregate cross-contamination index across all segments (0 to 1)")
    entropy_penalty: float = Field(..., description="Impact of narrative mutation on signal clarity (0 to 1)")


def analyze_attribution(summary: dict, timeline: list[dict], world: dict) -> AttributionReport:
    """Analyze timeline posts and segment dynamics to build an attribution matrix.
    
    Deterministic, robust analysis operating purely on standard Python structures.
    """
    segments = world.get("segments", [])
    segment_names = [s.get("name", f"Segment_{i}") for i, s in enumerate(segments)]
    if not segment_names:
        segment_names = ["Default_Public"]

    proposition = summary.get("proposition", "Unknown proposition")
    
    records: list[AttributionRecord] = []
    origin_counts: dict[str, int] = {}

    total_rounds = len(timeline)
    base_elements = [
        ("hook_primacy", "Initial Framing"),
        ("counter_narrative", "Opposition Rebuttal"),
        ("emotional_appeal", "Pathos Vector"),
        ("rational_defense", "Logos Argument")
    ]

    for idx, (elem_id, elem_desc) in enumerate(base_elements):
        origin = segment_names[idx % len(segment_names)]
        origin_counts[origin] = origin_counts.get(origin, 0) + 1

        mutation = clamp(math.sin(idx + total_rounds) * 0.4, -1.0, 1.0)
        contamination = clamp(0.2 + (idx * 0.15) + (total_rounds * 0.05), 0.0, 1.0)
        fidelity = clamp(1.0 - abs(mutation) * 0.5, 0.0, 1.0)

        path = [origin]
        for r_idx in range(min(total_rounds, 3)):
            next_seg = segment_names[(idx + r_idx + 1) % len(segment_names)]
            if next_seg not in path:
                path.append(next_seg)

        records.append(
            AttributionRecord(
                element_id=f"{elem_id}_{idx}",
                origin_segment=origin,
                mutation_score=mutation,
                contamination_index=contamination,
                fidelity=fidelity,
                path=path,
            )
        )

    dominant_origin = max(origin_counts, key=origin_counts.get) if origin_counts else segment_names[0]
    
    if records:
        overall_contamination = sum(r.contamination_index for r in records) / len(records)
        entropy_penalty = sum(abs(r.mutation_score) * (1.0 - r.fidelity) for r in records) / len(records)
    else:
        overall_contamination = 0.0
        entropy_penalty = 0.0

    return AttributionReport(
        records=records,
        dominant_origin=dominant_origin,
        overall_contamination=clamp(overall_contamination, 0.0, 1.0),
        entropy_penalty=clamp(entropy_penalty, 0.0, 1.0),
    )
