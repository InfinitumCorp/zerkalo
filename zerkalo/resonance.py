"""Resonance analysis: quantifying the persistence and amplification of messages across simulation rounds."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResonanceMetric(BaseModel):
    """Quantifies how a message propagates through the synthetic public."""

    message_id: str
    round_index: int
    persistence: float = Field(..., ge=0.0, le=1.0)
    amplification: float = Field(..., ge=0.0)
    echo_index: float = Field(..., ge=0.0, le=1.0)


class ResonanceReport(BaseModel):
    """Aggregated resonance data for a simulation run."""

    run_id: str
    metrics: list[ResonanceMetric]


def calculate_resonance(timeline: list[dict], message_id: str) -> list[ResonanceMetric]:
    """
    Calculates resonance metrics based on message presence and sentiment shifts.

    Persistence: Ratio of rounds the message has been active up to the current round.
    Amplification: Product of support and exposure, representing total impact volume.
    Echo Index: Captured from sentiment variance, representing fragmentation of response.
    """
    results = []
    appearances_so_far = 0

    for i, entry in enumerate(timeline):
        messages = entry.get("messages", [])
        msg_data = next((m for m in messages if m.get("id") == message_id), None)

        if not msg_data:
            continue

        appearances_so_far += 1
        support = float(entry.get("support", 0.0))
        exposure = float(msg_data.get("exposure", 0.0))
        variance = float(entry.get("sentiment_variance", 0.0))

        # Persistence is the consistency of the message appearing in the timeline
        persistence = appearances_so_far / (i + 1)

        # Amplification is the volume of impact (reach * sentiment)
        amplification = support * exposure

        results.append(
            ResonanceMetric(
                message_id=message_id,
                round_index=i,
                persistence=persistence,
                amplification=amplification,
                echo_index=min(max(variance, 0.0), 1.0),
            )
        )
    return results
