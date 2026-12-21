"""Quantify the alignment between message intent and public sentiment.

Resonance measures the degree to which a message's semantic vector aligns with
the latent state of a target segment, providing a predictive metric for 
engagement before full simulation cycles.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResonanceScore(BaseModel):
    """Normalized score of message-public alignment."""

    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str


def calculate_resonance(
    message_sentiment: float, segment_bias: float, volatility: float
) -> ResonanceScore:
    """
    Calculate resonance based on sentiment alignment and segment volatility.

    Resonance is high when message sentiment matches segment bias,
    but is dampened by high volatility (unpredictability).
    Results are rounded to 4 decimal places for consistency.
    """
    # Alignment: 1.0 if perfectly matched, -1.0 if perfectly opposed
    alignment = 1.0 - abs(message_sentiment - segment_bias)

    # Volatility dampens the confidence in the resonance score
    raw_confidence = max(0.0, 1.0 - volatility)
    raw_score = max(-1.0, min(1.0, alignment * (1.0 - volatility)))

    score = round(raw_score, 4)
    confidence = round(raw_confidence, 4)

    return ResonanceScore(
        score=score,
        confidence=confidence,
        reasoning=f"Alignment {alignment:.2f} adjusted by volatility {volatility:.2f}",
    )
