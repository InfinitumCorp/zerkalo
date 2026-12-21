"""Sentiment analysis for Zerkalo simulations.

A small, dependency-free scorer that maps rehearsal messages onto a [-1, 1]
sentiment axis using a fixed lexicon. Deterministic by construction: the same
message always yields the same score, so runs are reproducible.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from pydantic import BaseModel, Field, model_validator

from .schemas import _ModelOutput, clamp

POSITIVE_WORDS: frozenset[str] = frozenset(
    {
        "good",
        "great",
        "excellent",
        "positive",
        "support",
        "favorable",
        "strong",
        "trust",
        "approve",
        "benefit",
    }
)

NEGATIVE_WORDS: frozenset[str] = frozenset(
    {
        "bad",
        "terrible",
        "poor",
        "negative",
        "oppose",
        "unfavorable",
        "weak",
        "distrust",
        "reject",
        "harm",
    }
)


class SentimentAnalysisResult(_ModelOutput):
    """Per-message sentiment plus the mean across the batch."""

    message_sentiments: Dict[int, float] = Field(
        ..., description="Sentiment score per message index, in [-1, 1]"
    )
    average_sentiment: float = Field(
        ..., description="Mean sentiment across all messages, in [-1, 1]"
    )

    @model_validator(mode="after")
    def _validate_scores(self) -> "SentimentAnalysisResult":
        for score in self.message_sentiments.values():
            if not (-1.0 <= score <= 1.0):
                raise ValueError(f"Sentiment score {score} is outside [-1, 1]")
        if not (-1.0 <= self.average_sentiment <= 1.0):
            raise ValueError(
                f"Average sentiment {self.average_sentiment} is outside [-1, 1]"
            )
        return self


def _tokenize(message: str) -> List[str]:
    """Lowercase and split on non-alphanumeric characters."""
    out: List[str] = []
    buf: List[str] = []
    for ch in message.lower():
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf.clear()
    if buf:
        out.append("".join(buf))
    return out


def calculate_message_sentiment(message: str) -> float:
    """Score a single message on [-1, 1] from its positive/negative word balance.

    Returns 0.0 when the message carries no lexicon hits (neutral).
    """
    tokens = _tokenize(message)
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return clamp((pos - neg) / total)


def perform_sentiment_analysis(messages: Sequence[str]) -> SentimentAnalysisResult:
    """Score every message and report the batch mean."""
    per_message: Dict[int, float] = {
        i: calculate_message_sentiment(msg) for i, msg in enumerate(messages)
    }
    if per_message:
        average = sum(per_message.values()) / len(per_message)
    else:
        average = 0.0
    return SentimentAnalysisResult(
        message_sentiments=per_message,
        average_sentiment=clamp(average),
    )
