"""Volatility analysis — measure how unstable a simulated public's opinion is across rounds.

Distinct from drift (long-run trend), inertia (resistance to change), and jitter (injected
noise): this module quantifies round-to-round swings in support, counts direction reversals,
and flags rounds whose swing exceeds a threshold. It operates purely on the ``support``
series carried by timeline entries, so it needs no extra run data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@dataclass(frozen=True)
class VolatilityPoint:
    """One round's contribution to the volatility picture."""

    round: int
    support: float
    delta: float
    abs_delta: float
    direction: int


@dataclass(frozen=True)
class VolatilityReport:
    """Aggregate volatility metrics for a support series."""

    points: tuple[VolatilityPoint, ...]
    mean_abs_delta: float
    max_abs_delta: float
    max_round: int
    stability: float
    reversals: int
    unstable_rounds: tuple[int, ...]
    verdict: str


def _series(timeline: Sequence[dict]) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for i, entry in enumerate(timeline):
        rnd = entry.get("round", i + 1)
        sup = entry.get("support", 0.0)
        out.append((int(rnd), float(sup)))
    return out


def _verdict(stability: float) -> str:
    if stability >= 0.85:
        return "stable"
    if stability >= 0.6:
        return "moderate"
    if stability >= 0.35:
        return "unstable"
    return "volatile"


def analyze_volatility(
    timeline: Sequence[dict],
    threshold: float = 0.1,
) -> VolatilityReport:
    """Compute round-to-round volatility of the support series.

    ``threshold`` is the absolute support swing above which a round is flagged unstable.
    """
    series = _series(timeline)
    points: list[VolatilityPoint] = []
    prev: float | None = None
    for rnd, sup in series:
        delta = 0.0 if prev is None else sup - prev
        direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
        points.append(
            VolatilityPoint(
                round=rnd,
                support=sup,
                delta=delta,
                abs_delta=abs(delta),
                direction=direction,
            )
        )
        prev = sup

    deltas = [p.abs_delta for p in points[1:]]
    if deltas:
        mean_abs = sum(deltas) / len(deltas)
        max_abs = max(deltas)
        max_round = points[1 + deltas.index(max_abs)].round
    else:
        mean_abs = 0.0
        max_abs = 0.0
        max_round = points[0].round if points else 0

    stability = _clamp(1.0 - mean_abs / 0.25)

    reversals = 0
    last_dir = 0
    for p in points[1:]:
        if p.direction == 0:
            continue
        if last_dir != 0 and p.direction != last_dir:
            reversals += 1
        last_dir = p.direction

    unstable = tuple(p.round for p in points[1:] if p.abs_delta > threshold)

    return VolatilityReport(
        points=tuple(points),
        mean_abs_delta=mean_abs,
        max_abs_delta=max_abs,
        max_round=max_round,
        stability=stability,
        reversals=reversals,
        unstable_rounds=unstable,
        verdict=_verdict(stability),
    )


def format_volatility_report(report: VolatilityReport) -> str:
    """Render a monochrome text summary of a volatility report."""
    lines = [
        "VOLATILITY REPORT",
        "=================",
        f"rounds: {len(report.points)}",
        f"mean |delta|: {report.mean_abs_delta:.3f}",
        f"max |delta|: {report.max_abs_delta:.3f} (round {report.max_round})",
        f"stability: {report.stability:.2f}",
        f"reversals: {report.reversals}",
        f"verdict: {report.verdict}",
    ]
    if report.unstable_rounds:
        rounds = ", ".join(str(r) for r in report.unstable_rounds)
        lines.append(f"unstable rounds: {rounds}")
    else:
        lines.append("unstable rounds: none")
    return "\n".join(lines)
