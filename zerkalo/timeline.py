"""Analysis of per-round trajectories to detect tipping points and regime shifts."""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel


class RoundPoint(BaseModel):
    """Metrics for a single round of simulation."""

    round: int
    support: float
    opposition: float
    exposure: float
    polarization: float


class TimelineAnalysis(BaseModel):
    """Results of the trajectory analysis."""

    velocity: list[float]
    acceleration: list[float]
    inflection_rounds: list[int]
    cascade_onset_round: int | None
    saturation_round: int | None
    regime_shifts: list[dict[str, Any]]


def render_sparkline(values: Sequence[float], bins: int = 8) -> str:
    """Render a monochrome Unicode block sparkline for a sequence of values."""
    if not values:
        return ""
    
    blocks = " ▂▃▄▅▆▇█"
    v_min = min(values)
    v_max = max(values)
    v_range = v_max - v_min
    
    if v_range == 0:
        return blocks[0] * len(values)
        
    res = []
    for v in values:
        idx = int(((v - v_min) / v_range) * (len(blocks) - 1))
        res.append(blocks[idx])
    return "".join(res)


class Detector:
    """Analyzes a sequence of RoundPoints for structural shifts."""

    def __init__(self, points: list[RoundPoint]):
        self.points = sorted(points, key=lambda p: p.round)
        self.support = [p.support for p in self.points]
        self.opposition = [p.opposition for p in self.points]

    def analyze(self, velocity_threshold: float = 0.05, accel_threshold: float = 0.1) -> TimelineAnalysis:
        """Calculate derivatives and detect critical transitions."""
        n = len(self.support)
        if n < 2:
            return TimelineAnalysis(
                velocity=[], acceleration=[], inflection_rounds=[],
                cascade_onset_round=None, saturation_round=None, regime_shifts=[]
            )

        vel = [0.0] + [self.support[i] - self.support[i-1] for i in range(1, n)]
        accel = [0.0] + [vel[i] - vel[i-1] for i in range(1, n)]

        inflections = []
        for i in range(2, n):
            if (accel[i] > 0 and accel[i-1] < 0) or (accel[i] < 0 and accel[i-1] > 0):
                inflections.append(self.points[i].round)

        onset = None
        for i, v in enumerate(vel):
            if v > velocity_threshold:
                onset = self.points[i].round
                break

        saturation = None
        if onset is not None:
            onset_idx = next(i for i, p in enumerate(self.points) if p.round == onset)
            for i in range(onset_idx + 1, n):
                if vel[i] < (velocity_threshold / 2):
                    saturation = self.points[i].round
                    break

        shifts = []
        for i in range(1, n):
            p_prev = self.points[i-1]
            p_curr = self.points[i]
            
            # Crossing: support was <= opposition, now > or vice versa
            if (p_prev.support <= p_prev.opposition and p_curr.support > p_curr.opposition) or \
               (p_prev.support >= p_prev.opposition and p_curr.support < p_curr.opposition):
                shifts.append({
                    "round": p_curr.round,
                    "type": "crossing",
                    "description": "Support/Opposition crossover"
                })
            
            if abs(accel[i]) > accel_threshold:
                shifts.append({
                    "round": p_curr.round,
                    "type": "shock",
                    "description": "Sharp acceleration"
                })
        
        return TimelineAnalysis(
            velocity=vel, acceleration=accel, inflection_rounds=inflections,
            cascade_onset_round=onset, saturation_round=saturation, regime_shifts=shifts
        )
