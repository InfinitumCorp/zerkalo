"""Trajectory analysis for Zerkalo simulations.

Calculates the velocity and acceleration of public opinion shifts across
simulation rounds to identify momentum and potential inflection points.
"""

from __future__ import annotations

from typing import Dict, List


class Trajectory:
    """Analyze the shape of a support curve across simulation rounds."""

    def __init__(self, timeline: List[Dict]):
        self.timeline = timeline

    def calculate_velocity(self) -> List[float]:
        """Calculate the rate of change in support between consecutive rounds."""
        velocities: List[float] = []
        for i in range(1, len(self.timeline)):
            v = self.timeline[i]["support"] - self.timeline[i - 1]["support"]
            velocities.append(v)
        return velocities

    def calculate_acceleration(self) -> List[float]:
        """Calculate the change in velocity between consecutive rounds."""
        velocities = self.calculate_velocity()
        accelerations: List[float] = []
        for i in range(1, len(velocities)):
            a = velocities[i] - velocities[i - 1]
            accelerations.append(a)
        return accelerations

    def inflection_points(self) -> List[int]:
        """Return round indices where acceleration changes sign (momentum reversal)."""
        accelerations = self.calculate_acceleration()
        points: List[int] = []
        for i in range(1, len(accelerations)):
            if accelerations[i - 1] * accelerations[i] < 0:
                # The reversal happens at the round corresponding to acceleration index i.
                points.append(i + 1)
        return points

    def momentum_label(self) -> str:
        """Classify the final momentum as 'rising', 'falling', or 'flat'."""
        velocities = self.calculate_velocity()
        if not velocities:
            return "flat"
        final = velocities[-1]
        if final > 1e-9:
            return "rising"
        if final < -1e-9:
            return "falling"
        return "flat"

    def get_summary(self) -> Dict[str, float]:
        """Return aggregate trajectory metrics."""
        velocities = self.calculate_velocity()
        accelerations = self.calculate_acceleration()
        return {
            "avg_velocity": sum(velocities) / len(velocities) if velocities else 0.0,
            "avg_acceleration": sum(accelerations) / len(accelerations) if accelerations else 0.0,
            "final_momentum": velocities[-1] if velocities else 0.0,
        }
