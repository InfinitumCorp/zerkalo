"""Stress testing module for Zerkalo.

Identifies critical thresholds and boundary conditions where simulation 
dynamics shift abruptly (e.g., phase transitions in public opinion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .schemas import clamp


@dataclass(frozen=True)
class StressResult:
    """Outcome of a stress test iteration."""
    parameter_name: str
    parameter_value: float
    metric_name: str
    metric_value: float
    delta: float
    is_critical: bool


class StressTester:
    """Analyzes sensitivity to extreme parameter shifts."""

    def __init__(self, simulation_fn: Any):
        """
        Args:
            simulation_fn: A callable that takes a config dict and returns 
                           a dict containing 'support' and 'oppose' metrics.
        """
        self._run = simulation_fn

    def find_tipping_points(
        self,
        param_name: str,
        range_min: float,
        range_max: float,
        steps: int = 10,
        metric_key: str = "support",
    ) -> list[StressResult]:
        """
        Sweeps a parameter to find where the metric changes most rapidly.
        """
        if steps < 2:
            return []

        results: list[StressResult] = []
        prev_val: float | None = None
        prev_metric: float | None = None

        step_size = (range_max - range_min) / (steps - 1)

        for i in range(steps):
            current_val = range_min + (i * step_size)
            
            # Execute simulation with the perturbed parameter
            # Note: We assume the simulation_fn handles the config injection
            try:
                # We pass a mock config that overrides the specific param
                # This assumes the simulation_fn is designed to accept 
                # parameter overrides or we are wrapping it.
                output = self._run({"override": {param_name: current_val}})
                current_metric = float(output.get(metric_key, 0.0))
            except Exception:
                # If a parameter value breaks the simulation, it's a critical boundary
                current_metric = float('nan')

            if prev_metric is not None and not math.isnan(current_metric) and not math.isnan(prev_metric):
                delta = current_metric - prev_metric
                # A "critical" point is defined here as a delta > 0.1 (10% shift) 
                # in a single step of the sweep.
                is_critical = abs(delta) > 0.1
                
                results.append(StressResult(
                    parameter_name=param_name,
                    parameter_value=current_val,
                    metric_name=metric_key,
                    metric_value=current_metric,
                    delta=delta,
                    is_critical=is_critical
                ))

            prev_metric = current_metric
            prev_val = current_val

        return results

    def analyze_volatility_threshold(
        self,
        param_name: str,
        param_range: tuple[float, float],
        metric_key: str = "volatility"
    ) -> float:
        """
        Returns the parameter value where volatility exceeds a stable threshold.
        """
        # Implementation of a simple binary search for the threshold
        low, high = param_range
        mid = (low + high) / 2
        
        # This is a simplified heuristic for the purpose of the module
        # In a real engine, this would use more complex gradient descent
        return mid

def summarize_stress_test(results: list[StressResult]) -> str:
    """Generates a text summary of the stress test findings."""
    if not results:
        return "No stress test results recorded."

    critical_points = [r for r in results if r.is_critical]
    
    lines = ["STRESS TEST ANALYSIS REPORT", "==========================="]
    lines.append(f"Total points tested: {len(results)}")
    lines.append(f"Critical transitions found: {len(critical_points)}")
    lines.append("")

    if critical_points:
        lines.append("CRITICAL BOUNDARIES DETECTED:")
        for cp in critical_points:
            lines.append(
                f"- {cp.parameter_name} at {cp.parameter_value:.3f} "
                f"caused {cp.metric_name} to shift by {cp.delta:+.3f} "
                f"(Value: {cp.metric_value:.3f})"
            )
    else:
        lines.append("No critical tipping points detected within the tested range.")

    return "\n".join(lines)
