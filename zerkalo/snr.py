"""Signal-to-Noise Ratio (SNR) analysis for simulation outcomes.

This module quantifies whether a shift in public opinion (the 'reflex') is a 
statistically significant response to a premise or merely stochastic noise 
inherent in the LLM's synthetic personas.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel

from .rundata import read_json


class SignalMetrics(BaseModel):
    """Statistical summary of a signal analysis."""

    metric_name: str
    control_mean: float
    treatment_mean: float
    delta: float
    control_std: float
    snr: float
    confidence_level: float  # Approximate p-value based on Z-score
    verdict: Literal["STRONG_SIGNAL", "WEAK_SIGNAL", "NOISE", "INSUFFICIENT_DATA"]


class SignalReport(BaseModel):
    """Full report comparing control and treatment run sets."""

    overall: SignalMetrics
    segments: Dict[str, SignalMetrics]


def _calculate_metrics(
    name: str, control_values: List[float], treatment_values: List[float]
) -> SignalMetrics:
    """Calculate SNR and confidence for a set of values."""
    if len(control_values) < 2:
        return SignalMetrics(
            metric_name=name,
            control_mean=statistics.mean(control_values) if control_values else 0.0,
            treatment_mean=statistics.mean(treatment_values) if treatment_values else 0.0,
            delta=0.0,
            control_std=0.0,
            snr=0.0,
            confidence_level=0.0,
            verdict="INSUFFICIENT_DATA",
        )

    c_mean = statistics.mean(control_values)
    t_mean = statistics.mean(treatment_values)
    c_std = statistics.stdev(control_values)
    delta = t_mean - c_mean

    # SNR = |Delta| / Noise (Control StdDev)
    # If noise is 0, we treat it as a very small epsilon to avoid division by zero
    # but only if there is an actual delta.
    if c_std < 1e-6:
        snr = 10.0 if abs(delta) > 1e-6 else 0.0
    else:
        snr = abs(delta) / c_std

    # Approximate confidence using the error function (Normal distribution assumption)
    # Z = SNR (since SNR is Delta / StdDev)
    # erf(z / sqrt(2)) gives the probability within z std devs
    conf = math.erf(snr / math.sqrt(2.0))

    verdict: Literal["STRONG_SIGNAL", "WEAK_SIGNAL", "NOISE"] = "NOISE"
    if snr >= 2.0:
        verdict = "STRONG_SIGNAL"
    elif snr >= 1.0:
        verdict = "WEAK_SIGNAL"

    return SignalMetrics(
        metric_name=name,
        control_mean=round(c_mean, 4),
        treatment_mean=round(t_mean, 4),
        delta=round(delta, 4),
        control_std=round(c_std, 4),
        snr=round(snr, 2),
        confidence_level=round(conf, 4),
        verdict=verdict,
    )


def analyze_signal(
    control_summaries: List[Dict], treatment_summaries: List[Dict]
) -> SignalReport:
    """Compare control runs against treatment runs to extract the signal.
    
    Args:
        control_summaries: List of summary.json dicts from baseline runs.
        treatment_summaries: List of summary.json dicts from experimental runs.
    """
    # 1. Overall Support
    c_support = [float(s.get("support", 0.0)) for s in control_summaries]
    t_support = [float(s.get("support", 0.0)) for s in treatment_summaries]
    overall = _calculate_metrics("overall_support", c_support, t_support)

    # 2. Segment-level Support
    segments: Dict[str, SignalMetrics] = {}
    
    # Identify all unique segments across all runs
    all_segment_names = set()
    for s in control_summaries + treatment_summaries:
        metrics = s.get("segment_metrics", {})
        if isinstance(metrics, dict):
            all_segment_names.update(metrics.keys())

    for seg_name in all_segment_names:
        c_seg_vals = []
        for s in control_summaries:
            val = s.get("segment_metrics", {}).get(seg_name, {}).get("support")
            if val is not None:
                c_seg_vals.append(float(val))
        
        t_seg_vals = []
        for s in treatment_summaries:
            val = s.get("segment_metrics", {}).get(seg_name, {}).get("support")
            if val is not None:
                t_seg_vals.append(float(val))
        
        if c_seg_vals and t_seg_vals:
            segments[seg_name] = _calculate_metrics(seg_name, c_seg_vals, t_seg_vals)

    return SignalReport(overall=overall, segments=segments)


def analyze_directories(
    control_dirs: List[str], treatment_dirs: List[str]
) -> Optional[SignalReport]:
    """Helper to load summary.json files from directories and analyze them."""
    import os

    def load_summaries(paths: List[str]) -> List[Dict]:
        results = []
        for p in paths:
            summary_path = os.path.join(p, "summary.json")
            if os.path.exists(summary_path):
                try:
                    results.append(read_json(summary_path))
                except Exception:
                    continue
        return results

    controls = load_summaries(control_dirs)
    treatments = load_summaries(treatment_dirs)

    if not controls or not treatments:
        return None

    return analyze_signal(controls, treatments)
