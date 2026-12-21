"""Information-theoretic metrics for simulation stability and diversity.

This module calculates Shannon entropy and Jensen-Shannon divergence to quantify
how "settled" or "fragmented" a synthetic public's opinion is across rounds.
"""

from __future__ import annotations

import math
from typing import Sequence

from pydantic import BaseModel


class RoundEntropy(BaseModel):
    """Entropy metrics for a single simulation round."""

    round_index: int
    shannon_bits: float
    normalized_entropy: float
    js_divergence_from_previous: float | None = None


def calculate_shannon_entropy(probabilities: Sequence[float]) -> float:
    """Calculate Shannon entropy in bits for a discrete distribution.
    
    H(X) = -sum(p * log2(p))
    """
    # Ensure probabilities sum to 1.0 (approx) and handle zeros
    total = sum(probabilities)
    if total <= 0:
        return 0.0
    
    p_norm = [p / total for p in probabilities]
    entropy = 0.0
    for p in p_norm:
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def calculate_kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Calculate Kullback-Leibler divergence D_KL(P || Q) in bits."""
    if len(p) != len(q):
        raise ValueError("Distributions must have the same length.")
    
    # Normalize
    sum_p = sum(p)
    sum_q = sum(q)
    if sum_p == 0 or sum_q == 0:
        return 0.0
        
    p_n = [x / sum_p for x in p]
    q_n = [x / sum_q for x in q]
    
    kl = 0.0
    for i in range(len(p_n)):
        if p_n[i] > 0:
            if q_n[i] <= 0:
                # Infinite divergence if Q has no mass where P does.
                # In simulation context, we use a small epsilon to avoid infinity.
                q_val = 1e-10
            else:
                q_val = q_n[i]
            kl += p_n[i] * math.log2(p_n[i] / q_val)
    return kl


def calculate_js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Calculate Jensen-Shannon divergence (square root of JSD is a metric)."""
    if len(p) != len(q):
        raise ValueError("Distributions must have the same length.")
    
    # Normalize
    sum_p = sum(p)
    sum_q = sum(q)
    if sum_p == 0 or sum_q == 0:
        return 0.0
        
    p_n = [x / sum_p for x in p]
    q_n = [x / sum_q for x in q]
    
    # M = 0.5 * (P + Q)
    m = [0.5 * (p_n[i] + q_n[i]) for i in range(len(p_n))]
    
    jsd = 0.5 * calculate_kl_divergence(p_n, m) + 0.5 * calculate_kl_divergence(q_n, m)
    return jsd


def analyze_timeline_entropy(timeline: list[dict]) -> list[RoundEntropy]:
    """Analyze a simulation timeline to track entropy and divergence.
    
    Expects timeline entries with 'support', 'oppose', and 'neutral' (optional) keys.
    """
    results = []
    prev_dist: list[float] | None = None
    
    for i, entry in enumerate(timeline):
        # Extract distribution
        support = float(entry.get("support", 0.0))
        oppose = float(entry.get("oppose", 0.0))
        # If neutral isn't present, assume the remainder of 1.0
        neutral = float(entry.get("neutral", max(0.0, 1.0 - support - oppose)))
        
        dist = [support, oppose, neutral]
        
        # Shannon Entropy
        h = calculate_shannon_entropy(dist)
        # Max entropy for 3 categories is log2(3)
        max_h = math.log2(3)
        norm_h = h / max_h if max_h > 0 else 0.0
        
        # JS Divergence from previous round
        jsd = None
        if prev_dist is not None:
            jsd = calculate_js_divergence(prev_dist, dist)
            
        results.append(RoundEntropy(
            round_index=entry.get("round", i),
            shannon_bits=h,
            normalized_entropy=norm_h,
            js_divergence_from_previous=jsd
        ))
        
        prev_dist = dist
        
    return results


def format_entropy_report(results: list[RoundEntropy]) -> str:
    """Generate a monochrome text report of entropy metrics."""
    lines = [
        "ENTROPY ANALYSIS",
        "================",
        f"{'ROUND':<8} | {'SHANNON (bits)':<15} | {'STABILITY (1-H)':<15} | {'DRIFT (JSD)':<12}",
        "-" * 60
    ]
    
    for r in results:
        stability = 1.0 - r.normalized_entropy
        drift = f"{r.js_divergence_from_previous:.4f}" if r.js_divergence_from_previous is not None else "N/A"
        lines.append(
            f"{r.round_index:<8} | {r.shannon_bits:<15.4f} | {stability:<15.4f} | {drift:<12}"
        )
        
    return "\n".join(lines)
