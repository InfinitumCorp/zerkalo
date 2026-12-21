"""Simulate cognitive or network latency in message propagation.

In a reflexive simulation, messages do not arrive instantaneously. This module
introduces stochastic delays to simulate the 'lag' between a stimulus and 
the synthetic public's reaction, preventing unrealistic synchronization.
"""

from __future__ import annotations

import random
from typing import TypedDict


class JitterConfig(TypedDict):
    """Configuration for latency simulation."""
    mean_delay: float  # Average delay in simulation steps
    variance: float    # Standard deviation of delay


def apply_jitter(
    message_id: str, 
    base_round: int, 
    config: JitterConfig
) -> int:
    """Calculate the effective round a message is processed.
    
    Uses a normal distribution to determine the delay, ensuring the message
    is never processed before the base_round.
    """
    delay = random.gauss(config["mean_delay"], config["variance"])
    # Ensure delay is non-negative and rounded to nearest integer
    effective_delay = max(0, int(round(delay)))
    return base_round + effective_delay


def get_jitter_stats(config: JitterConfig, samples: int = 1000) -> dict[str, float]:
    """Analyze the distribution of delays for a given config."""
    delays = [max(0, int(round(random.gauss(config["mean_delay"], config["variance"])))) 
              for _ in range(samples)]
    return {
        "min": float(min(delays)),
        "max": float(max(delays)),
        "avg": sum(delays) / samples
    }
