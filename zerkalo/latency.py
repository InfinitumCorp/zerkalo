"""Latency modeling for information propagation in Zerkalo.

Simulates the temporal delay of information diffusion across a network,
accounting for node-specific processing overhead and transmission jitter.
"""

from __future__ import annotations

import random
from typing import NamedTuple

from pydantic import BaseModel


class LatencyProfile(BaseModel):
    """Configuration for propagation delay characteristics."""
    base_delay_ticks: int = 1
    jitter_range: tuple[int, int] = (0, 2)
    processing_overhead: float = 0.1


class PropagationResult(NamedTuple):
    """Result of a latency calculation."""
    total_ticks: int
    is_delayed: bool


def calculate_propagation(
    profile: LatencyProfile, 
    node_load: float = 0.0
) -> PropagationResult:
    """Calculates the effective delay for a message to traverse a node.
    
    Args:
        profile: The latency characteristics of the network/node.
        node_load: A factor [0.0, 1.0] representing congestion.
        
    Returns:
        PropagationResult containing total ticks and delay status.
    """
    jitter = random.randint(*profile.jitter_range)
    load_penalty = int(node_load * 5)
    total = profile.base_delay_ticks + jitter + load_penalty
    
    return PropagationResult(
        total_ticks=max(1, total),
        is_delayed=(total > profile.base_delay_ticks)
    )
