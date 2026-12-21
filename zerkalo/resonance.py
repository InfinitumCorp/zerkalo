"""Resonance analysis for Zerkalo simulations.

Calculates the 'echo' factor of a proposition across synthetic segments,
measuring how effectively a message propagates versus dissipating into noise.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

class ResonanceMetrics(BaseModel):
    """Quantified impact of a proposition across the simulation timeline."""
    mean_amplitude: float = Field(..., ge=0.0, le=1.0)
    persistence: float = Field(..., ge=0.0, le=1.0)
    signal_noise_ratio: float = Field(..., ge=0.0)
    is_resonant: bool

def calculate_resonance(timeline: list[dict[str, Any]]) -> ResonanceMetrics:
    """Analyze timeline data to determine if a proposition gained traction."""
    if not timeline:
        return ResonanceMetrics(
            mean_amplitude=0.0, persistence=0.0, signal_noise_ratio=0.0, is_resonant=False
        )

    supports = [t.get("support", 0.0) for t in timeline]
    amplitudes = [abs(supports[i] - supports[i-1]) for i in range(1, len(supports))]
    
    mean_amp = sum(amplitudes) / len(amplitudes) if amplitudes else 0.0
    
    # Persistence: how long support stays above initial state
    initial = supports[0]
    persisted = sum(1 for s in supports if s > initial) / len(supports)
    
    # SNR: variance of support vs variance of noise (approximated by round-to-round delta)
    variance = (max(supports) - min(supports)) or 1.0
    snr = variance / (mean_amp + 0.01)
    
    return ResonanceMetrics(
        mean_amplitude=mean_amp,
        persistence=persisted,
        signal_noise_ratio=snr,
        is_resonant=mean_amp > 0.05 and persisted > 0.3
    )
