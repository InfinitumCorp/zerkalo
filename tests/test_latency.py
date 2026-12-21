import pytest
from zerkalo.latency import LatencyProfile, calculate_propagation

def test_latency_calculation_bounds():
    profile = LatencyProfile(base_delay_ticks=1, jitter_range=(0, 0))
    result = calculate_propagation(profile, node_load=0.0)
    assert result.total_ticks == 1
    assert result.is_delayed is False

def test_latency_load_impact():
    profile = LatencyProfile(base_delay_ticks=1, jitter_range=(0, 0))
    # High load should increase ticks
    result = calculate_propagation(profile, node_load=1.0)
    assert result.total_ticks >= 1
    assert result.is_delayed is True

def test_latency_jitter_consistency():
    profile = LatencyProfile(base_delay_ticks=1, jitter_range=(10, 10))
    result = calculate_propagation(profile, node_load=0.0)
    assert result.total_ticks == 11
