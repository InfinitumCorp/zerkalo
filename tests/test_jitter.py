import pytest
from zerkalo.jitter import apply_jitter, get_jitter_stats

def test_jitter_logic():
    config = {"mean_delay": 2.0, "variance": 0.5}
    base_round = 1
    
    # Test that messages never arrive before base_round
    for _ in range(100):
        arrival = apply_jitter("msg_1", base_round, config)
        assert arrival >= base_round

def test_jitter_stats():
    config = {"mean_delay": 5.0, "variance": 0.1}
    stats = get_jitter_stats(config, samples=500)
    
    # With low variance, average should be close to mean
    assert 4.5 <= stats["avg"] <= 5.5
    assert stats["min"] >= 0

def test_zero_jitter():
    config = {"mean_delay": 0.0, "variance": 0.0}
    arrival = apply_jitter("msg_1", 10, config)
    assert arrival == 10
