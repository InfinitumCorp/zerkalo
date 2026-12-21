"""Tests for the Sieve module."""

import pytest
from zerkalo.sieve import filter_noise

def test_sieve_filtering():
    data = [
        {"id": 1, "impact": 0.8},
        {"id": 2, "impact": 0.05},
        {"id": 3, "impact": -0.9},
        {"id": 4, "impact": 0.1}
    ]
    
    # Threshold 0.15: 0.05 and 0.1 should be filtered
    clean, result = filter_noise(data, threshold=0.15)
    
    assert len(clean) == 2
    assert result.filtered_count == 2
    assert result.signal_strength == 0.5
    assert clean[0]["id"] == 1
    assert clean[1]["id"] == 3

def test_sieve_empty():
    clean, result = filter_noise([], threshold=0.1)
    assert clean == []
    assert result.filtered_count == 0
    assert result.signal_strength == 0.0

def test_sieve_no_filtering():
    data = [{"impact": 0.5}, {"impact": 0.6}]
    clean, result = filter_noise(data, threshold=0.1)
    assert len(clean) == 2
    assert result.filtered_count == 0
