import pytest
from zerkalo.polarity import analyze_polarity, calculate_cosine_distance

def test_cosine_distance_orthogonal():
    assert calculate_cosine_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)

def test_cosine_distance_identical():
    assert calculate_cosine_distance([1.0, 0.5], [1.0, 0.5]) == pytest.approx(0.0)

def test_analyze_polarity_convergence():
    data = {
        "a": [0.9, 0.1],
        "b": [0.8, 0.2],
        "c": [0.95, 0.05]
    }
    results = analyze_polarity(data)
    assert results["mean_distance"] < 0.1
    assert results["max_distance"] < 0.2

def test_analyze_polarity_divergence():
    data = {
        "liberal": [1.0, 0.0],
        "conservative": [0.0, 1.0]
    }
    results = analyze_polarity(data)
    assert results["mean_distance"] == pytest.approx(1.0)
    assert results["max_distance"] == pytest.approx(1.0)

def test_single_segment_edge_case():
    data = {"a": [1.0, 0.0]}
    results = analyze_polarity(data)
    assert results["mean_distance"] == 0.0
    assert results["max_distance"] == 0.0
    assert results["dispersion"] == 0.0
