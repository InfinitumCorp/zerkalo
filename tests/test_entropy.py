import math
import pytest
from zerkalo.entropy import (
    calculate_shannon_entropy,
    calculate_kl_divergence,
    calculate_js_divergence,
    analyze_timeline_entropy,
    format_entropy_report
)

def test_shannon_entropy_basic():
    # Uniform distribution: H = log2(2) = 1.0
    assert math.isclose(calculate_shannon_entropy([0.5, 0.5]), 1.0)
    # Certainty: H = 0.0
    assert math.isclose(calculate_shannon_entropy([1.0, 0.0]), 0.0)
    # Three-way uniform: H = log2(3)
    assert math.isclose(calculate_shannon_entropy([1/3, 1/3, 1/3]), math.log2(3))

def test_shannon_entropy_normalization():
    # Should handle unnormalized inputs
    assert math.isclose(calculate_shannon_entropy([10, 10]), 1.0)
    assert math.isclose(calculate_shannon_entropy([0, 0]), 0.0)

def test_kl_divergence():
    p = [0.8, 0.2]
    q = [0.2, 0.8]
    # D_KL(P||Q) = 0.8 * log2(0.8/0.2) + 0.2 * log2(0.2/0.8)
    #            = 0.8 * 2 + 0.2 * (-2) = 1.6 - 0.4 = 1.2
    assert math.isclose(calculate_kl_divergence(p, q), 1.2)
    
    # Identical distributions
    assert math.isclose(calculate_kl_divergence(p, p), 0.0)

def test_js_divergence_symmetry():
    p = [0.1, 0.9]
    q = [0.7, 0.3]
    jsd_pq = calculate_js_divergence(p, q)
    jsd_qp = calculate_js_divergence(q, p)
    assert math.isclose(jsd_pq, jsd_qp)
    assert jsd_pq >= 0

def test_analyze_timeline_entropy():
    timeline = [
        {"round": 0, "support": 0.33, "oppose": 0.33, "neutral": 0.34},
        {"round": 1, "support": 0.5, "oppose": 0.4, "neutral": 0.1},
        {"round": 2, "support": 0.9, "oppose": 0.05, "neutral": 0.05},
    ]
    
    results = analyze_timeline_entropy(timeline)
    
    assert len(results) == 3
    assert results[0].round_index == 0
    assert results[0].js_divergence_from_previous is None
    
    # Entropy should decrease as support consolidates
    assert results[2].shannon_bits < results[1].shannon_bits < results[0].shannon_bits
    
    # JSD should be present for round 1 and 2
    assert results[1].js_divergence_from_previous > 0
    assert results[2].js_divergence_from_previous > 0

def test_format_entropy_report():
    timeline = [
        {"round": 0, "support": 0.5, "oppose": 0.5},
        {"round": 1, "support": 0.9, "oppose": 0.1},
    ]
    results = analyze_timeline_entropy(timeline)
    report = format_entropy_report(results)
    
    assert "ENTROPY ANALYSIS" in report
    assert "ROUND" in report
    assert "0" in report
    assert "1" in report
    assert "1.0000" in report # Shannon bits for round 0
