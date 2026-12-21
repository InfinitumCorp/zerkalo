import pytest
from zerkalo.resonance import calculate_cosine_similarity, evaluate_resonance

def test_cosine_similarity():
    # Orthogonal
    assert calculate_cosine_similarity([1, 0], [0, 1]) == 0.0
    # Identical
    assert pytest.approx(calculate_cosine_similarity([1, 2], [1, 2])) == 1.0
    # Opposite
    assert pytest.approx(calculate_cosine_similarity([1, 0], [-1, 0])) == -1.0
    # Empty
    assert calculate_cosine_similarity([], []) == 0.0

def test_evaluate_resonance():
    msg_vec = [0.5, 0.5]
    cluster_vec = [0.5, 0.5]
    result = evaluate_resonance(msg_vec, cluster_vec)
    
    assert result.score > 0.99
    assert 0.0 <= result.confidence <= 1.0
    assert "similarity" in result.reasoning
