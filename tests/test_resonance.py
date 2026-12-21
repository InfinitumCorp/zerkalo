import pytest
from zerkalo.resonance import calculate_resonance


def test_resonance_perfect_alignment():
    """Test that identical sentiment and zero volatility yields max resonance."""
    res = calculate_resonance(0.8, 0.8, 0.0)
    assert res.score == 1.0
    assert res.confidence == 1.0


def test_resonance_total_opposition():
    """Test that opposing sentiments yield negative resonance."""
    # Alignment = 1.0 - abs(-0.8 - 0.8) = 1.0 - 1.6 = -0.6
    res = calculate_resonance(-0.8, 0.8, 0.0)
    assert res.score == pytest.approx(-0.6)
    assert res.confidence == 1.0


def test_resonance_volatility_dampening():
    """Test that volatility reduces both confidence and the magnitude of the score."""
    # Alignment = 1.0 - abs(0.5 - 0.5) = 1.0
    # Score = 1.0 * (1.0 - 0.8) = 0.2
    res = calculate_resonance(0.5, 0.5, 0.8)
    assert res.confidence == pytest.approx(0.2)
    assert res.score == pytest.approx(0.2)


def test_resonance_clamping():
    """Test that extreme values are clamped correctly within Pydantic bounds."""
    # Extreme misalignment: 1.0 - abs(1.0 - (-1.0)) = 1.0 - 2.0 = -1.0
    res = calculate_resonance(1.0, -1.0, 0.0)
    assert res.score == -1.0
    assert res.confidence == 1.0
