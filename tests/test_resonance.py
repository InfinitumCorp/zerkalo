import pytest
from zerkalo.resonance import calculate_resonance, ResonanceMetric


def test_resonance_calculation():
    """Test that resonance metrics are calculated correctly across rounds."""
    timeline = [
        {
            "round": 0,
            "support": 0.5,
            "sentiment_variance": 0.1,
            "messages": [{"id": "m1", "exposure": 0.2}],
        },
        {
            "round": 1,
            "support": 0.6,
            "sentiment_variance": 0.2,
            "messages": [{"id": "m1", "exposure": 0.4}],
        },
        {"round": 2, "support": 0.55, "sentiment_variance": 0.15, "messages": []},
    ]

    metrics = calculate_resonance(timeline, "m1")

    assert len(metrics) == 2
    # Round 0
    assert metrics[0].message_id == "m1"
    assert metrics[0].round_index == 0
    assert metrics[0].persistence == 1.0
    assert metrics[0].amplification == pytest.approx(0.1)

    # Round 1
    assert metrics[1].round_index == 1
    assert metrics[1].persistence == 1.0
    assert metrics[1].amplification == pytest.approx(0.24)
    assert metrics[1].amplification > metrics[0].amplification

    assert isinstance(metrics[0], ResonanceMetric)


def test_resonance_persistence_decay():
    """Test that persistence drops if a message skips rounds."""
    timeline = [
        {"round": 0, "support": 0.5, "messages": [{"id": "m1", "exposure": 0.1}]},
        {"round": 1, "support": 0.5, "messages": []},
        {"round": 2, "support": 0.5, "messages": [{"id": "m1", "exposure": 0.1}]},
    ]

    metrics = calculate_resonance(timeline, "m1")
    assert len(metrics) == 2
    assert metrics[0].persistence == 1.0  # 1/1
    assert metrics[1].persistence == pytest.approx(0.6666666)  # 2/3


def test_resonance_empty_timeline():
    """Test handling of empty input."""
    assert calculate_resonance([], "m1") == []


def test_resonance_missing_message():
    """Test handling of timeline where message ID never appears."""
    timeline = [{"round": 0, "messages": [{"id": "m2", "exposure": 0.1}]}]
    assert calculate_resonance(timeline, "m1") == []
