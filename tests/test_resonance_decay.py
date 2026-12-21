import pytest
from zerkalo.resonance_decay import ResonanceDecayEngine


def test_resonance_decay_initialization():
    engine = ResonanceDecayEngine(half_life_rounds=2, max_capacity=5)
    assert engine.half_life_rounds == 2
    assert engine.max_capacity == 5
    assert len(engine.memory) == 0


def test_record_impact_and_decay():
    engine = ResonanceDecayEngine(half_life_rounds=1, max_capacity=5)
    engine.record_impact(1, {"sentiment": 1.0})
    assert len(engine.memory) == 1
    assert engine.memory[0].retention == 1.0

    engine.record_impact(2, {"sentiment": 0.0})
    assert len(engine.memory) == 2
    # With half_life_rounds=1, decay factor per step is 0.5^1 = 0.5
    assert engine.memory[0].retention == 0.5
    assert engine.memory[1].retention == 1.0


def test_synthesize_retained_state():
    engine = ResonanceDecayEngine(half_life_rounds=1, max_capacity=5)
    engine.record_impact(1, {"score": 100.0})
    engine.record_impact(2, {"score": 0.0})

    # Retention for rec 1 is 0.5, rec 2 is 1.0. Total = 1.5.
    # Weighted score: (100 * 0.5/1.5) + (0 * 1.0/1.5) = 33.333...
    state = engine.synthesize_retained_state()
    assert "score" in state
    assert pytest.approx(state["score"], 0.01) == 33.33


def test_max_capacity_eviction():
    engine = ResonanceDecayEngine(half_life_rounds=3, max_capacity=2)
    engine.record_impact(1, {"val": 1})
    engine.record_impact(2, {"val": 2})
    engine.record_impact(3, {"val": 3})

    assert len(engine.memory) == 2
    assert engine.memory[0].step == 2
    assert engine.memory[1].step == 3
