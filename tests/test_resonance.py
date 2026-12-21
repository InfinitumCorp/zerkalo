import pytest
from zerkalo.resonance import ResonanceEngine

def test_resonance_calculation():
    world = {
        "segments": {
            "s1": {"profile": {"trust": 0.8, "urgency": -0.2}},
            "s2": {"profile": {"trust": -0.5, "urgency": 0.9}}
        }
    }
    engine = ResonanceEngine(world)
    message = {"trust": 1.0, "urgency": 0.5}
    
    scores = engine.calculate(message)
    assert len(scores) == 2
    
    # s1: ((1.0 * 0.8 * 1.0) + (0.5 * -0.2 * 0.5)) / (1.0 + 0.5)
    # (0.8 - 0.05) / 1.5 = 0.75 / 1.5 = 0.5
    assert scores[0].alignment == 0.5
    
    # s2: ((1.0 * -0.5 * 1.0) + (0.5 * 0.9 * 0.5)) / (1.0 + 0.5)
    # (-0.5 + 0.225) / 1.5 = -0.275 / 1.5 = -0.18333...
    assert -0.19 < scores[1].alignment < -0.18

def test_resonance_empty_profile():
    world = {"segments": {"s1": {"profile": {}}}}
    engine = ResonanceEngine(world)
    scores = engine.calculate({"trust": 1.0})
    assert scores[0].alignment == 0.0
