import pytest
from zerkalo.resonance import calculate_resonance

def test_resonance_calculation():
    persona = {
        "values": {
            "positive": ["freedom", "growth", "security"],
            "negative": ["tax", "regulation", "control"]
        }
    }
    
    # Test positive resonance
    msg_pos = "We support freedom and growth for all."
    res_pos = calculate_resonance(msg_pos, persona)
    assert res_pos.alignment > 0
    assert res_pos.friction < 0.5
    
    # Test negative resonance
    msg_neg = "We need more tax and regulation."
    res_neg = calculate_resonance(msg_neg, persona)
    assert res_neg.alignment < 0
    assert res_neg.friction > 0
    
    # Test neutral/empty
    res_empty = calculate_resonance("", persona)
    assert res_empty.alignment == 0.0
    assert res_empty.intensity == 0.0
