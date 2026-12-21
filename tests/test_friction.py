import pytest
from zerkalo.friction import calculate_friction

def test_friction_calculation_bounds():
    # Test extreme low
    f1 = calculate_friction(0.0, 1.0, 0.0)
    assert f1.total_friction == 0.0
    
    # Test extreme high
    f2 = calculate_friction(1.0, 0.0, 1.0)
    assert f2.total_friction == 1.0

def test_friction_logic():
    # Test balanced input
    f = calculate_friction(0.5, 0.5, 0.5)
    # (0.5 * 0.4) + (0.5 * 0.4) + ((1-0.5) * 0.2) = 0.2 + 0.2 + 0.1 = 0.5
    assert f.total_friction == pytest.approx(0.5)

def test_friction_schema_validation():
    with pytest.raises(ValueError, match="must be between 0.0 and 1.0"):
        calculate_friction(1.5, 0.5, 0.5)
