import pytest
from zerkalo.segment_matrix import ResonanceMatrix

def test_resonance_matrix_calculation():
    matrix = ResonanceMatrix(["A", "B"])
    matrix.record_exposure("A", "B", 0.5)
    matrix.record_exposure("A", "B", 0.1)
    
    results = matrix.compute()
    
    # Net: 0.6, Eff: 0.3, Var: (0.5-0.3)^2 + (0.1-0.3)^2 / 1 = 0.04 + 0.04 = 0.08
    assert results["A"]["B"].net_shift == 0.6
    assert results["A"]["B"].efficiency == 0.3
    assert pytest.approx(results["A"]["B"].variance) == 0.08

def test_markdown_rendering():
    matrix = ResonanceMatrix(["A"])
    matrix.record_exposure("A", "A", 0.5)
    results = matrix.compute()
    table = matrix.render_markdown(results)
    
    assert "| Source | Target | Net Shift | Efficiency | Variance |" in table
    assert "| A | A | +0.500 | +0.500 | 0.000 |" in table
