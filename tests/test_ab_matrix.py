import pytest
from zerkalo.ab_matrix import VariantOutcome, tournament_rank

def test_tournament_logic():
    variants = [
        VariantOutcome("A", 0.8, 0.1, 0.9, 0.2),
        VariantOutcome("B", 0.2, 0.9, 0.1, 0.8),
        VariantOutcome("C", 0.5, 0.5, 0.5, 0.5),
    ]
    summary = tournament_rank(variants)
    
    # A should dominate B
    assert any(v.name == "A" for v in summary.frontier)
    assert not any(v.name == "B" for v in summary.frontier)
    assert summary.ranked[0][0].name == "A"

def test_render_monochrome():
    from zerkalo.ab_matrix import render_tournament_markdown
    variants = [VariantOutcome("A", 1.0, 0.0, 1.0, 0.0)]
    summary = tournament_rank(variants)
    md = render_tournament_markdown(summary)
    assert "# TOURNAMENT RANKING" in md
    assert "| 1 | A | 0 |" in md
    assert "# PARETO FRONTIER" in md
