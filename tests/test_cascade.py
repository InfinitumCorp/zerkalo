"""Tests for cascade analysis."""

import pytest
from zerkalo.cascade import (
    CascadeEvent,
    build_cascades,
    compute_cascade_metrics,
    render_cascade_markdown,
)


def test_cascade_metrics_linear():
    """Test a simple linear chain: 1 -> 2 -> 3."""
    events = [
        CascadeEvent(post_id=1, parent_id=None, author_id=10, round=0, sentiment=0.0),
        CascadeEvent(post_id=2, parent_id=1, author_id=11, round=1, sentiment=0.1),
        CascadeEvent(post_id=3, parent_id=2, author_id=12, round=2, sentiment=0.2),
    ]
    graphs = build_cascades(events)
    assert len(graphs) == 1
    m = compute_cascade_metrics(1, graphs[1])

    assert m.size == 3
    assert m.max_depth == 2
    # Distances: (1,2)=1, (1,3)=2, (2,3)=1. Total = (1+2+1)*2 = 8. 8 / (3*2) = 1.333
    assert m.structural_virality == pytest.approx(1.333, rel=1e-3)
    assert m.branching_factor == 1.0
    assert m.half_life_round == 1
    assert m.sentiment_drift == pytest.approx(0.1)


def test_cascade_metrics_star():
    """Test a star graph: 1 -> [2, 3, 4]."""
    events = [
        CascadeEvent(post_id=1, parent_id=None, author_id=10, round=0, sentiment=0.5),
        CascadeEvent(post_id=2, parent_id=1, author_id=11, round=1, sentiment=0.5),
        CascadeEvent(post_id=3, parent_id=1, author_id=12, round=1, sentiment=0.5),
        CascadeEvent(post_id=4, parent_id=1, author_id=13, round=1, sentiment=0.5),
    ]
    graphs = build_cascades(events)
    m = compute_cascade_metrics(1, graphs[1])

    assert m.size == 4
    assert m.max_depth == 1
    # Distances: (1,2)=1, (1,3)=1, (1,4)=1, (2,3)=2, (2,4)=2, (3,4)=2.
    # Total = (1+1+1+2+2+2)*2 = 18. 18 / (4*3) = 1.5
    assert m.structural_virality == pytest.approx(1.5)
    assert m.branching_factor == 3.0
    assert m.sentiment_drift == 0.0


def test_render_markdown():
    """Test markdown rendering output."""
    m = compute_cascade_metrics(
        1,
        build_cascades(
            [CascadeEvent(post_id=1, parent_id=None, author_id=1, round=0, sentiment=0)]
        )[1],
    )
    output = render_cascade_markdown([m])
    assert "| ROOT | SIZE |" in output
    assert "| 1 | 1 |" in output


def test_multiple_cascades():
    """Test building multiple independent trees."""
    events = [
        CascadeEvent(post_id=1, parent_id=None, author_id=1, round=0, sentiment=0),
        CascadeEvent(post_id=2, parent_id=None, author_id=2, round=0, sentiment=0),
        CascadeEvent(post_id=3, parent_id=1, author_id=3, round=1, sentiment=0),
    ]
    graphs = build_cascades(events)
    assert len(graphs) == 2
    assert 1 in graphs
    assert 2 in graphs
    assert graphs[1].number_of_nodes() == 2
    assert graphs[2].number_of_nodes() == 1
