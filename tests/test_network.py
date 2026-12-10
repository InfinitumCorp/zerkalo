"""Social graph construction (zerkalo.network.build_graph)."""

from zerkalo.network import build_graph
from zerkalo.personas import Agent


def _agents(n: int, segments=("a", "b")) -> list[Agent]:
    return [
        Agent(id=i, name=f"P{i}", segment=segments[i % len(segments)], age=30, occupation="x",
              city="y", bio="", values=[], media_diet=[], stance=0.0, initial_stance=0.0,
              certainty=0.5, susceptibility=0.5, activity=0.5)
        for i in range(n)
    ]


def test_graph_has_every_agent_and_no_self_follows():
    agents = _agents(60)
    g = build_graph(agents, seed=7)
    assert set(g.nodes) == {a.id for a in agents}
    assert not any(u == v for u, v in g.edges)
    assert g.number_of_edges() > 0


def test_graph_is_deterministic_for_a_seed():
    e1 = sorted(build_graph(_agents(40), seed=3).edges)
    e2 = sorted(build_graph(_agents(40), seed=3).edges)
    assert e1 == e2
    assert e1 != sorted(build_graph(_agents(40), seed=4).edges)


def test_influence_is_normalised_with_a_top_account():
    agents = _agents(80)
    build_graph(agents, seed=1)
    infl = [a.influence for a in agents]
    assert all(0.0 <= x <= 1.0 for x in infl)
    assert max(infl) == 1.0


def test_homophily_keeps_most_follows_inside_the_segment():
    agents = _agents(200)
    seg = {a.id: a.segment for a in agents}
    g = build_graph(agents, seed=5, homophily=0.9)
    same = sum(seg[u] == seg[v] for u, v in g.edges)
    assert same / g.number_of_edges() > 0.7


def test_tiny_publics_do_not_hang_or_crash():
    one = _agents(1)
    g = build_graph(one, seed=0)
    assert list(g.nodes) == [0] and g.number_of_edges() == 0
    assert one[0].influence == 0.0
    # Fully homophilous and alone in each segment: nobody to follow, but no hang.
    two = _agents(2, segments=("solo", "other"))
    g = build_graph(two, seed=0, homophily=1.0)
    assert g.number_of_edges() == 0  # homophily 1.0 and nobody else in either segment
    g = build_graph(_agents(2, segments=("s",)), seed=0)
    assert set(g.edges) == {(0, 1), (1, 0)}


def test_empty_public_is_an_empty_graph():
    g = build_graph([], seed=1)
    assert g.number_of_nodes() == 0 and g.number_of_edges() == 0
