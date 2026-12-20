"""Ontology query engine: operator search, reverse and multi-hop traversal with depth limits, provenance."""

import pytest

from test_ontology_zerkalo_domain import make_run
from zerkalo.ontology.domain import OntologyQueryEngine
from zerkalo.ontology.zerkalo_domain import ingest_run, register_zerkalo_domain


@pytest.fixture
def engine(tmp_path):
    reg = register_zerkalo_domain()
    ingest_run(reg, make_run(tmp_path))
    return OntologyQueryEngine(reg)


def test_reverse_traversal(engine):
    agents = engine.traverse_links("Segment", "run1:segment:students", "AgentSegment", direction="in")
    assert sorted(a["agent_id"] for a in agents) == ["run1:agent:0", "run1:agent:1"]
    # Wrong starting type for the direction gives nothing rather than a wrong answer.
    assert engine.traverse_links("Segment", "run1:segment:students", "AgentSegment") == []
    with pytest.raises(ValueError):
        engine.traverse_links("Run", "run1", "RunAgents", direction="sideways")


def test_neighbors_both_directions(engine):
    hops = engine.neighbors("Agent", "run1:agent:0")
    got = {(h["link_type"], h["direction"], h["pk"]) for h in hops}
    assert got == {
        ("RunAgents", "in", "run1"),
        ("AgentSegment", "out", "run1:segment:students"),
        ("PostAuthor", "in", "run1:post:0"),
    }
    out_only = engine.neighbors("Agent", "run1:agent:0", direction="out")
    assert [h["link_type"] for h in out_only] == ["AgentSegment"]
    with pytest.raises(ValueError):
        engine.neighbors("Agent", "run1:agent:0", link_types=["NoSuchLink"])


def test_self_link_neighbors(engine):
    # PostReplyTo is Post->Post: the reply points at its parent; the parent sees it inbound.
    assert [h["pk"] for h in engine.neighbors("Post", "run1:post:1", "out", ["PostReplyTo"])] == ["run1:post:0"]
    assert [h["pk"] for h in engine.neighbors("Post", "run1:post:0", "in", ["PostReplyTo"])] == ["run1:post:1"]


def test_multi_hop_paths(engine):
    paths = engine.find_paths("Post", "run1:post:1", max_depth=2, target_type="Segment",
                              link_types=["PostAuthor", "AgentSegment"])
    assert paths == [[
        {"link_type": "PostAuthor", "direction": "out", "type": "Agent", "pk": "run1:agent:1"},
        {"link_type": "AgentSegment", "direction": "out", "type": "Segment", "pk": "run1:segment:students"},
    ]]
    # Over every link type the Run hub adds two more routes (Post <- Run -> Segment).
    all_paths = engine.find_paths("Post", "run1:post:1", max_depth=2, target_type="Segment")
    assert len(all_paths) == 3
    assert all(len(p) <= 2 for p in all_paths)


def test_paths_never_revisit_a_node(engine):
    for path in engine.find_paths("Run", "run1", max_depth=4):
        nodes = [("Run", "run1")] + [(s["type"], s["pk"]) for s in path]
        assert len(nodes) == len(set(nodes))


def test_depth_limits(engine):
    one = engine.reachable("Run", "run1", max_depth=1)
    assert all(r["depth"] == 1 for r in one)
    assert len(one) == 2 + 3 + 3 + 3 + 1  # segments, agents, posts, rounds, forecast
    for bad in (0, -1, True, 1.5, OntologyQueryEngine.MAX_DEPTH + 1):
        with pytest.raises(ValueError):
            engine.find_paths("Run", "run1", max_depth=bad)
        with pytest.raises(ValueError):
            engine.reachable("Run", "run1", max_depth=bad)
    assert len(engine.find_paths("Run", "run1", max_depth=3, limit=5)) == 5


def test_reachable_shortest_depth(engine):
    posts = engine.reachable("Segment", "run1:segment:students", max_depth=2, target_type="Post",
                             link_types=["AgentSegment", "PostAuthor"])
    assert [(r["pk"], r["depth"]) for r in posts] == [("run1:post:0", 2), ("run1:post:1", 2)]
    # Through the Run hub every post is two hops away too, never further.
    posts = engine.reachable("Segment", "run1:segment:retirees", max_depth=3, target_type="Post")
    assert {r["pk"] for r in posts} == {"run1:post:0", "run1:post:1", "run1:post:2"}
    assert all(r["depth"] == 2 for r in posts)


def test_unknown_start_raises(engine):
    with pytest.raises(ValueError):
        engine.find_paths("Run", "missing")
    with pytest.raises(ValueError):
        engine.reachable("Run", "run1", target_type="Nope")


def test_operator_search(engine):
    ids = lambda rows: sorted(r["agent_id"] for r in rows)
    assert ids(engine.search_objects("Agent", {"stance": {"gte": 0.5}})) == ["run1:agent:0", "run1:agent:2"]
    assert ids(engine.search_objects("Agent", {"segment": {"ne": "students"}})) == ["run1:agent:2"]
    assert ids(engine.search_objects("Agent", {"age": {"in": [30, 32]}})) == ["run1:agent:0", "run1:agent:2"]
    assert ids(engine.search_objects("Agent", {"name": {"contains": "1"}})) == ["run1:agent:1"]
    assert ids(engine.search_objects("Agent", {"stance": {"gt": 0.4, "lt": 0.55}})) == ["run1:agent:0", "run1:agent:2"]
    top = engine.search_objects("Agent", {}, order_by="stance_shift", descending=True, limit=1)
    assert [r["agent_id"] for r in top] == ["run1:agent:0"]
    # Incomparable values simply don't match.
    assert engine.search_objects("Agent", {"name": {"gt": 5}}) == []
    with pytest.raises(ValueError):
        engine.search_objects("Agent", {"stnace": 0.5})
    with pytest.raises(ValueError):
        engine.search_objects("Nope", {})
    with pytest.raises(ValueError):
        engine.search_objects("Agent", {}, limit=-1)


def test_traversal_after_persistence_round_trip(engine):
    other = register_zerkalo_domain()
    other.deserialize(engine.registry.serialize())
    e2 = OntologyQueryEngine(other)
    assert e2.reachable("Run", "run1", max_depth=2) == engine.reachable("Run", "run1", max_depth=2)


def test_lineage_provenance():
    reg = register_zerkalo_domain()
    up = reg.lineage.upstream_of("metric:AverageStanceShift")
    assert "file:agents.json#stance" in up
    assert "metric:AverageStanceShift" not in up
    # Provenance and impact are inverses of each other.
    for source in up:
        assert "metric:AverageStanceShift" in reg.lineage.impact_analysis(source)
