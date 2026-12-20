"""The real Zerkalo run domain in the ontology: seeding, ingesting saved runs, metrics, lineage."""

import json

import pytest

from zerkalo.ontology.core import OntologyError, OntologyRegistry, SchemaValidationError
from zerkalo.ontology.domain import OntologyQueryEngine, seed_zerkalo_ontology
from zerkalo.ontology.zerkalo_domain import ingest_run, ingest_runs, register_zerkalo_domain
from zerkalo.rundata import RunDataError


def _summary(final=0.6, base=0.4, mock=False, segments=None):
    return {
        "scenario": "Tram fare", "proposition": "Raise the fare", "goal": "support",
        "premise": {"label": "ad", "text": "Cheaper rides"}, "segments": segments or {
            "students": {"n": 2, "initial": 0.3, "final": 0.5},
            "retirees": {"n": 1, "initial": 0.6, "final": 0.55},
        },
        "baseline_support": base, "final_support": final, "support_delta": final - base,
        "final_oppose": 0.3, "exposure": 0.8, "tipping_round": 2, "agents": 3, "llm_agents": 0,
        "rounds": 3, "top_posts": [], "biggest_movers": [], "mock": mock,
    }


def _agent(i, seg, s0, s1):
    return {"id": i, "name": f"A{i}", "age": 30 + i, "occupation": "x", "city": "Riga",
            "segment": seg, "initial_stance": s0, "stance": s1, "values": [], "memory": []}


def _post(i, author, likes=0, reposts=0, comments=0, parent=None):
    return {"id": i, "round": 1, "author": author, "author_name": f"A{author}", "kind": "post",
            "text": f"post {i}", "stance": 0.2, "parent": parent, "root": parent, "premise": False,
            "likes": likes, "reposts": reposts, "comments": comments}


def make_run(tmp_path, name="run1", forecast=True, **kw):
    d = tmp_path / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps(_summary(**kw)), encoding="utf-8")
    (d / "agents.json").write_text(json.dumps([
        _agent(0, "students", 0.1, 0.5), _agent(1, "students", 0.2, 0.4), _agent(2, "retirees", 0.6, 0.5),
    ]), encoding="utf-8")
    (d / "timeline.json").write_text(json.dumps([
        {"round": 0, "support": 0.4, "oppose": 0.4, "exposed": 0.0},
        {"round": 1, "support": 0.5, "oppose": 0.35, "exposed": 0.5},
        {"round": 2, "support": 0.6, "oppose": 0.3, "exposed": 0.8},
    ]), encoding="utf-8")
    (d / "posts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in [
        _post(0, 0, likes=3, reposts=1), _post(1, 1, comments=2, parent=0), _post(2, 2, likes=1),
    ]), encoding="utf-8")
    if forecast:
        (d / "forecast.json").write_text(json.dumps({
            "headline": "Passes", "predicted_outcome": "yes", "confidence": "medium",
            "key_drivers": ["price"], "resistant_groups": [], "tipping_points": [], "risks": ["strike"],
            "recommended_adjustments": [], "narrative": "n"}), encoding="utf-8")
    return d


def test_domain_registers_types_links_metrics():
    reg = register_zerkalo_domain()
    assert {"Run", "Segment", "Agent", "Post", "RoundSnapshot", "Forecast"} <= set(reg.object_types)
    assert reg.link_types["AgentSegment"].cardinality == "many-to-one"
    assert reg.metrics["AverageFinalSupport"].definition()["aggregation"] == "avg"
    # Registering twice is a no-op, not a version conflict.
    register_zerkalo_domain(reg)


def test_seed_keeps_device_types_and_adds_domain():
    reg = seed_zerkalo_ontology()
    assert {"Device", "MetricStream", "AlertRule", "Run", "Agent"} <= set(reg.object_types)


def test_ingest_run_loads_every_file(tmp_path):
    reg = register_zerkalo_domain()
    counts = ingest_run(reg, make_run(tmp_path))
    assert counts == {"Run": 1, "Segment": 2, "Agent": 3, "Post": 3, "RoundSnapshot": 3, "Forecast": 1}
    run = reg.get_object("Run", "run1")
    assert run["premise_label"] == "ad" and run["mock"] is False
    seg = reg.get_object("Segment", "run1:segment:students")
    assert seg["shift"] == pytest.approx(0.2)
    assert reg.get_object("Agent", "run1:agent:0")["stance_shift"] == pytest.approx(0.4)
    assert reg.get_object("Post", "run1:post:0")["engagement"] == 5
    assert {"link_type": "PostReplyTo", "source": "run1:post:1", "target": "run1:post:0"} in reg.links
    assert {"link_type": "AgentSegment", "source": "run1:agent:2", "target": "run1:segment:retirees"} in reg.links


def test_ingest_without_optional_files(tmp_path):
    d = tmp_path / "bare"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps(_summary()), encoding="utf-8")
    reg = register_zerkalo_domain()
    counts = ingest_run(reg, d)
    assert counts["Run"] == 1 and counts["Agent"] == 0 and counts["Forecast"] == 0


def test_governed_metrics_over_ingested_runs(tmp_path):
    reg = register_zerkalo_domain()
    ingest_run(reg, make_run(tmp_path, "a", final=0.6))
    ingest_run(reg, make_run(tmp_path, "b", final=0.8, mock=True, forecast=False))
    assert reg.compute_metric("RunCount") == 2
    assert reg.compute_metric("RealRunCount") == 1
    assert reg.compute_metric("AverageFinalSupport") == pytest.approx(0.7)
    assert reg.compute_metric("TotalEngagement") == 2 * (5 + 4 + 1)
    assert reg.compute_metric("PeakExposure") == pytest.approx(0.8)
    by_run = reg.compute_metric("AgentCount", group_by="run_id")
    assert by_run == {"a": 3, "b": 3}
    by_seg = reg.compute_metric("AverageStanceShift", group_by="segment", filters={"run_id": "a"})
    assert by_seg["students"] == pytest.approx(0.3)
    assert by_seg["retirees"] == pytest.approx(-0.1)
    engine = OntologyQueryEngine(reg)
    assert engine.aggregate_metric("AverageSegmentShift", group_by="name")["retirees"] == pytest.approx(-0.05)


def test_traversal_across_ingested_links(tmp_path):
    reg = register_zerkalo_domain()
    ingest_run(reg, make_run(tmp_path))
    engine = OntologyQueryEngine(reg)
    agents = engine.traverse_links("Run", "run1", "RunAgents")
    assert sorted(a["name"] for a in agents) == ["A0", "A1", "A2"]
    authors = engine.traverse_links("Post", "run1:post:1", "PostAuthor")
    assert [a["agent_id"] for a in authors] == ["run1:agent:1"]
    assert len(engine.search_objects("Agent", {"segment": "students", "run_id": "run1"})) == 2


def test_field_level_impact_analysis():
    reg = register_zerkalo_domain()
    impacted = reg.lineage.impact_analysis("file:agents.json#stance")
    assert {"Agent.stance", "Agent.stance_shift", "metric:AverageStanceShift"} <= impacted
    impacted = reg.lineage.impact_analysis("Run.final_support")
    assert impacted == {"metric:AverageFinalSupport", "consumer:report.md"}
    assert "consumer:report.md" in reg.lineage.impact_analysis("file:summary.json#segments")


def test_ingest_is_audited_and_survives_round_trip(tmp_path):
    reg = register_zerkalo_domain()
    ingest_run(reg, make_run(tmp_path))
    puts = [e for e in reg.audit_log if e["event_type"] == "PUT_OBJECT"]
    assert len(puts) == 13
    for prev, cur in zip(reg.audit_log, reg.audit_log[1:]):
        assert cur["prev_hash"] == prev["hash"]
    other = register_zerkalo_domain()
    other.deserialize(reg.serialize())
    assert other.compute_metric("AverageStanceShift") == pytest.approx(reg.compute_metric("AverageStanceShift"))
    assert other.get_object("Forecast", "run1:forecast")["risks"] == ["strike"]


def test_damaged_files_are_rejected(tmp_path):
    d = make_run(tmp_path)
    (d / "posts.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(RunDataError):
        ingest_run(register_zerkalo_domain(), d)
    s = _summary()
    del s["final_support"]
    (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(RunDataError):
        ingest_run(register_zerkalo_domain(), d)


def test_schema_violation_in_run_file(tmp_path):
    d = make_run(tmp_path)
    agents = json.loads((d / "agents.json").read_text())
    agents[0]["age"] = "thirty"
    (d / "agents.json").write_text(json.dumps(agents), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        ingest_run(register_zerkalo_domain(), d)


def test_bad_run_id_and_bulk_ingest(tmp_path):
    reg = register_zerkalo_domain()
    with pytest.raises(OntologyError):
        ingest_run(reg, make_run(tmp_path, "x"), run_id="a:b")
    make_run(tmp_path, "y", forecast=False)
    (tmp_path / "not-a-run").mkdir()
    out = ingest_runs(OntologyRegistry(), tmp_path)
    assert sorted(out) == ["x", "y"]
