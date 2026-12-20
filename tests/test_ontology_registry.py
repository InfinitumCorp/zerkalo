"""Registry validation, schema versions, link cardinality and governed metrics."""
import json

import pytest

from zerkalo.ontology.core import (
    LinkType, MetricDefinition, ObjectType, OntologyError, OntologyRegistry,
    SchemaValidationError,
)


def _reg():
    r = OntologyRegistry()
    r.register_object_type(ObjectType("Segment", "segment_id",
                                      {"segment_id": "string", "name": "string", "size": "int"}))
    r.register_object_type(ObjectType("Persona", "persona_id",
                                      {"persona_id": "string", "segment": "string", "stance": "float",
                                       "llm": "bool", "joined": "datetime"}))
    return r


# --- object types -----------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(name="", primary_key="id", properties={"id": "string"}),
    dict(name="X", primary_key="id", properties={}),
    dict(name="X", primary_key="id", properties={"id": "uuid"}),
    dict(name="X", primary_key="nope", properties={"id": "string"}),
    dict(name="X", primary_key="id", properties={"id": "float"}),
    dict(name="X", primary_key="id", properties={"id": "string"}, schema_version=0),
    dict(name="X", primary_key="id", properties={"id": "string"}, schema_version=True),
])
def test_bad_object_type_definitions_are_rejected(kwargs):
    with pytest.raises(SchemaValidationError):
        ObjectType(**kwargs)


@pytest.mark.parametrize("data", [
    {"persona_id": "p1", "llm": 1},            # int is not bool
    {"persona_id": "p1", "stance": True},      # bool is not a number
    {"persona_id": "p1", "stance": float("nan")},
    {"persona_id": "p1", "stance": float("inf")},
    {"persona_id": "p1", "joined": "yesterday"},
    {"persona_id": "p1", "mood": "happy"},     # unknown property
    {"persona_id": None},
    ["persona_id", "p1"],
])
def test_bad_writes_are_rejected(data):
    r = _reg()
    with pytest.raises(SchemaValidationError):
        r.put_object("Persona", data)
    assert r.objects["Persona"] == {}


def test_good_write_and_bool_is_not_int():
    r = _reg()
    r.put_object("Persona", {"persona_id": "p1", "stance": -1, "llm": False,
                             "joined": "2026-12-20T10:00:00Z"})
    with pytest.raises(SchemaValidationError):
        r.put_object("Segment", {"segment_id": "s1", "size": True})


def test_schema_version_bump_is_required_and_recorded():
    r = _reg()
    r.put_object("Segment", {"segment_id": "s1", "name": "Commuters", "size": 40})
    # identical re-registration is a no-op
    r.register_object_type(ObjectType("Segment", "segment_id",
                                      {"segment_id": "string", "name": "string", "size": "int"}))
    assert len(r.schema_history["Segment"]) == 1
    changed = {"segment_id": "string", "name": "string", "size": "int", "region": "string"}
    with pytest.raises(SchemaValidationError):
        r.register_object_type(ObjectType("Segment", "segment_id", changed))  # still v1
    r.register_object_type(ObjectType("Segment", "segment_id", changed, schema_version=2))
    assert [h["schema_version"] for h in r.schema_history["Segment"]] == [1, 2]
    assert r.audit_log[-1]["event_type"] == "SCHEMA_VERSION"
    assert r.audit_log[-1]["details"] == {"from": 1, "to": 2}
    with pytest.raises(SchemaValidationError):
        r.register_object_type(ObjectType("Segment", "segment_id", changed, schema_version=1))


def test_schema_version_that_breaks_stored_objects_is_rejected():
    r = _reg()
    r.put_object("Segment", {"segment_id": "s1", "name": "Commuters", "size": 40})
    with pytest.raises(SchemaValidationError, match="rejects stored object"):
        r.register_object_type(ObjectType("Segment", "segment_id",
                                          {"segment_id": "string", "name": "string", "size": "string"},
                                          schema_version=2))
    assert r.object_types["Segment"].schema_version == 1


def test_deprecated_type_rejects_writes():
    r = _reg()
    r.register_object_type(ObjectType("Segment", "segment_id",
                                      {"segment_id": "string", "name": "string", "size": "int"},
                                      deprecated=True))
    with pytest.raises(SchemaValidationError, match="deprecated"):
        r.put_object("Segment", {"segment_id": "s9"})


# --- link types -------------------------------------------------------------

def test_link_type_needs_registered_types_and_known_cardinality():
    r = _reg()
    with pytest.raises(SchemaValidationError):
        r.register_link_type(LinkType("X", "Persona", "Nope"))
    with pytest.raises(SchemaValidationError):
        LinkType("X", "Persona", "Segment", cardinality="few-to-some")
    r.register_link_type(LinkType("InSegment", "Persona", "Segment", "many-to-one"))
    with pytest.raises(SchemaValidationError):
        r.register_link_type(LinkType("InSegment", "Persona", "Segment", "many-to-many"))


def _linked(cardinality):
    r = _reg()
    for s in ("s1", "s2"):
        r.put_object("Segment", {"segment_id": s})
    for p in ("p1", "p2"):
        r.put_object("Persona", {"persona_id": p})
    r.register_link_type(LinkType("L", "Persona", "Segment", cardinality))
    return r


def test_many_to_one_allows_one_target_per_source():
    r = _linked("many-to-one")
    r.put_link("L", "p1", "s1")
    r.put_link("L", "p2", "s1")
    r.put_link("L", "p1", "s1")  # duplicate is idempotent
    with pytest.raises(SchemaValidationError):
        r.put_link("L", "p1", "s2")
    assert len(r.links) == 2


def test_one_to_many_allows_one_source_per_target():
    r = _linked("one-to-many")
    r.put_link("L", "p1", "s1")
    r.put_link("L", "p1", "s2")
    with pytest.raises(SchemaValidationError):
        r.put_link("L", "p2", "s1")


def test_one_to_one_and_many_to_many():
    r = _linked("one-to-one")
    r.put_link("L", "p1", "s1")
    with pytest.raises(SchemaValidationError):
        r.put_link("L", "p1", "s2")
    with pytest.raises(SchemaValidationError):
        r.put_link("L", "p2", "s1")
    r = _linked("many-to-many")
    for p in ("p1", "p2"):
        for s in ("s1", "s2"):
            r.put_link("L", p, s)
    assert len(r.links) == 4


# --- governed metrics -------------------------------------------------------

def _people():
    r = _reg()
    rows = [("p1", "a", 0.5, True), ("p2", "a", -0.5, False), ("p3", "b", 1.0, True), ("p4", "b", None, False)]
    for pid, seg, stance, llm in rows:
        r.put_object("Persona", {"persona_id": pid, "segment": seg, "stance": stance, "llm": llm})
    return r


def test_metric_expression_parsing_and_definition_checks():
    m = MetricDefinition("N", "Persona", "COUNT(Persona.*)")
    assert (m.aggregation, m.property) == ("count", None)
    with pytest.raises(SchemaValidationError):
        MetricDefinition("X", "Persona", "MEDIAN(Persona.stance)")
    with pytest.raises(SchemaValidationError):
        MetricDefinition("X", "Persona", "AVG(Segment.size)")
    with pytest.raises(SchemaValidationError):
        MetricDefinition("X", "Persona", aggregation="avg")
    r = _reg()
    with pytest.raises(SchemaValidationError):
        r.register_metric(MetricDefinition("X", "Nope", "COUNT(Nope.*)"))
    with pytest.raises(SchemaValidationError):
        r.register_metric(MetricDefinition("X", "Persona", "AVG(Persona.missing)"))
    with pytest.raises(SchemaValidationError):
        r.register_metric(MetricDefinition("X", "Persona", "SUM(Persona.segment)"))
    with pytest.raises(SchemaValidationError):
        r.register_metric(MetricDefinition("X", "Persona", "COUNT(Persona.*)", filters={"zzz": 1}))


def test_metric_has_one_canonical_computation():
    r = _reg()
    r.register_metric(MetricDefinition("MeanStance", "Persona", "AVG(Persona.stance)"))
    r.register_metric(MetricDefinition("MeanStance", "Persona", "AVG(Persona.stance)", description="same"))
    with pytest.raises(SchemaValidationError, match="canonical"):
        r.register_metric(MetricDefinition("MeanStance", "Persona", "MAX(Persona.stance)"))


def test_metric_values_filters_and_group_by():
    r = _people()
    r.register_metric(MetricDefinition("MeanStance", "Persona", "AVG(Persona.stance)"))
    r.register_metric(MetricDefinition("People", "Persona", "COUNT(Persona.*)"))
    r.register_metric(MetricDefinition("LLMPeople", "Persona", aggregation="count",
                                       filters={"llm": True}))
    r.register_metric(MetricDefinition("Segments", "Persona", "COUNT_DISTINCT(Persona.segment)"))
    r.register_metric(MetricDefinition("TopStance", "Persona", "MAX(Persona.stance)"))
    r.register_metric(MetricDefinition("StanceSum", "Persona", "SUM(Persona.stance)"))
    assert r.compute_metric("MeanStance") == pytest.approx(1.0 / 3)
    assert r.compute_metric("People") == 4
    assert r.compute_metric("LLMPeople") == 2
    assert r.compute_metric("Segments") == 2
    assert r.compute_metric("TopStance") == 1.0
    assert r.compute_metric("MeanStance", group_by="segment") == {"a": 0.0, "b": 1.0}
    assert r.compute_metric("People", group_by="llm") == {True: 2, False: 2}
    assert r.compute_metric("MeanStance", filters={"segment": "a"}) == 0.0
    # empty input: no average, zero sum and count
    assert r.compute_metric("MeanStance", filters={"segment": "zzz"}) is None
    assert r.compute_metric("StanceSum", filters={"segment": "zzz"}) == 0
    assert r.compute_metric("People", filters={"segment": "zzz"}) == 0
    with pytest.raises(OntologyError):
        r.compute_metric("Nope")
    with pytest.raises(OntologyError):
        r.compute_metric("People", group_by="mood")


def test_schema_history_survives_round_trip():
    r = _reg()
    r.register_object_type(ObjectType("Segment", "segment_id",
                                      {"segment_id": "string", "name": "string", "size": "int",
                                       "region": "string"}, schema_version=2))
    r2 = OntologyRegistry()
    r2.deserialize(r.serialize())
    assert r2.schema_history == json.loads(json.dumps(r.schema_history))
    assert [h["schema_version"] for h in r2.schema_history["Segment"]] == [1, 2]
