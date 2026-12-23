"""Ontology file persistence: atomic save, verified load, tamper/schema rejection, round-trips."""
import json

import pytest

from zerkalo.ontology.core import ObjectType, LinkType, OntologyRegistry
from zerkalo.ontology.domain import OntologyQueryEngine, seed_zerkalo_ontology
from zerkalo.ontology.store import (DEFAULT_STORE_NAME, OntologyStoreError, default_store_path, dump_registry,
                                   load_registry, loads_registry, open_registry, save_registry)
from zerkalo.ontology.zerkalo_domain import ingest_run, ingest_runs

from tests.test_ontology_zerkalo_domain import make_run


def _int_registry():
    reg = OntologyRegistry()
    reg.register_object_type(ObjectType("Box", "box_id", {"box_id": "int", "label": "string"}))
    reg.register_link_type(LinkType("Next", "Box", "Box", cardinality="many-to-many"))
    return reg


def test_zerkalo_round_trip_keeps_objects_links_metrics_and_audit(tmp_path):
    make_run(tmp_path, "run1")
    reg = seed_zerkalo_ontology()
    ingest_runs(reg, tmp_path)
    reg.execute_action("SetForecastConfidence", {"forecast_id": next(iter(reg.objects["Forecast"])),
                                                 "confidence": "high"}, {"role": "analyst"})
    path = save_registry(reg, default_store_path(tmp_path / "store"))
    assert path.name == DEFAULT_STORE_NAME and path.is_file()
    assert not list(path.parent.glob("*.tmp"))  # atomic swap leaves no temp file

    back = load_registry(path)
    assert back.objects == reg.objects
    assert back.links == reg.links
    # JSON turns tuples in audit details into lists; the hashes (computed over JSON) still match.
    assert back.audit_log == json.loads(json.dumps(reg.audit_log)) and back.verify_audit_chain() is None
    assert back.lineage.edges == reg.lineage.edges
    assert back.compute_metric("AverageFinalSupport") == reg.compute_metric("AverageFinalSupport")
    run_id = next(iter(back.objects["Run"]))
    eng_a, eng_b = OntologyQueryEngine(reg), OntologyQueryEngine(back)
    assert eng_b.neighbors("Run", run_id) == eng_a.neighbors("Run", run_id)
    # The store file is not a run folder: re-ingesting the folder still sees one run.
    save_registry(back, default_store_path(tmp_path))
    assert list(ingest_runs(seed_zerkalo_ontology(), tmp_path)) == ["run1"]


def test_loaded_registry_keeps_writing_on_the_same_chain(tmp_path):
    reg = seed_zerkalo_ontology()
    reg.put_object("Device", {"device_id": "d1", "name": "Hall", "status": "online", "rssi": -40})
    path = save_registry(reg, tmp_path / "o.json")
    back = load_registry(path)
    back.put_object("Device", {"device_id": "d2", "name": "Lab", "status": "offline", "rssi": -70})
    assert back.verify_audit_chain() is None
    assert back.audit_log[-1]["prev_hash"] == reg.audit_log[-1]["hash"]
    save_registry(back, path)
    assert set(load_registry(path).objects["Device"]) == {"d1", "d2"}


def test_int_primary_keys_survive_json(tmp_path):
    reg = _int_registry()
    for i in (2, 10, 1):
        reg.put_object("Box", {"box_id": i, "label": f"b{i}"})
    reg.put_link("Next", 1, 2)
    reg.put_link("Next", 2, 10)
    back = load_registry(save_registry(reg, tmp_path / "o.json"), _int_registry())
    assert back.get_object("Box", 10) == {"box_id": 10, "label": "b10"}
    assert back.objects == reg.objects
    paths = OntologyQueryEngine(back).find_paths("Box", 1, max_depth=3, direction="out")
    assert [[s["pk"] for s in p] for p in paths] == [[2], [2, 10]]


def test_checksum_detects_edits_outside_the_ontology(tmp_path):
    reg = seed_zerkalo_ontology()
    reg.put_object("Device", {"device_id": "d1", "name": "Hall", "status": "online", "rssi": -40})
    path = save_registry(reg, tmp_path / "o.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["state"]["objects"]["Device"]["d1"]["status"] = "offline"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(OntologyStoreError, match="checksum"):
        load_registry(path)


def test_broken_audit_chain_is_rejected_even_with_a_fixed_checksum(tmp_path):
    reg = seed_zerkalo_ontology()
    reg.put_object("Device", {"device_id": "d1", "name": "Hall", "status": "online", "rssi": -40})
    doc = json.loads(dump_registry(reg))
    doc["state"]["audit_log"][-1]["details"]["rssi"] = -1
    import hashlib
    doc["checksum"] = hashlib.sha256(json.dumps(doc["state"], sort_keys=True, separators=(",", ":"))
                                     .encode("utf-8")).hexdigest()
    with pytest.raises(OntologyStoreError, match="hash chain"):
        loads_registry(json.dumps(doc))


def test_save_refuses_a_tampered_registry(tmp_path):
    reg = seed_zerkalo_ontology()
    reg.put_object("Device", {"device_id": "d1", "name": "Hall", "status": "online", "rssi": -40})
    reg.audit_log[0]["event_type"] = "FORGED"
    with pytest.raises(OntologyStoreError):
        save_registry(reg, tmp_path / "o.json")
    assert not (tmp_path / "o.json").exists()


def _rehash(doc):
    import hashlib
    doc["checksum"] = hashlib.sha256(json.dumps(doc["state"], sort_keys=True, separators=(",", ":"))
                                     .encode("utf-8")).hexdigest()
    return json.dumps(doc)


def test_schema_and_link_violations_are_rejected_and_target_untouched():
    reg = _int_registry()
    reg.put_object("Box", {"box_id": 1, "label": "a"})
    reg.put_object("Box", {"box_id": 2, "label": "b"})
    reg.put_link("Next", 1, 2)
    good = json.loads(dump_registry(reg))

    target = _int_registry()
    target.put_object("Box", {"box_id": 9, "label": "keep"})
    before = json.loads(json.dumps(target.objects))

    bad_type = json.loads(json.dumps(good))
    bad_type["state"]["objects"]["Box"]["1"]["label"] = 5
    with pytest.raises(OntologyStoreError, match="schema"):
        loads_registry(_rehash(bad_type), target)

    unknown = json.loads(json.dumps(good))
    unknown["state"]["objects"]["Ghost"] = {}
    with pytest.raises(OntologyStoreError, match="unregistered type"):
        loads_registry(_rehash(unknown), target)

    dangling = json.loads(json.dumps(good))
    dangling["state"]["links"].append({"link_type": "Next", "source": 1, "target": 99})
    with pytest.raises(OntologyStoreError, match="missing"):
        loads_registry(_rehash(dangling), target)

    wrong_key = json.loads(json.dumps(good))
    wrong_key["state"]["objects"]["Box"]["7"] = {"box_id": 1, "label": "a"}
    with pytest.raises(OntologyStoreError, match="primary key"):
        loads_registry(_rehash(wrong_key), target)

    assert json.loads(json.dumps(target.objects)) == before  # nothing half-loaded


def test_format_version_and_garbage_are_rejected(tmp_path):
    with pytest.raises(OntologyStoreError):
        loads_registry("not json")
    with pytest.raises(OntologyStoreError, match="Not a Zerkalo"):
        loads_registry(json.dumps({"objects": {}}))
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    doc["version"] = 99
    with pytest.raises(OntologyStoreError, match="version"):
        loads_registry(json.dumps(doc))
    doc["version"] = True  # JSON true == 1 in Python, but is not a version number
    with pytest.raises(OntologyStoreError, match="version"):
        loads_registry(json.dumps(doc))
    with pytest.raises(FileNotFoundError):
        load_registry(tmp_path / "missing.json")


def test_open_registry_starts_fresh_then_reloads(tmp_path):
    path = tmp_path / "deep" / "o.json"
    reg = open_registry(path)
    assert reg.objects["Device"] == {} and not path.exists()
    reg.put_object("Device", {"device_id": "d1", "name": "Hall", "status": "online", "rssi": -40})
    save_registry(reg, path)
    assert open_registry(path).get_object("Device", "d1")["name"] == "Hall"


def test_deprecated_type_rows_still_load(tmp_path):
    reg = _int_registry()
    reg.put_object("Box", {"box_id": 1, "label": "a"})
    text = dump_registry(reg)
    target = _int_registry()
    target.object_types["Box"].deprecated = True
    assert loads_registry(text, target).get_object("Box", 1) == {"box_id": 1, "label": "a"}


def test_column_policies_persist(tmp_path):
    reg = seed_zerkalo_ontology()
    reg.register_column_policy("Device", "rssi", read_roles=["admin"])
    reg.put_object("Device", {"device_id": "d1", "name": "Hall", "status": "online", "rssi": -40})
    back = load_registry(save_registry(reg, tmp_path / "o.json"))
    assert "rssi" not in back.read_object("Device", "d1", {"role": "viewer"})
    assert back.read_object("Device", "d1", {"role": "admin"})["rssi"] == -40


def test_ingested_run_store_reloads_into_engine(tmp_path):
    run = make_run(tmp_path, "r")
    reg = seed_zerkalo_ontology()
    ingest_run(reg, run)
    back = load_registry(save_registry(reg, tmp_path / "s" / "o.json"))
    eng = OntologyQueryEngine(back)
    assert eng.aggregate_metric("TotalEngagement") == OntologyQueryEngine(reg).aggregate_metric("TotalEngagement")


def _resealed(doc):
    import hashlib
    from zerkalo.ontology.store import _canonical
    doc["checksum"] = hashlib.sha256(_canonical(doc["state"]).encode("utf-8")).hexdigest()
    return json.dumps(doc)


@pytest.mark.parametrize("field,value", [("source", ["x"]), ("target", {"a": 1}), ("link_type", ["t"]), ("source", True)])
def test_unhashable_or_odd_link_fields_raise_store_error(field, value):
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    link = {"link_type": "x", "source": "a", "target": "b"}
    link[field] = value
    doc["state"]["links"] = [link]
    with pytest.raises(OntologyStoreError):
        loads_registry(_resealed(doc))


def test_open_registry_wraps_unreadable_store(tmp_path):
    p = tmp_path / "ontology.json"
    p.write_bytes(b"\xff\xfe\x00 not json")
    with pytest.raises(OntologyStoreError):
        open_registry(p)


@pytest.mark.parametrize("key,value", [("audit_log", [1]), ("audit_log", ["x"]), ("lineage", [1]), ("lineage", ["a"])])
def test_non_object_audit_or_lineage_entries_raise_store_error(key, value):
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    doc["state"][key] = value
    with pytest.raises(OntologyStoreError):
        loads_registry(_resealed(doc))


def _cardinality_registry(cardinality):
    reg = OntologyRegistry()
    reg.register_object_type(ObjectType("Box", "box_id", {"box_id": "int"}))
    reg.register_link_type(LinkType("Next", "Box", "Box", cardinality=cardinality))
    for i in (1, 2, 3):
        reg.put_object("Box", {"box_id": i})
    return reg


def test_duplicate_stored_links_are_rejected():
    doc = json.loads(dump_registry(_cardinality_registry("many-to-many")))
    link = {"link_type": "Next", "source": 1, "target": 2}
    doc["state"]["links"] = [link, dict(link)]
    with pytest.raises(OntologyStoreError, match="duplicates"):
        loads_registry(_resealed(doc), _cardinality_registry("many-to-many"))


@pytest.mark.parametrize("cardinality,links,match", [
    ("one-to-many", [(1, 3), (2, 3)], "two sources"),
    ("many-to-one", [(1, 2), (1, 3)], "two targets"),
    ("one-to-one", [(1, 2), (1, 3)], "two targets"),
])
def test_stored_links_must_respect_cardinality(cardinality, links, match):
    doc = json.loads(dump_registry(_cardinality_registry(cardinality)))
    doc["state"]["links"] = [{"link_type": "Next", "source": s, "target": t} for s, t in links]
    with pytest.raises(OntologyStoreError, match=match):
        loads_registry(_resealed(doc), _cardinality_registry(cardinality))


def test_valid_one_to_many_store_still_loads():
    reg = _cardinality_registry("one-to-many")
    reg.put_link("Next", 1, 2)
    reg.put_link("Next", 1, 3)
    loaded = loads_registry(dump_registry(reg), _cardinality_registry("one-to-many"))
    assert len(loaded.links) == 2


def test_schema_history_disagreeing_with_registered_schema_raises():
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    entry = doc["state"]["schema_history"]["Run"][-1]
    entry["properties"] = {**entry["properties"], "tampered": "string"}
    with pytest.raises(OntologyStoreError):
        loads_registry(_resealed(doc))


@pytest.mark.parametrize("key,value", [
    ("lineage", [{"upstream": 1, "downstream": "b", "type": "x"}]),
    ("lineage", [{"downstream": "b"}]),
    ("lineage", [{"upstream": "a", "downstream": "b"}]),
    ("lineage", [{"upstream": "a", "downstream": "b", "type": 1}]),
    ("lineage", [{"upstream": "a", "downstream": "b", "type": "x"}] * 2),
    ("column_policies", {"Nope": {}}),
    ("column_policies", {"Run": {"no_such_prop": {"read": None, "write": None}}}),
    ("column_policies", {"Run": "x"}),
    ("schema_history", {"Run": "x"}),
    ("schema_history", {"Run": [1]}),
    ("schema_history", {"Nope": []}),
    ("schema_history", {"Run": [{}]}),
    ("schema_history", {"Run": [{"schema_version": "1"}]}),
    ("schema_history", {"Run": [{"schema_version": True}]}),
    ("schema_history", {"Run": [{"schema_version": 2}, {"schema_version": 1}]}),
    ("schema_history", {"Run": [{"schema_version": 1}, {"schema_version": 1}]}),
    ("schema_history", {"Run": [{"schema_version": 0}]}),
    ("schema_history", {"Run": [{"schema_version": -1}, {"schema_version": 1}]}),
    ("schema_history", {"Run": [{"schema_version": 99}]}),
])
def test_malformed_lineage_policies_history_raise_store_error(key, value):
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    doc["state"][key] = value
    with pytest.raises(OntologyStoreError):
        loads_registry(_resealed(doc))


def test_lineage_export_graph_survives_round_trip(tmp_path):
    reg = seed_zerkalo_ontology()
    path = save_registry(reg, tmp_path / "lin.json")
    back = load_registry(path)
    assert back.lineage.export_graph() == reg.lineage.export_graph()


def test_load_missing_file_raises_and_open_registry_uses_factory(tmp_path):
    missing = tmp_path / "nope" / DEFAULT_STORE_NAME
    with pytest.raises(FileNotFoundError):
        load_registry(missing)
    reg = open_registry(missing, _int_registry)
    assert "Box" in reg.object_types


def test_loads_registry_rejects_non_json_text():
    with pytest.raises(OntologyStoreError):
        loads_registry("this is not json {")


def test_dump_is_deterministic_and_stable_across_reload():
    reg = seed_zerkalo_ontology()
    first = dump_registry(reg)
    assert dump_registry(reg) == first
    assert dump_registry(loads_registry(first)) == first


def test_save_then_load_preserves_object_types(tmp_path):
    reg = seed_zerkalo_ontology()
    path = tmp_path / "onto.json"
    save_registry(reg, path)
    again = load_registry(path)
    assert sorted(t.name for t in again.object_types.values()) == sorted(t.name for t in reg.object_types.values())


def test_save_then_load_preserves_link_types_and_metrics(tmp_path):
    reg = seed_zerkalo_ontology()
    path = tmp_path / "onto2.json"
    save_registry(reg, path)
    again = load_registry(path)
    assert sorted(map(str, again.link_types)) == sorted(map(str, reg.link_types))
    assert sorted(map(str, again.metrics)) == sorted(map(str, reg.metrics))


def test_save_twice_is_byte_identical_and_overwrites(tmp_path):
    reg = seed_zerkalo_ontology()
    path = tmp_path / "onto3.json"
    save_registry(reg, path)
    first = path.read_bytes()
    save_registry(reg, path)
    assert path.read_bytes() == first
    assert not list(tmp_path.glob("*.tmp"))


def test_save_then_load_preserves_objects_and_audit_chain(tmp_path):
    make_run(tmp_path, "run1")
    reg = seed_zerkalo_ontology()
    ingest_runs(reg, tmp_path)
    path = save_registry(reg, default_store_path(tmp_path / "store"))
    loaded = load_registry(path)
    assert {t: sorted(map(str, o)) for t, o in loaded.objects.items()} == \
        {t: sorted(map(str, o)) for t, o in reg.objects.items()}
    assert dump_registry(loaded) == dump_registry(reg)


def test_save_creates_missing_parent_directories(tmp_path):
    target = tmp_path / "a" / "b" / DEFAULT_STORE_NAME
    path = save_registry(_int_registry(), target)
    assert path.is_file()
    assert dump_registry(load_registry(path, _int_registry())) == dump_registry(_int_registry())


def test_loads_registry_rejects_wrong_format_and_unsupported_version():
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    for bad in ({**doc, "format": "other"}, {**doc, "version": 999}, {**doc, "version": True}, [1, 2]):
        with pytest.raises(OntologyStoreError):
            loads_registry(json.dumps(bad))


def test_loads_registry_rejects_incomplete_state_and_bad_checksum():
    doc = json.loads(dump_registry(seed_zerkalo_ontology()))
    with pytest.raises(OntologyStoreError):
        loads_registry(json.dumps({**doc, "state": {}}))
    with pytest.raises(OntologyStoreError):
        loads_registry(json.dumps({**doc, "checksum": "0" * 64}))


def test_loaded_registry_still_validates_writes(tmp_path):
    from zerkalo.ontology.core import SchemaValidationError
    reg = _int_registry()
    reg.put_object("Box", {"box_id": 1, "label": "a"})
    path = save_registry(reg, tmp_path / "o.json")
    loaded = load_registry(path, _int_registry())
    with pytest.raises(SchemaValidationError):
        loaded.put_object("Box", {"box_id": "not-int", "label": "b"})
    loaded.put_object("Box", {"box_id": 2, "label": "b"})
    assert len(loaded.objects["Box"]) == 2
