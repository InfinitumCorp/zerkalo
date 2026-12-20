"""Governed actions: typed params, preconditions, RBAC/ABAC row + column policies,
dry-run change sets, all-or-nothing commits and the hash-chained audit log."""
import json

import pytest

from zerkalo.ontology.core import (ActionType, ObjectType, OntologyRegistry, PolicyViolationError,
                                   PreconditionError, SchemaValidationError)
from zerkalo.ontology.domain import seed_zerkalo_ontology


def _registry():
    reg = OntologyRegistry()
    reg.register_object_type(ObjectType("Doc", "doc_id", {
        "doc_id": "string", "owner": "string", "title": "string", "score": "int", "secret": "string"}))
    reg.put_object("Doc", {"doc_id": "a", "owner": "ann", "title": "A", "score": 1, "secret": "s1"})
    reg.put_object("Doc", {"doc_id": "b", "owner": "bob", "title": "B", "score": 2, "secret": "s2"})

    def rescore(r, p, c):
        doc = r.get_object("Doc", p["doc_id"])
        r.put_object("Doc", {**doc, "score": p["score"]})
        return {"doc_id": p["doc_id"], "score": p["score"]}

    reg.register_action(ActionType("Rescore", "Doc", {"doc_id": "string", "score": "int"},
                                   preconditions=["doc_id exists"], handler=rescore, target_param="doc_id"))
    return reg


def test_param_types_and_unknown_params_are_rejected():
    reg = _registry()
    with pytest.raises(SchemaValidationError):
        reg.execute_action("Rescore", {"doc_id": "a", "score": True})
    with pytest.raises(SchemaValidationError):
        reg.execute_action("Rescore", {"doc_id": "a", "score": 2, "extra": 1})
    with pytest.raises(SchemaValidationError):
        reg.execute_action("Rescore", {"doc_id": "a"})


def test_unsupported_precondition_strings_fail_at_definition():
    with pytest.raises(SchemaValidationError):
        ActionType("X", "Doc", {"doc_id": "string"}, preconditions=["the moon is full"])
    with pytest.raises(SchemaValidationError):
        ActionType("X", "Doc", {"doc_id": "string"}, preconditions=["other_id exists"])
    with pytest.raises(SchemaValidationError):
        ActionType("X", "Doc", {"doc_id": "string"}, target_param="nope")


def test_exists_precondition_rejects_and_is_audited():
    reg = _registry()
    n = len(reg.audit_log)
    with pytest.raises(PreconditionError):
        reg.execute_action("Rescore", {"doc_id": "zzz", "score": 3})
    assert reg.audit_log[-1]["event_type"] == "ACTION_REJECTED"
    assert len(reg.audit_log) == n + 1
    assert reg.verify_audit_chain() is None


def test_dry_run_returns_change_set_without_committing():
    reg = _registry()
    before_audit = len(reg.audit_log)
    res = reg.execute_action("Rescore", {"doc_id": "a", "score": 9}, dry_run=True)
    assert res["status"] == "dry_run_success"
    [ch] = res["changes"]["objects"]
    assert ch["op"] == "update" and ch["pk"] == "a" and ch["changed"] == ["score"]
    assert ch["before"]["score"] == 1 and ch["after"]["score"] == 9
    assert res["result"] == {"doc_id": "a", "score": 9}
    assert reg.get_object("Doc", "a")["score"] == 1
    assert len(reg.audit_log) == before_audit


def test_commit_applies_change_set_and_audits():
    reg = _registry()
    res = reg.execute_action("Rescore", {"doc_id": "a", "score": 9}, context={"user": "ann"})
    assert res["status"] == "success"
    assert reg.get_object("Doc", "a")["score"] == 9
    events = [e["event_type"] for e in reg.audit_log[-2:]]
    assert events == ["PUT_OBJECT", "EXECUTE_ACTION"]
    assert reg.audit_log[-1]["details"]["actor"] == "ann"
    assert reg.verify_audit_chain() is None


def test_column_write_policy_blocks_action():
    reg = _registry()
    reg.register_column_policy("Doc", "score", write_roles=["editor"])
    with pytest.raises(PolicyViolationError):
        reg.execute_action("Rescore", {"doc_id": "a", "score": 5}, context={"role": "viewer"})
    assert reg.get_object("Doc", "a")["score"] == 1
    assert reg.audit_log[-1]["event_type"] == "ACTION_DENIED"
    res = reg.execute_action("Rescore", {"doc_id": "a", "score": 5}, context={"roles": ["editor"]})
    assert res["status"] == "success"


def test_row_policy_blocks_action_target_and_reads():
    reg = _registry()
    reg.register_row_policy("Doc", "owner_only", lambda o, c: o["owner"] == c.get("user"))
    with pytest.raises(PolicyViolationError):
        reg.execute_action("Rescore", {"doc_id": "b", "score": 5}, context={"user": "ann"})
    reg.execute_action("Rescore", {"doc_id": "a", "score": 5}, context={"user": "ann"})
    assert [d["doc_id"] for d in reg.read_objects("Doc", {"user": "ann"})] == ["a"]
    assert reg.read_object("Doc", "b", {"user": "ann"}) is None


def test_row_policy_checks_the_planned_after_state():
    reg = _registry()

    def give_away(r, p, c):
        doc = r.get_object("Doc", p["doc_id"])
        r.put_object("Doc", {**doc, "owner": "mallory"})

    reg.register_action(ActionType("GiveAway", "Doc", {"doc_id": "string"}, handler=give_away))
    reg.register_row_policy("Doc", "owner_only", lambda o, c: o["owner"] == c.get("user"))
    with pytest.raises(PolicyViolationError):
        reg.execute_action("GiveAway", {"doc_id": "a"}, context={"user": "ann"})
    assert reg.get_object("Doc", "a")["owner"] == "ann"


def test_column_read_policy_masks_fields():
    reg = _registry()
    reg.register_column_policy("Doc", "secret", read_roles=["admin"])
    assert "secret" not in reg.read_object("Doc", "a", {"role": "viewer"})
    assert reg.read_object("Doc", "a", {"role": "admin"})["secret"] == "s1"
    with pytest.raises(SchemaValidationError):
        reg.register_column_policy("Doc", "doc_id", read_roles=["admin"])
    with pytest.raises(SchemaValidationError):
        reg.register_column_policy("Doc", "nope", read_roles=["admin"])


def test_invalid_handler_writes_commit_nothing():
    reg = _registry()

    def bad(r, p, c):
        r.put_object("Doc", {"doc_id": "c", "owner": "x", "title": "C", "score": 1, "secret": ""})
        r.objects["Doc"]["a"] = {**r.objects["Doc"]["a"], "score": "not-an-int"}  # bypasses validation

    reg.register_action(ActionType("Bad", "Doc", {}, handler=bad))
    with pytest.raises(SchemaValidationError):
        reg.execute_action("Bad", {})
    assert reg.get_object("Doc", "c") is None
    assert reg.get_object("Doc", "a")["score"] == 1


def test_handler_exception_leaves_registry_untouched():
    reg = _registry()

    def boom(r, p, c):
        r.put_object("Doc", {"doc_id": "c", "owner": "x", "title": "C", "score": 1, "secret": ""})
        raise RuntimeError("boom")

    reg.register_action(ActionType("Boom", "Doc", {}, handler=boom))
    with pytest.raises(RuntimeError):
        reg.execute_action("Boom", {})
    assert reg.get_object("Doc", "c") is None


def test_audit_chain_detects_tampering():
    reg = _registry()
    reg.execute_action("Rescore", {"doc_id": "a", "score": 9})
    assert reg.verify_audit_chain() is None
    reg.audit_log[1]["details"]["score"] = 1000
    assert reg.verify_audit_chain() == 1
    reg2 = _registry()
    stored = reg2.audit_log[0]["details"]
    reg2.objects["Doc"]["a"]["score"] = 77  # live object edits must not rewrite history
    assert stored["score"] == 1
    assert reg2.verify_audit_chain() is None


def test_column_policies_persist():
    reg = _registry()
    reg.register_column_policy("Doc", "secret", read_roles=["admin"], write_roles=["admin"])
    other = OntologyRegistry()
    other.deserialize(reg.serialize())
    assert other.column_policies == reg.column_policies
    assert other.verify_audit_chain() is None
    json.loads(reg.serialize())


def test_zerkalo_forecast_confidence_action():
    reg = seed_zerkalo_ontology()
    reg.put_object("Forecast", {"forecast_id": "r1:forecast", "run_id": "r1", "headline": "H",
                                "predicted_outcome": "pass", "confidence": "medium",
                                "key_drivers": [], "risks": []})
    params = {"forecast_id": "r1:forecast", "confidence": "high"}
    with pytest.raises(PreconditionError):
        reg.execute_action("SetForecastConfidence", params, {"role": "viewer"})
    with pytest.raises(PreconditionError):
        reg.execute_action("SetForecastConfidence", {**params, "confidence": "sure"}, {"role": "analyst"})
    plan = reg.execute_action("SetForecastConfidence", params, {"role": "analyst"}, dry_run=True)
    assert plan["changes"]["objects"][0]["changed"] == ["confidence"]
    assert reg.get_object("Forecast", "r1:forecast")["confidence"] == "medium"
    res = reg.execute_action("SetForecastConfidence", params, {"role": "analyst"})
    assert res["result"] == {"forecast_id": "r1:forecast", "from": "medium", "to": "high"}
    assert reg.get_object("Forecast", "r1:forecast")["confidence"] == "high"
    desc = reg.actions["SetForecastConfidence"].descriptor()
    assert desc["parameters"] == {"forecast_id": "string", "confidence": "string"}
    assert "_confidence_is_known" in desc["preconditions"]
    json.dumps(desc)
