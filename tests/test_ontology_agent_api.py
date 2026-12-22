"""The agent surface over the ontology: MCP-style tools, policy-aware queries, REST + HTTP."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from zerkalo.ontology.agent_api import (
    OntologyAgentAPI,
    handle_http,
    make_server,
    open_api,
)
from zerkalo.ontology.domain import seed_zerkalo_ontology
from zerkalo.ontology.zerkalo_domain import ingest_run

ADMIN = {"role": "admin", "user": "william"}
ANALYST = {"role": "analyst", "user": "ana"}
GUEST = {"role": "guest"}


def _summary():
    return {
        "scenario": "Tram fare", "proposition": "Raise the fare", "goal": "support",
        "premise": {"label": "ad", "text": "Cheaper rides"}, "segments": {
            "students": {"n": 2, "initial": 0.3, "final": 0.5},
            "retirees": {"n": 1, "initial": 0.6, "final": 0.55},
        },
        "baseline_support": 0.4, "final_support": 0.6, "support_delta": 0.2,
        "final_oppose": 0.3, "exposure": 0.8, "tipping_round": 2, "agents": 3, "llm_agents": 0,
        "rounds": 3, "top_posts": [], "biggest_movers": [], "mock": False,
    }


def _agent(i, seg, s0, s1):
    return {"id": i, "name": f"A{i}", "age": 30 + i, "occupation": "x", "city": "Riga",
            "segment": seg, "initial_stance": s0, "stance": s1}


def _post(i, author, likes=0, reposts=0, comments=0, parent=None):
    return {"id": i, "round": 1, "author": author, "kind": "post", "text": f"post {i}",
            "stance": 0.2, "parent": parent, "premise": False,
            "likes": likes, "reposts": reposts, "comments": comments}


def _make_run(tmp_path, name="run1"):
    d = tmp_path / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps(_summary()), encoding="utf-8")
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
    (d / "forecast.json").write_text(json.dumps({
        "headline": "Passes", "predicted_outcome": "yes", "confidence": "medium",
        "key_drivers": ["price"], "risks": ["strike"]}), encoding="utf-8")
    return d


@pytest.fixture
def api(tmp_path):
    reg = seed_zerkalo_ontology()
    ingest_run(reg, _make_run(tmp_path))
    return OntologyAgentAPI(reg)


@pytest.fixture
def denied_api(api):
    """Row policy hides agent A2 from guests; city is a read-restricted column; stance_shift too."""
    reg = api.registry
    reg.register_row_policy("Agent", "hide_a2", lambda obj, ctx: ctx.get("role") == "admin"
                            or obj.get("name") != "A2")
    reg.register_column_policy("Agent", "city", read_roles=["admin"])
    reg.register_column_policy("Agent", "stance_shift", read_roles=["admin"])
    return api


def _ok(res):
    assert res["ok"] is True, res
    return res["result"]


def _err(res):
    assert res["ok"] is False, res
    return res["error"]


# ---------------------------------------------------------------------- descriptors
def test_tools_are_mcp_shaped_and_documented(api):
    listing = api.mcp_list_tools()
    tools = listing["tools"]
    names = [t["name"] for t in tools]
    assert len(names) == len(set(names)) and "ontology.search" in names and "ontology.action" in names
    for t in tools:
        schema = t["inputSchema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"])
        assert t["description"]
    # Mutating the returned descriptors never changes the API's own list.
    tools[0]["name"] = "hacked"
    assert api.tools()[0]["name"] != "hacked"


def test_describe_lists_types_links_metrics_actions(api):
    res = _ok(api.call_tool("ontology.describe", {}, GUEST))
    assert {"Run", "Segment", "Agent", "Post", "RoundSnapshot", "Forecast", "Device"} <= set(res["object_types"])
    assert res["object_types"]["Run"]["primary_key"] == "run_id"
    assert res["link_types"]["AgentSegment"]["cardinality"] == "many-to-one"
    assert res["metrics"]["AverageFinalSupport"]["expression"] == "AVG(Run.final_support)"
    action_names = {a["name"] for a in res["actions"]}
    assert {"ResetDevice", "SetForecastConfidence"} <= action_names


def test_describe_type_reports_links_metrics_actions(api):
    res = _ok(api.call_tool("ontology.describe_type", {"type": "Agent"}, GUEST))
    assert res["type"]["primary_key"] == "agent_id"
    link_names = {l["name"] for l in res["links"]}
    assert {"RunAgents", "AgentSegment", "PostAuthor"} <= link_names
    assert "AverageStanceShift" in res["metrics"]
    assert res["actions"] == []
    fc = _ok(api.call_tool("ontology.describe_type", {"type": "Forecast"}, GUEST))
    assert [a["name"] for a in fc["actions"]] == ["SetForecastConfidence"]


def test_unknown_tool_and_bad_arguments_are_structured_errors(api):
    assert _err(api.call_tool("ontology.nope", {}))["code"] == "unknown_tool"
    assert _err(api.call_tool("ontology.search", {"type": "Agent", "bogus": 1}))["code"] == "invalid_argument"
    assert _err(api.call_tool("ontology.search", {}))["code"] == "invalid_argument"
    assert _err(api.call_tool("ontology.search", {"type": "Nope"}))["code"] == "invalid_argument"
    assert _err(api.call_tool("ontology.search", "not-a-dict"))["code"] == "invalid_argument"


def test_mcp_call_wraps_result_and_error():
    api = OntologyAgentAPI(seed_zerkalo_ontology())
    ok = api.mcp_call("ontology.describe", {}, GUEST)
    assert ok["isError"] is False
    assert json.loads(ok["content"][0]["text"])["api_version"] == "1.0"
    bad = api.mcp_call("ontology.search", {"type": "Nope"}, GUEST)
    assert bad["isError"] is True
    assert json.loads(bad["content"][0]["text"])["code"] == "invalid_argument"


# ---------------------------------------------------------------------- search / query
def test_search_filters_orders_and_limits(api):
    res = _ok(api.call_tool("ontology.search", {"type": "Agent"}, GUEST))
    assert res["count"] == 3
    res = _ok(api.call_tool("ontology.search", {
        "type": "Agent", "filters": {"stance": {"gte": 0.5}},
        "order_by": "stance", "descending": True, "limit": 1}, GUEST))
    assert res["count"] == 1 and res["objects"][0]["name"] == "A0"
    res = _ok(api.call_tool("ontology.search", {
        "type": "Agent", "filters": {"segment": {"in": ["retirees"]}}}, GUEST))
    assert [o["name"] for o in res["objects"]] == ["A2"]
    assert _err(api.call_tool("ontology.search", {"type": "Agent", "filters": {"nope": 1}}, GUEST))["code"] \
        == "invalid_argument"
    assert _err(api.call_tool("ontology.search", {"type": "Agent", "limit": -1}, GUEST))["code"] \
        == "invalid_argument"


def test_search_respects_row_and_column_policies(denied_api):
    guest = _ok(denied_api.call_tool("ontology.search", {"type": "Agent"}, GUEST))
    admin = _ok(denied_api.call_tool("ontology.search", {"type": "Agent"}, ADMIN))
    assert guest["count"] == 2 and admin["count"] == 3
    assert all("city" not in o and "stance_shift" not in o for o in guest["objects"])
    assert all("city" in o for o in admin["objects"])
    # Filtering on a hidden column is refused instead of leaking through the result count.
    err = _err(denied_api.call_tool("ontology.search", {"type": "Agent", "filters": {"city": "Riga"}}, GUEST))
    assert err["code"] == "policy_denied"
    # Filtering on a visible column still works for the restricted caller.
    assert _ok(denied_api.call_tool("ontology.search", {"type": "Agent", "filters": {"stance": 0.5}}, GUEST))["count"] == 1


def test_neighbors_are_policy_filtered(denied_api):
    guest = _ok(denied_api.call_tool("ontology.neighbors", {"type": "Run", "pk": "run1", "direction": "out"}, GUEST))
    admin = _ok(denied_api.call_tool("ontology.neighbors", {"type": "Run", "pk": "run1", "direction": "out"}, ADMIN))
    guest_agents = [n for n in guest["neighbors"] if n["type"] == "Agent"]
    admin_agents = [n for n in admin["neighbors"] if n["type"] == "Agent"]
    assert len(guest_agents) == 2 and len(admin_agents) == 3
    # incoming hop over one link type only
    inc = _ok(denied_api.call_tool("ontology.neighbors", {
        "type": "Agent", "pk": "run1:agent:0", "direction": "in", "link_types": ["RunAgents"]}, GUEST))
    assert [(n["type"], n["pk"]) for n in inc["neighbors"]] == [("Run", "run1")]
    assert _err(denied_api.call_tool("ontology.neighbors", {
        "type": "Agent", "pk": "run1:agent:0", "link_types": ["Nope"]}, GUEST))["code"] == "invalid_argument"


def test_paths_multi_hop_with_depth_limits(api):
    res = _ok(api.call_tool("ontology.paths", {
        "type": "Post", "pk": "run1:post:0", "max_depth": 2, "target_type": "Segment",
        "link_types": ["PostAuthor", "AgentSegment"]}, GUEST))
    assert res["count"] == 1
    steps = res["paths"][0]
    assert [(s["link_type"], s["type"]) for s in steps] == [("PostAuthor", "Agent"), ("AgentSegment", "Segment")]
    assert _err(api.call_tool("ontology.paths", {"type": "Post", "pk": "run1:post:0", "max_depth": 7}, GUEST))["code"] \
        == "invalid_argument"
    assert _err(api.call_tool("ontology.paths", {"type": "Post", "pk": "run1:post:0", "max_depth": 0}, GUEST))["code"] \
        == "invalid_argument"
    assert _err(api.call_tool("ontology.paths", {"type": "Post", "pk": "missing"}, GUEST))["code"] \
        == "invalid_argument"


def test_reachable_is_policy_filtered_and_reports_depth(denied_api):
    guest = _ok(denied_api.call_tool("ontology.reachable", {
        "type": "Run", "pk": "run1", "max_depth": 1, "target_type": "Agent"}, GUEST))
    admin = _ok(denied_api.call_tool("ontology.reachable", {
        "type": "Run", "pk": "run1", "max_depth": 1, "target_type": "Agent"}, ADMIN))
    assert guest["count"] == 2 and admin["count"] == 3
    assert all(r["depth"] == 1 and "city" not in r["object"] for r in guest["objects"])


def test_metric_tool_computes_and_groups(api):
    res = _ok(api.call_tool("ontology.metric", {"metric": "AverageStanceShift"}, GUEST))
    assert res["value"] == pytest.approx((0.4 + 0.2 + -0.1) / 3)
    grouped = _ok(api.call_tool("ontology.metric", {"metric": "AverageStanceShift", "group_by": "segment"}, GUEST))
    assert grouped["value"]["students"] == pytest.approx(0.3)
    assert grouped["value"]["retirees"] == pytest.approx(-0.1)
    filtered = _ok(api.call_tool("ontology.metric", {
        "metric": "AverageStanceShift", "filters": {"segment": "students"}}, GUEST))
    assert filtered["value"] == pytest.approx(0.3)
    assert _err(api.call_tool("ontology.metric", {"metric": "Nope"}, GUEST))["code"] == "invalid_argument"
    assert _err(api.call_tool("ontology.metric", {"metric": "AverageStanceShift", "group_by": "nope"}, GUEST))["code"] \
        == "invalid_argument"


def test_metric_respects_row_and_column_policies(denied_api):
    # A2 is hidden from guests, so the governed average is computed over the visible rows only.
    guest = _ok(denied_api.call_tool("ontology.metric", {"metric": "AgentCount"}, GUEST))
    assert guest["value"] == 2
    assert _ok(denied_api.call_tool("ontology.metric", {"metric": "AgentCount"}, ADMIN))["value"] == 3
    # stance_shift is a hidden column: the metric over it is refused, not leaked.
    err = _err(denied_api.call_tool("ontology.metric", {"metric": "AverageStanceShift"}, GUEST))
    assert err["code"] == "policy_denied"
    assert _ok(denied_api.call_tool("ontology.metric", {"metric": "AverageStanceShift"}, ADMIN))["value"] \
        == pytest.approx(0.5 / 3)


def test_lineage_tool_edges_and_impact(api):
    edges = _ok(api.call_tool("ontology.lineage", {}, GUEST))
    assert edges["count"] == len(api.registry.lineage.edges) and edges["count"] > 0
    down = _ok(api.call_tool("ontology.lineage", {"node": "Agent.stance_shift", "direction": "downstream"}, GUEST))
    assert "metric:AverageStanceShift" in down["nodes"]
    up = _ok(api.call_tool("ontology.lineage", {"node": "metric:AverageStanceShift", "direction": "upstream"}, GUEST))
    assert "Agent.stance_shift" in up["nodes"]
    assert _err(api.call_tool("ontology.lineage", {"node": "x", "direction": "sideways"}, GUEST))["code"] \
        == "invalid_argument"


# ---------------------------------------------------------------------- actions / audit / persistence
def test_action_dry_run_then_commit_with_persistence(tmp_path):
    reg = seed_zerkalo_ontology()
    ingest_run(reg, _make_run(tmp_path))
    store = tmp_path / "ontology.json"
    api = OntologyAgentAPI(reg, store_path=store)
    params = {"forecast_id": "run1:forecast", "confidence": "high"}

    before_audit = len(reg.audit_log)
    dry = _ok(api.call_tool("ontology.action", {"action": "SetForecastConfidence", "params": params,
                                                 "dry_run": True}, ANALYST))
    assert dry["status"] == "dry_run_success"
    assert dry["changes"]["objects"][0]["changed"] == ["confidence"]
    assert dry["changes"]["objects"][0]["before"]["confidence"] == "medium"
    assert dry["changes"]["objects"][0]["after"]["confidence"] == "high"
    assert reg.get_object("Forecast", "run1:forecast")["confidence"] == "medium"
    assert len(reg.audit_log) == before_audit
    assert not store.exists()

    done = _ok(api.call_tool("ontology.action", {"action": "SetForecastConfidence", "params": params}, ANALYST))
    assert done["status"] == "success"
    assert reg.get_object("Forecast", "run1:forecast")["confidence"] == "high"
    assert reg.verify_audit_chain() is None
    assert store.is_file()

    # A fresh API opened from the store sees the committed change and the intact chain.
    reopened = open_api(store)
    assert reopened.registry.get_object("Forecast", "run1:forecast")["confidence"] == "high"
    assert reopened.registry.verify_audit_chain() is None


def test_action_validation_and_policy_errors(api):
    api.registry.put_object("Device", {"device_id": "d1", "name": "sensor", "status": "ok", "rssi": -50})
    # Missing parameter and wrong type are rejected before anything runs.
    err = _err(api.call_tool("ontology.action", {"action": "SetForecastConfidence",
                                                 "params": {"forecast_id": "run1:forecast"}}, ANALYST))
    assert err["code"] == "invalid_argument"
    err = _err(api.call_tool("ontology.action", {"action": "ResetDevice", "params": {"device_id": "d1"}}, GUEST))
    assert err["code"] == "policy_denied"
    # The action's own RBAC policy denies anyone outside admin/operator.
    err = _err(api.call_tool("ontology.action", {"action": "ResetDevice", "params": {"device_id": "d1"}}, ANALYST))
    assert err["code"] == "policy_denied"
    # The declarative role precondition on the forecast action rejects a guest.
    err = _err(api.call_tool("ontology.action", {"action": "SetForecastConfidence",
                                                 "params": {"forecast_id": "run1:forecast", "confidence": "high"}}, GUEST))
    assert err["code"] == "precondition_failed"
    # A failing callable precondition (unknown confidence) is reported the same way.
    err = _err(api.call_tool("ontology.action", {"action": "SetForecastConfidence",
                                                 "params": {"forecast_id": "run1:forecast", "confidence": "certain"}}, ANALYST))
    assert err["code"] == "precondition_failed"
    ok = _ok(api.call_tool("ontology.action", {"action": "ResetDevice", "params": {"device_id": "d1"},
                                               "dry_run": True}, {"role": "operator"}))
    assert ok["status"] == "dry_run_success"
    assert api.registry.get_object("Device", "d1")["status"] == "ok"
    assert _err(api.call_tool("ontology.action", {"action": "NoSuchAction", "params": {}}, ADMIN))["code"] \
        == "ontology_error"
    assert _err(api.call_tool("ontology.action", {"action": "ResetDevice", "params": []}, ADMIN))["code"] \
        == "invalid_argument"


def test_audit_tool_is_role_restricted_and_verifies_chain(api):
    assert _err(api.call_tool("ontology.audit", {}, GUEST))["code"] == "policy_denied"
    res = _ok(api.call_tool("ontology.audit", {"limit": 5}, ADMIN))
    assert res["chain_intact"] is True and res["first_bad_index"] is None
    assert res["returned"] == 5 and res["total"] == len(api.registry.audit_log)
    assert _ok(api.call_tool("ontology.audit", {"limit": 3}, {"role": "auditor"}))["returned"] == 3
    assert _err(api.call_tool("ontology.audit", {"limit": 5000}, ADMIN))["code"] == "invalid_argument"
    # Tampering with the log is reported, not hidden.
    api.registry.audit_log[0]["event_type"] = "EDITED"
    assert _ok(api.call_tool("ontology.audit", {"limit": 1}, ADMIN))["chain_intact"] is False


# ---------------------------------------------------------------------- REST router
def test_http_router_read_routes(api):
    assert handle_http(api, "GET", "/ontology/health")[0] == 200
    status, payload = handle_http(api, "GET", "/ontology/tools")
    assert status == 200 and any(t["name"] == "ontology.search" for t in payload["result"]["tools"])
    status, payload = handle_http(api, "GET", "/ontology/types")
    assert status == 200 and "Run" in payload["result"]["object_types"]
    status, payload = handle_http(api, "GET", "/ontology/types/Agent")
    assert status == 200 and payload["result"]["type"]["primary_key"] == "agent_id"
    status, payload = handle_http(api, "POST", "/ontology/tools/ontology.search", {"type": "Agent"}, GUEST)
    assert status == 200 and payload["result"]["count"] == 3
    status, payload = handle_http(api, "POST", "/ontology/search", {"type": "Agent", "limit": 2}, GUEST)
    assert status == 200 and payload["result"]["count"] == 2
    status, payload = handle_http(api, "GET",
                                  "/ontology/neighbors?type=Run&pk=run1&direction=out&link_types=RunAgents", None, GUEST)
    assert status == 200 and payload["result"]["count"] == 3
    status, payload = handle_http(api, "GET", "/ontology/paths?type=Post&pk=run1:post:0&max_depth=2"
                                            "&target_type=Segment&link_types=PostAuthor,AgentSegment", None, GUEST)
    assert status == 200 and payload["result"]["count"] == 1
    status, payload = handle_http(api, "GET", "/ontology/metric?metric=AgentCount", None, GUEST)
    assert status == 200 and payload["result"]["value"] == 3
    status, payload = handle_http(api, "GET", "/ontology/lineage?node=Agent.stance_shift&direction=downstream",
                                  None, GUEST)
    assert status == 200 and "metric:AverageStanceShift" in payload["result"]["nodes"]


def test_http_router_action_and_error_statuses(api):
    params = {"params": {"forecast_id": "run1:forecast", "confidence": "low"}, "dry_run": True}
    status, payload = handle_http(api, "POST", "/ontology/actions/SetForecastConfidence", params, ANALYST)
    assert status == 200 and payload["result"]["status"] == "dry_run_success"
    status, payload = handle_http(api, "POST", "/ontology/actions/SetForecastConfidence", params, GUEST)
    assert status == 409 and payload["error"]["code"] == "precondition_failed"
    # The path names the action; a body 'action' key cannot redirect it.
    status, payload = handle_http(api, "POST", "/ontology/actions/SetForecastConfidence",
                                  {"action": "ResetDevice", "params": params["params"]}, ANALYST)
    assert status == 200 and payload["result"]["action"] == "SetForecastConfidence"
    status, payload = handle_http(api, "GET", "/ontology/audit?limit=2", None, ADMIN)
    assert status == 200 and payload["result"]["returned"] == 2
    status, payload = handle_http(api, "GET", "/ontology/audit", None, GUEST)
    assert status == 403 and payload["error"]["code"] == "policy_denied"
    status, payload = handle_http(api, "POST", "/ontology/search", {"type": "Agent", "bogus": 1}, GUEST)
    assert status == 400 and payload["error"]["code"] == "invalid_argument"
    status, payload = handle_http(api, "POST", "/ontology/tools/ontology.nope", {}, GUEST)
    assert status == 404 and payload["error"]["code"] == "unknown_tool"
    status, payload = handle_http(api, "GET", "/ontology/nope", None, GUEST)
    assert status == 404
    status, payload = handle_http(api, "GET", "/elsewhere", None, GUEST)
    assert status == 404
    status, payload = handle_http(api, "POST", "/ontology/search", ["not", "an", "object"], GUEST)
    assert status == 400


# ---------------------------------------------------------------------- live HTTP server
def test_http_server_end_to_end():
    api = OntologyAgentAPI(seed_zerkalo_ontology())
    api.registry.put_object("Device", {"device_id": "d1", "name": "sensor", "status": "ok", "rssi": -50})
    # Identity comes from the server's context_provider (here a test header), never from the body.
    srv = make_server(api, port=0, context_provider=lambda h: {"role": h.get("X-Test-Role", "guest")})
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None, role="guest"):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET",
                                     headers={"Content-Type": "application/json", "X-Test-Role": role})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        status, payload = call("/ontology/health")
        assert status == 200 and payload["result"]["status"] == "ok"
        status, payload = call("/ontology/search", {"type": "Device"})
        assert status == 200 and payload["result"]["count"] == 1
        status, payload = call("/ontology/actions/ResetDevice", {"params": {"device_id": "d1"}})
        assert status == 403 and payload["error"]["code"] == "policy_denied"
        status, payload = call("/ontology/actions/ResetDevice", {"params": {"device_id": "d1"}}, role="operator")
        assert status == 200 and payload["result"]["status"] == "success"
        assert api.registry.get_object("Device", "d1")["status"] == "reset"
        assert api.registry.verify_audit_chain() is None
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_lineage_graph_export_and_timestamps():
    from zerkalo.ontology.core import LineageGraph
    g = LineageGraph()
    g.add_edge("file:a.json#x", "Run.x", "ingest")
    g.add_edge("file:a.json#x", "Run.x", "ingest")  # duplicate ignored
    g.add_edge("Run.x", "Run", "derive")
    assert len(g.edges) == 2 and all("recorded_at" in e for e in g.edges)
    out = g.export_graph()
    assert out["roots"] == ["file:a.json#x"] and out["leaves"] == ["Run"]
    kinds = {n["id"]: n["kind"] for n in out["nodes"]}
    assert kinds == {"file:a.json#x": "source_field", "Run.x": "field", "Run": "object"}
    import json
    json.dumps(out)


def test_deprecated_type_is_flagged_in_describe_and_blocks_writes(api):
    from zerkalo.ontology.core import ObjectType, SchemaValidationError
    ot = api.registry.object_types["Device"]
    api.registry.register_object_type(ObjectType(
        ot.name, ot.primary_key, dict(ot.properties), deprecated=True))
    res = _ok(api.call_tool("ontology.describe", {}, GUEST))
    assert res["object_types"]["Device"]["deprecated"] is True
    assert res["object_types"]["Run"]["deprecated"] is False
    with pytest.raises(SchemaValidationError, match="deprecated"):
        api.registry.put_object("Device", {ot.primary_key: "d-new"})


def test_tool_descriptors_are_unique_and_strict():
    api = OntologyAgentAPI(seed_zerkalo_ontology())
    names = [t["name"] for t in api.tools()]
    assert len(names) == len(set(names))
    assert all(n.startswith("ontology.") for n in names)
    for t in api.tools():
        assert t["inputSchema"]["additionalProperties"] is False
        assert t["description"]


def test_http_router_rejects_bad_integer_and_wrong_method(api):
    status, payload = handle_http(api, "GET", "/ontology/paths?type=Post&pk=run1:post:0&max_depth=abc", None, GUEST)
    assert status == 400 and payload["error"]["code"] == "invalid_argument"
    status, payload = handle_http(api, "DELETE", "/ontology/types", None, GUEST)
    assert status == 404 and payload["ok"] is False
    status, payload = handle_http(api, "GET", "/ontology/search", None, GUEST)
    assert status == 404


def test_call_tool_rejects_unknown_tool_and_arguments(api):
    r = api.call_tool("ontology.nope", {})
    assert r["ok"] is False and r["error"]["code"] == "unknown_tool"
    r = api.call_tool("ontology.describe", {"bogus": 1})
    assert r["ok"] is False and r["error"]["code"] == "invalid_argument"
    r = api.call_tool("ontology.describe", ["x"])
    assert r["ok"] is False and r["error"]["code"] == "invalid_argument"
    m = api.mcp_call("ontology.nope")
    assert m["isError"] is True


def test_audit_tool_denied_for_guest_and_limit_bounds(api):
    denied = api.call_tool("ontology.audit", {}, GUEST)
    assert denied["ok"] is False
    ok = api.call_tool("ontology.audit", {"limit": 0}, ADMIN)
    assert ok["ok"] is True
    too_big = api.call_tool("ontology.audit", {"limit": 10**9}, ADMIN)
    assert too_big["ok"] is False and too_big["error"]["code"] == "invalid_argument"


def test_paths_and_reachable_reject_out_of_range_depth(api):
    types = api.call_tool("ontology.describe", {}, ADMIN)
    assert types["ok"] is True
    for tool in ("ontology.paths", "ontology.reachable"):
        for bad in (0, -1, 10**6, True, "2"):
            res = api.call_tool(tool, {"type": "Run", "pk": "x", "max_depth": bad}, ADMIN)
            assert res["ok"] is False
            assert res["error"]["code"] in ("invalid_argument", "not_found", "validation_error")


def test_mcp_call_success_shape_and_list_tools(api):
    ok = api.mcp_call("ontology.describe", {}, ADMIN)
    assert ok["isError"] is False
    assert len(ok["content"]) == 1 and ok["content"][0]["type"] == "text"
    assert isinstance(json.loads(ok["content"][0]["text"]), dict)
    listed = api.mcp_list_tools()
    assert [t["name"] for t in listed["tools"]] == [t["name"] for t in api.tools()]
    bad = api.mcp_call("ontology.describe", {"bogus": 1}, ADMIN)
    assert bad["isError"] is True
    assert json.loads(bad["content"][0]["text"])["code"] == "invalid_argument"


def test_every_tool_is_documented():
    from pathlib import Path

    doc = (Path(__file__).resolve().parents[1] / "docs" / "ONTOLOGY.md").read_text(encoding="utf-8")
    api = OntologyAgentAPI(seed_zerkalo_ontology())
    missing = [t["name"] for t in api.tools() if t["name"] not in doc]
    assert not missing, missing
