import json

from zerkalo.cli import main


def _run(capsys, *argv):
    code = main(["ontology", *argv])
    return code, capsys.readouterr()


def test_tools_lists_descriptors(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    names = {t["name"] for t in json.loads(cap.out)["tools"]}
    assert {"ontology.describe", "ontology.action", "ontology.audit"} <= names


def test_call_describe(capsys):
    code, cap = _run(capsys, "call", "ontology.describe")
    assert code == 0
    assert json.loads(cap.out)["ok"] is True


def test_call_unknown_tool_exits_1(capsys):
    code, cap = _run(capsys, "call", "ontology.nope")
    assert code == 1
    assert json.loads(cap.out)["error"]["code"] == "unknown_tool"


def test_bad_args_json_exits_2(capsys):
    code, cap = _run(capsys, "call", "ontology.describe", "--args", "{nope")
    assert code == 2
    assert "JSON" in cap.err
    code, cap = _run(capsys, "call", "ontology.describe", "--args", "[1]")
    assert code == 2


def test_default_role_cannot_read_audit_but_admin_can(capsys):
    code, cap = _run(capsys, "call", "ontology.audit")
    assert code == 1
    assert json.loads(cap.out)["error"]["code"] == "policy_denied"
    code, cap = _run(capsys, "--role", "admin", "call", "ontology.audit")
    assert code == 0
    assert json.loads(cap.out)["result"]["chain_intact"] is True


def test_store_roundtrip_via_cli(capsys, tmp_path):
    store = str(tmp_path / "onto.json")
    code, cap = _run(capsys, "--store", store, "call", "ontology.describe")
    assert code == 0


def test_readme_points_to_ontology_doc():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    assert "docs/ONTOLOGY.md" in (root / "README.md").read_text(encoding="utf-8")
    assert (root / "docs" / "ONTOLOGY.md").is_file()


def test_search_via_cli_returns_ok_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.describe_type", "--args", '{"type": "NoSuchType"}')
    out = json.loads(cap.out)
    assert code == 1
    assert out["ok"] is False
    assert "error" in out


def test_call_non_object_args_json_rejected_without_stdout(capsys):
    code, cap = _run(capsys, "call", "ontology.describe", "--args", "\"x\"")
    assert code == 2
    assert cap.out == ""


def test_call_metric_unknown_name_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.metric", "--args", '{"name": "no_such_metric"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_malformed_args_json_exits_2_without_stdout(capsys):
    code, cap = _run(capsys, "call", "ontology.search", "--args", "{not json")
    assert code == 2
    assert cap.out == ""


def test_call_describe_type_unknown_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.describe_type", "--args", '{"name": "NoSuchType"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_neighbors_unknown_object_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.neighbors", "--args", '{"type": "NoSuchType", "id": "x"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_search_unknown_type_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.search", "--args", '{"type": "NoSuchType"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_lineage_unknown_object_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.lineage", "--args", '{"type": "NoSuchType", "id": "x"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_audit_without_role_is_policy_denied(capsys):
    code, cap = _run(capsys, "call", "ontology.audit")
    assert code == 1
    assert json.loads(cap.out)["error"]["code"] == "policy_denied"


def test_call_unknown_tool_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.nope")
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_reachable_unknown_type_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.reachable", "--args", '{"type": "NoSuchType", "id": "x"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_non_object_args_exits_2_without_stdout(capsys):
    code, cap = _run(capsys, "call", "ontology.search", "--args", "[1, 2]")
    assert code == 2
    assert cap.out == ""
    assert "JSON object" in cap.err


def test_serve_out_of_range_port_exits_2(capsys):
    code, cap = _run(capsys, "serve", "--port", "70000")
    assert code == 2
    assert cap.out == ""


def test_call_paths_unknown_type_is_error_envelope(capsys):
    code, cap = _run(capsys, "call", "ontology.paths", "--args", '{"type": "NoSuchType", "id": "x", "target_type": "NoSuchType", "target_id": "y"}')
    assert code == 1
    assert json.loads(cap.out)["ok"] is False


def test_call_action_unknown_is_error_envelope(capsys):
    rc = main(["ontology", "call", "ontology.action", "--args", '{"action": "NoSuchAction", "dry_run": true}'])
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert rc != 2


def test_call_unknown_tool_envelope_has_no_stderr_traceback(capsys):
    code, cap = _run(capsys, "call", "ontology.nope", "--args", "{}")
    assert code == 1
    assert json.loads(cap.out)["ok"] is False
    assert "Traceback" not in cap.err


def test_tools_descriptors_have_names_and_schemas(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    tools = json.loads(cap.out)["tools"]
    assert len(tools) >= 10
    names = [t["name"] for t in tools]
    assert len(names) == len(set(names))
    for t in tools:
        assert t["name"].startswith("ontology.")
        assert isinstance(t.get("description"), str) and t["description"]


def test_call_describe_is_deterministic_across_runs(capsys):
    _, first = _run(capsys, "call", "ontology.describe")
    _, second = _run(capsys, "call", "ontology.describe")
    assert first.out == second.out


def test_tools_output_is_deterministic_across_runs(capsys):
    _, a = _run(capsys, "tools")
    _, b = _run(capsys, "tools")
    assert a.out == b.out


def test_call_describe_output_is_single_json_document_without_stderr(capsys):
    code, cap = _run(capsys, "call", "ontology.describe")
    assert code == 0
    assert cap.err == ""
    assert isinstance(json.loads(cap.out), dict)


def test_tools_output_is_single_json_document_without_stderr(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    assert cap.err == ""
    json.loads(cap.out)


def test_call_unknown_tool_output_is_single_json_document_without_stderr(capsys):
    code, cap = _run(capsys, "call", "ontology.nope")
    assert code == 1
    assert cap.err == ""
    assert json.loads(cap.out)["ok"] is False


def test_tools_names_are_unique_and_namespaced(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    names = [t["name"] for t in json.loads(cap.out)["tools"]]
    assert len(names) == len(set(names))
    assert all(n.startswith("ontology.") for n in names)


def test_call_audit_denied_output_is_single_json_document_without_stderr(capsys):
    code, cap = _run(capsys, "call", "ontology.audit")
    assert code == 1
    assert cap.err == ""
    assert json.loads(cap.out)["ok"] is False


def test_tools_each_descriptor_has_description_and_input_schema(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        assert tool["description"]
        assert isinstance(tool.get("inputSchema", tool.get("input_schema")), dict)


def test_tools_input_schemas_are_object_typed(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        schema = tool.get("inputSchema", tool.get("input_schema"))
        assert schema.get("type") == "object"


def test_tools_required_fields_are_declared_properties(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        schema = tool.get("inputSchema", tool.get("input_schema"))
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            assert name in props


def test_tools_descriptor_names_are_nonempty_strings(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        assert isinstance(tool["name"], str) and tool["name"].strip()


def test_tools_descriptors_have_nonempty_descriptions(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        assert isinstance(tool.get("description"), str) and tool["description"].strip()


def test_tools_required_fields_have_no_duplicates(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        schema = tool.get("inputSchema", tool.get("input_schema"))
        req = schema.get("required", [])
        assert len(req) == len(set(req))


def test_tools_property_schemas_are_dicts(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        schema = tool.get("inputSchema", tool.get("input_schema"))
        for prop in schema.get("properties", {}).values():
            assert isinstance(prop, dict)


def test_call_action_unknown_with_store_does_not_create_store_file(capsys, tmp_path):
    store = tmp_path / "onto.json"
    code, cap = _run(capsys, "--store", str(store), "call", "ontology.action",
                     "--args", json.dumps({"action": "NoSuchAction", "params": {}, "dry_run": True}))
    assert code == 1
    assert json.loads(cap.out)["ok"] is False
    assert not store.exists()


def test_tools_names_are_unique(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    names = [t["name"] for t in json.loads(cap.out)["tools"]]
    assert len(names) == len(set(names))


def test_tools_descriptor_names_are_namespaced(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        assert tool["name"].startswith("ontology.")


def test_tools_input_schema_has_no_additional_unknown_top_level_type(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    for tool in json.loads(cap.out)["tools"]:
        props = tool["inputSchema"].get("properties", {})
        assert all(isinstance(k, str) and k for k in props)
        assert all("type" in v or "enum" in v or "oneOf" in v or "anyOf" in v for v in props.values()), tool["name"]


def test_tools_required_is_list_of_strings(capsys):
    _, cap = _run(capsys, "tools")
    for tool in json.loads(cap.out)["tools"]:
        required = tool["input_schema"].get("required", []) if "input_schema" in tool else tool.get("inputSchema", {}).get("required", [])
        assert isinstance(required, list)
        assert all(isinstance(r, str) for r in required)


def test_every_advertised_tool_has_a_handler(capsys):
    code, cap = _run(capsys, "tools")
    names = [t["name"] for t in json.loads(cap.out)["tools"]]
    assert names
    for name in names:
        _code, cap = _run(capsys, "call", name)
        body = json.loads(cap.out)
        assert body.get("error", {}).get("code") != "unknown_tool", name


def test_tool_descriptions_are_unique(capsys):
    _, cap = _run(capsys, "tools")
    descriptions = [t["description"] for t in json.loads(cap.out)["tools"]]
    assert len(descriptions) == len(set(descriptions))


def test_tools_output_is_deterministic(capsys):
    _, first = _run(capsys, "tools")
    _, second = _run(capsys, "tools")
    assert first.out == second.out


def test_tool_names_match_mcp_charset(capsys):
    import re

    _, cap = _run(capsys, "tools")
    for t in json.loads(cap.out)["tools"]:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]{1,64}", t["name"]), t["name"]


def test_tools_list_is_nonempty(capsys):
    code, cap = _run(capsys, "tools")
    assert code == 0
    assert len(json.loads(cap.out)["tools"]) >= 1


def test_every_tool_declares_object_input_schema(capsys):
    _, cap = _run(capsys, "tools")
    for t in json.loads(cap.out)["tools"]:
        schema = t.get("inputSchema") or t.get("input_schema")
        assert isinstance(schema, dict), t["name"]
        assert schema.get("type") == "object", t["name"]


def test_search_unknown_type_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.search", "--args", json.dumps({"type": "NoSuchType"}))
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_call_rejects_non_json_args_with_exit_2(capsys):
    code, cap = _run(capsys, "call", "ontology.describe", "--args", "{not json")
    assert code == 2
    assert "must be JSON" in cap.err
    assert cap.out == ""


def test_call_rejects_non_object_args_with_exit_2(capsys):
    code, cap = _run(capsys, "call", "ontology.describe", "--args", "[1, 2]")
    assert code == 2
    assert "JSON object" in cap.err
    assert cap.out == ""


def test_neighbors_unknown_type_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.neighbors", "--args", json.dumps({"type": "NoSuchType", "pk": "x"}))
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_serve_negative_port_exits_2(capsys):
    code, cap = _run(capsys, "serve", "--port", "-1")
    assert code == 2
    assert "--port must be 0..65535" in cap.err
    assert cap.out == ""


def test_call_missing_required_argument_exits_1_with_invalid_argument(capsys):
    code, cap = _run(capsys, "call", "ontology.search")
    assert code == 1
    assert json.loads(cap.out)["error"]["code"] == "invalid_argument"


def test_serve_port_above_range_exits_2(capsys):
    code, cap = _run(capsys, "serve", "--port", "65536")
    assert code == 2
    assert "--port must be 0..65535" in cap.err
    assert cap.out == ""


def test_describe_type_unknown_type_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.describe_type", "--args", json.dumps({"type": "NoSuchType"}))
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_call_unknown_tool_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.no_such_tool", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_reachable_unknown_type_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.reachable", "--args", json.dumps({"type": "NoSuchType", "pk": "x"}))
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_metric_unknown_metric_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.metric", "--args", json.dumps({"metric": "NoSuch"}))
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"] == "invalid_argument"


def test_lineage_invalid_direction_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.lineage", "--args", json.dumps({"node": "x", "direction": "sideways"}))
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_action_on_missing_forecast_exits_1_with_precondition_failed(capsys):
    args = json.dumps({"action": "SetForecastConfidence",
                       "params": {"forecast_id": "nope", "confidence": "high"}})
    code, cap = _run(capsys, "--role", "admin", "call", "ontology.action", "--args", args)
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"] == "precondition_failed"
    assert "forecast_id exists" in body["error"]["message"]


def test_action_for_default_role_fails_role_precondition(capsys):
    args = json.dumps({"action": "SetForecastConfidence",
                       "params": {"forecast_id": "nope", "confidence": "high"}, "dry_run": True})
    code, cap = _run(capsys, "call", "ontology.action", "--args", args)
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"] == "precondition_failed"
    assert "role in analyst,admin" in body["error"]["message"]


def test_user_flag_does_not_change_role_authorization(capsys):
    code, cap = _run(capsys, "--user", "alice", "call", "ontology.audit")
    assert code == 1
    assert json.loads(cap.out)["error"]["code"] == "policy_denied"
    code, cap = _run(capsys, "--role", "admin", "--user", "alice", "call", "ontology.audit")
    assert code == 0
    assert json.loads(cap.out)["result"]["chain_intact"] is True


def test_store_flag_creates_store_and_audit_chain_is_intact(capsys, tmp_path):
    store = tmp_path / "onto-store"
    code, cap = _run(capsys, "--store", str(store), "--role", "admin", "call", "ontology.audit")
    assert code == 0
    assert json.loads(cap.out)["result"]["chain_intact"] is True
    code, cap = _run(capsys, "--store", str(store), "call", "ontology.describe")
    assert code == 0
    assert json.loads(cap.out)["ok"] is True


def test_tools_output_is_deterministic_and_descriptors_well_formed(capsys):
    _, first = _run(capsys, "tools")
    _, second = _run(capsys, "tools")
    assert first.out == second.out
    tools = json.loads(first.out)["tools"]
    names = [t["name"] for t in tools]
    assert len(names) == len(set(names))
    for t in tools:
        assert t["name"].startswith("ontology.")
        assert t.get("description")


def test_search_missing_type_argument_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.search", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_audit_for_default_role_is_policy_denied(capsys):
    code, cap = _run(capsys, "call", "ontology.audit")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"] == "policy_denied"


def test_paths_missing_arguments_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.paths", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_describe_type_missing_name_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.describe_type", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_neighbors_missing_arguments_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.neighbors", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_lineage_without_arguments_returns_full_graph(capsys):
    code, cap = _run(capsys, "call", "ontology.lineage", "--args", "{}")
    assert code == 0
    body = json.loads(cap.out)
    assert body["ok"] is True


def test_call_rejects_json_null_and_scalar_args_with_exit_2(capsys):
    for bad in ("null", "5", '"x"'):
        code, cap = _run(capsys, "call", "ontology.describe", "--args", bad)
        assert code == 2
        assert "JSON object" in cap.err
        assert cap.out == ""


def test_lineage_unknown_node_returns_empty_downstream_set(capsys):
    code, cap = _run(capsys, "call", "ontology.lineage", "--args", json.dumps({"node": "no-such-node"}))
    assert code == 0
    body = json.loads(cap.out)
    assert body["ok"] is True
    assert body["result"]["count"] == 0
    assert body["result"]["nodes"] == []
    assert body["result"]["direction"] == "downstream"


def test_reachable_missing_arguments_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.reachable", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_metric_missing_arguments_exits_1_with_structured_error(capsys):
    code, cap = _run(capsys, "call", "ontology.metric", "--args", "{}")
    assert code == 1
    body = json.loads(cap.out)
    assert body["ok"] is False
    assert body["error"]["code"]


def test_serve_non_integer_port_exits_2(capsys):
    try:
        code = main(["ontology", "serve", "--port", "abc"])
    except SystemExit as exc:
        code = exc.code
    assert code == 2
    assert capsys.readouterr().out == ""
