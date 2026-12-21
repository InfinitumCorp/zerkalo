"""Agent-facing surface for the Unity Ontology: MCP-style tool descriptors + a REST router.

An AI agent never touches the registry directly. It calls named tools with JSON arguments
and a caller context (``role``/``roles``/``user``). Every read goes through the registry's
row and column policies, every write goes through a governed ``ActionType`` (optionally as a
dry run), and a successful commit is persisted to the store when the API has a store path.

Two surfaces over one implementation:

- ``OntologyAgentAPI.tools()`` / ``mcp_list_tools()`` / ``call_tool()`` / ``mcp_call()``:
  MCP-style tool descriptors (name, description, JSON-Schema input) and a dispatcher.
- ``handle_http(api, method, path, body, context)``: a pure REST router returning
  ``(status, payload)``, plus ``make_server()`` / ``make_handler()`` wrapping it in the
  stdlib HTTP server for local use (binds 127.0.0.1 by default).

Errors are structured: ``{"ok": false, "error": {"code", "message"}}``. Codes map to HTTP
statuses (``invalid_argument`` 400, ``unknown_tool`` 404, ``policy_denied`` 403,
``precondition_failed`` 409, ``ontology_error`` 400, ``internal_error`` 500).
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from zerkalo.ontology.core import (
    OntologyError,
    OntologyRegistry,
    PolicyViolationError,
    PreconditionError,
    SchemaValidationError,
)
from zerkalo.ontology.domain import OntologyQueryEngine, seed_zerkalo_ontology
from zerkalo.ontology.store import open_registry, save_registry

API_VERSION = "1.0"
AUDIT_ROLES = ("admin", "auditor")
MAX_AUDIT_LIMIT = 1000
_INT_RE = re.compile(r"^-?\d+$")

# JSON-Schema fragments for tool inputs. ``pk`` is a primary key: string or int.
_PK_SCHEMA = {"type": ["string", "integer"]}


def _tool(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS: List[Dict[str, Any]] = [
    _tool("ontology.describe",
          "List the ontology: object types (schema, version, metadata), link types, governed metrics and action descriptors.",
          {}, []),
    _tool("ontology.describe_type",
          "Describe one object type: its schema, links that touch it, governed metrics and actions bound to it.",
          {"type": {"type": "string"}}, ["type"]),
    _tool("ontology.search",
          "Search objects of a type. Filters are literal values or {op: arg} with op in eq/ne/gt/gte/lt/lte/in/contains. "
          "Rows and columns are filtered by the caller's policies.",
          {
              "type": {"type": "string"},
              "filters": {"type": "object"},
              "order_by": {"type": "string"},
              "descending": {"type": "boolean"},
              "limit": {"type": "integer", "minimum": 0},
          }, ["type"]),
    _tool("ontology.neighbors",
          "List the objects one link hop away from an object (direction out/in/both, optional link_types filter).",
          {
              "type": {"type": "string"},
              "pk": _PK_SCHEMA,
              "direction": {"type": "string", "enum": ["out", "in", "both"]},
              "link_types": {"type": "array", "items": {"type": "string"}},
          }, ["type", "pk"]),
    _tool("ontology.paths",
          "Multi-hop paths from an object (breadth first, depth limit 1..6, optional target_type and link_types).",
          {
              "type": {"type": "string"},
              "pk": _PK_SCHEMA,
              "max_depth": {"type": "integer", "minimum": 1, "maximum": 6},
              "direction": {"type": "string", "enum": ["out", "in", "both"]},
              "link_types": {"type": "array", "items": {"type": "string"}},
              "target_type": {"type": "string"},
              "limit": {"type": "integer", "minimum": 1},
          }, ["type", "pk"]),
    _tool("ontology.reachable",
          "Distinct objects reachable within max_depth hops from an object, with their shortest hop distance.",
          {
              "type": {"type": "string"},
              "pk": _PK_SCHEMA,
              "max_depth": {"type": "integer", "minimum": 1, "maximum": 6},
              "direction": {"type": "string", "enum": ["out", "in", "both"]},
              "link_types": {"type": "array", "items": {"type": "string"}},
              "target_type": {"type": "string"},
          }, ["type", "pk"]),
    _tool("ontology.metric",
          "Evaluate a governed metric (one canonical computation), optionally filtered and split by group_by.",
          {
              "metric": {"type": "string"},
              "group_by": {"type": "string"},
              "filters": {"type": "object"},
          }, ["metric"]),
    _tool("ontology.lineage",
          "Lineage edges, or the downstream impact / upstream provenance of one lineage node.",
          {
              "node": {"type": "string"},
              "direction": {"type": "string", "enum": ["downstream", "upstream"]},
              "graph": {"type": "boolean"},
          }, []),
    _tool("ontology.action",
          "Run a governed action. dry_run=true returns the planned change set and commits nothing. "
          "Parameter types, policies, preconditions and column/row write checks are enforced.",
          {
              "action": {"type": "string"},
              "params": {"type": "object"},
              "dry_run": {"type": "boolean"},
          }, ["action"]),
    _tool("ontology.audit",
          "Recent entries of the hash-chained audit log and its integrity status (needs role admin or auditor).",
          {"limit": {"type": "integer", "minimum": 0, "maximum": MAX_AUDIT_LIMIT}}, []),
]

_TOOL_ARGS: Dict[str, List[str]] = {
    t["name"]: list(t["inputSchema"]["properties"]) for t in TOOLS
}


class AgentAPIError(OntologyError):
    """A tool call was malformed or unknown (mapped to 400/404 on the HTTP surface)."""

    def __init__(self, message: str, code: str = "invalid_argument"):
        super().__init__(message)
        self.code = code


def _code_for(exc: Exception) -> str:
    if isinstance(exc, AgentAPIError):
        return exc.code
    if isinstance(exc, PolicyViolationError):
        return "policy_denied"
    if isinstance(exc, PreconditionError):
        return "precondition_failed"
    if isinstance(exc, (SchemaValidationError, ValueError)):
        return "invalid_argument"
    if isinstance(exc, OntologyError):
        return "ontology_error"
    return "internal_error"


class OntologyAgentAPI:
    """The read/query and action surface an AI agent talks to."""

    def __init__(self, registry: Optional[OntologyRegistry] = None, store_path=None):
        self.registry = registry if registry is not None else seed_zerkalo_ontology()
        self.engine = OntologyQueryEngine(self.registry)
        self.store_path = Path(store_path) if store_path is not None else None

    # ------------------------------------------------------------------ descriptors
    def tools(self) -> List[Dict[str, Any]]:
        """Deep copy of the MCP-style tool descriptors."""
        return copy.deepcopy(TOOLS)

    def mcp_list_tools(self) -> Dict[str, Any]:
        """MCP ``tools/list`` result shape."""
        return {"tools": self.tools()}

    # ------------------------------------------------------------------ dispatch
    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None,
                  context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Call a tool. Returns ``{"ok": true, "result": ...}`` or ``{"ok": false, "error": {...}}``."""
        if not isinstance(name, str) or name not in _TOOL_ARGS:
            return {"ok": False, "error": {"code": "unknown_tool", "message": f"Unknown tool '{name}'."}}
        args = {} if arguments is None else arguments
        if not isinstance(args, dict):
            return {"ok": False, "error": {"code": "invalid_argument", "message": "arguments must be an object"}}
        unknown = sorted(set(args) - set(_TOOL_ARGS[name]))
        if unknown:
            return {"ok": False, "error": {"code": "invalid_argument",
                                           "message": f"Unknown arguments for '{name}': {', '.join(unknown)}"}}
        ctx = dict(context or {}) if isinstance(context, dict) else {}
        handler = getattr(self, "_tool_" + name.split(".", 1)[1])
        try:
            result = handler(args, ctx)
        except Exception as exc:  # structured error, never a crash
            return {"ok": False, "error": {"code": _code_for(exc), "message": str(exc)}}
        return {"ok": True, "result": result}

    def mcp_call(self, name: str, arguments: Optional[Dict[str, Any]] = None,
                 context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """MCP ``tools/call`` result shape (one JSON text content block)."""
        res = self.call_tool(name, arguments, context)
        payload = res["result"] if res["ok"] else res["error"]
        return {
            "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True, default=str)}],
            "isError": not res["ok"],
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _require(args: Dict[str, Any], key: str) -> Any:
        if key not in args or args[key] is None:
            raise AgentAPIError(f"Missing argument '{key}'.")
        return args[key]

    def _object_type(self, type_name: Any):
        if not isinstance(type_name, str):
            raise AgentAPIError("'type' must be a string.")
        ot = self.registry.object_types.get(type_name)
        if ot is None:
            raise AgentAPIError(f"Unknown object type '{type_name}'.")
        return ot

    def _pk(self, type_name: str, pk: Any) -> Any:
        """Primary key from a tool call; a numeric string is accepted for an int primary key."""
        if pk is None or isinstance(pk, bool) or not isinstance(pk, (str, int)):
            raise AgentAPIError("'pk' must be a string or an integer.")
        ot = self.registry.object_types.get(type_name)
        if ot is not None and ot.properties.get(ot.primary_key) == "int" and isinstance(pk, str) \
                and _INT_RE.match(pk):
            return int(pk)
        return pk

    def _require_read_column(self, type_name: str, prop: str, ctx: Dict[str, Any]) -> None:
        if not self.registry._column_allowed(type_name, prop, "read", ctx):
            raise PolicyViolationError(f"Column policy hides {type_name}.{prop} from this caller.")

    def _visible(self, type_name: str, pk: Any, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self.registry.read_object(type_name, pk, ctx)

    def _type_info(self, ot) -> Dict[str, Any]:
        return {
            "name": ot.name,
            "primary_key": ot.primary_key,
            "properties": dict(ot.properties),
            "schema_version": ot.schema_version,
            "metadata": copy.deepcopy(ot.metadata),
            "deprecated": ot.deprecated,
        }

    # ------------------------------------------------------------------ tools: schema
    def _tool_describe(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        reg = self.registry
        return {
            "api_version": API_VERSION,
            "object_types": {n: self._type_info(ot) for n, ot in sorted(reg.object_types.items())},
            "link_types": {n: lt.definition() for n, lt in sorted(reg.link_types.items())},
            "metrics": {n: {"object_type": m.object_type, "expression": m.expression,
                            "description": m.description, "definition": m.definition()}
                        for n, m in sorted(reg.metrics.items())},
            "actions": [a.descriptor() for _, a in sorted(reg.actions.items())],
        }

    def _tool_describe_type(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        ot = self._object_type(self._require(args, "type"))
        reg = self.registry
        links = []
        for lt in reg.link_types.values():
            if lt.source_type == ot.name or lt.target_type == ot.name:
                links.append({"name": lt.name, **lt.definition()})
        metrics = {n: {"expression": m.expression, "description": m.description}
                   for n, m in sorted(reg.metrics.items()) if m.object_type == ot.name}
        actions = [a.descriptor() for _, a in sorted(reg.actions.items()) if a.object_type == ot.name]
        return {"type": self._type_info(ot), "links": links, "metrics": metrics, "actions": actions}

    # ------------------------------------------------------------------ tools: query
    def _tool_search(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        type_name = self._require(args, "type")
        ot = self._object_type(type_name)
        filters = args.get("filters") or {}
        if not isinstance(filters, dict):
            raise AgentAPIError("'filters' must be an object.")
        order_by = args.get("order_by")
        descending = bool(args.get("descending", False))
        limit = args.get("limit")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise AgentAPIError("'limit' must be a non-negative integer.")
        if order_by is not None and not isinstance(order_by, str):
            raise AgentAPIError("'order_by' must be a string.")
        for k in list(filters) + ([order_by] if order_by else []):
            if k not in ot.properties:
                raise AgentAPIError(f"'{type_name}' has no property '{k}'.")
            self._require_read_column(type_name, k, ctx)
        rows = [o for o in self.registry.read_objects(type_name, ctx)
                if self.engine._matches(o, filters)]
        if order_by:
            present = [o for o in rows if o.get(order_by) is not None]
            missing = [o for o in rows if o.get(order_by) is None]
            try:
                present.sort(key=lambda o: o[order_by], reverse=descending)
            except TypeError as exc:
                raise AgentAPIError(f"Values of '{order_by}' are not comparable: {exc}") from None
            rows = present + missing
        if limit is not None:
            rows = rows[:limit]
        return {"type": type_name, "count": len(rows), "objects": rows}

    def _tool_neighbors(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        type_name = self._require(args, "type")
        self._object_type(type_name)
        pk = self._pk(type_name, self._require(args, "pk"))
        direction = args.get("direction", "both")
        link_types = args.get("link_types")
        if link_types is not None and (not isinstance(link_types, list)
                                       or not all(isinstance(x, str) for x in link_types)):
            raise AgentAPIError("'link_types' must be a list of strings.")
        found = self.engine.neighbors(type_name, pk, direction=direction, link_types=link_types)
        out = []
        for n in found:
            obj = self._visible(n["type"], n["pk"], ctx)
            if obj is None:
                continue  # a row policy hides it
            out.append({**n, "object": obj})
        return {"type": type_name, "pk": pk, "count": len(out), "neighbors": out}

    def _check_depth(self, args: Dict[str, Any]) -> int:
        depth = args.get("max_depth", 2)
        if isinstance(depth, bool) or not isinstance(depth, int):
            raise AgentAPIError("'max_depth' must be an integer.")
        if depth < 1 or depth > self.engine.MAX_DEPTH:
            raise AgentAPIError(f"'max_depth' must be 1..{self.engine.MAX_DEPTH}.")
        return depth

    def _tool_paths(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        type_name = self._require(args, "type")
        self._object_type(type_name)
        pk = self._pk(type_name, self._require(args, "pk"))
        depth = self._check_depth(args)
        direction = args.get("direction", "both")
        link_types = args.get("link_types")
        target_type = args.get("target_type")
        limit = args.get("limit", 1000)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise AgentAPIError("'limit' must be a positive integer.")
        paths = self.engine.find_paths(type_name, pk, max_depth=depth, direction=direction,
                                       link_types=link_types, target_type=target_type, limit=limit)
        return {"type": type_name, "pk": pk, "count": len(paths), "paths": paths}

    def _tool_reachable(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        type_name = self._require(args, "type")
        self._object_type(type_name)
        pk = self._pk(type_name, self._require(args, "pk"))
        depth = self._check_depth(args)
        direction = args.get("direction", "both")
        link_types = args.get("link_types")
        target_type = args.get("target_type")
        found = self.engine.reachable(type_name, pk, max_depth=depth, direction=direction,
                                      link_types=link_types, target_type=target_type)
        out = []
        for r in found:
            obj = self._visible(r["type"], r["pk"], ctx)
            if obj is None:
                continue
            out.append({**r, "object": obj})
        return {"type": type_name, "pk": pk, "count": len(out), "objects": out}

    def _tool_metric(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        name = self._require(args, "metric")
        reg = self.registry
        if not isinstance(name, str) or name not in reg.metrics:
            raise AgentAPIError(f"Unknown metric '{name}'.")
        metric = reg.metrics[name]
        ot = reg.object_types[metric.object_type]
        group_by = args.get("group_by")
        filters = args.get("filters") or {}
        if not isinstance(filters, dict):
            raise AgentAPIError("'filters' must be an object.")
        if group_by is not None and not isinstance(group_by, str):
            raise AgentAPIError("'group_by' must be a string.")
        for k in list(filters) + ([group_by] if group_by else []):
            if k not in ot.properties:
                raise AgentAPIError(f"'{metric.object_type}' has no property '{k}'.")
            self._require_read_column(metric.object_type, k, ctx)
        if metric.property is not None:
            self._require_read_column(metric.object_type, metric.property, ctx)
        rows = [o for o in reg.read_objects(metric.object_type, ctx)
                if all(o.get(k) == v for k, v in filters.items())]
        if group_by is None:
            value = metric.compute(rows)
        else:
            groups: Dict[Any, List[Dict[str, Any]]] = {}
            for o in rows:
                groups.setdefault(o.get(group_by), []).append(o)
            value = {g: metric.compute(members) for g, members in groups.items()}
        return {"metric": name, "expression": metric.expression, "group_by": group_by,
                "filters": filters, "value": value}

    def _tool_lineage(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        node = args.get("node")
        if args.get("graph") is True:
            return self.registry.lineage.export_graph()
        if node is None:
            return {"edges": copy.deepcopy(self.registry.lineage.edges),
                    "count": len(self.registry.lineage.edges)}
        if not isinstance(node, str):
            raise AgentAPIError("'node' must be a string.")
        direction = args.get("direction", "downstream")
        if direction == "downstream":
            nodes = sorted(self.registry.lineage.impact_analysis(node))
        elif direction == "upstream":
            nodes = sorted(self.registry.lineage.upstream_of(node))
        else:
            raise AgentAPIError("'direction' must be 'downstream' or 'upstream'.")
        return {"node": node, "direction": direction, "count": len(nodes), "nodes": nodes}

    # ------------------------------------------------------------------ tools: actions
    def _tool_action(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        name = self._require(args, "action")
        params = args.get("params") or {}
        if not isinstance(params, dict):
            raise AgentAPIError("'params' must be an object.")
        dry_run = bool(args.get("dry_run", False))
        result = self.registry.execute_action(name, params, context=ctx, dry_run=dry_run)
        if not dry_run and self.store_path is not None:
            save_registry(self.registry, self.store_path)
        return result

    def _tool_audit(self, args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        limit = args.get("limit", 50)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0 or limit > MAX_AUDIT_LIMIT:
            raise AgentAPIError(f"'limit' must be an integer 0..{MAX_AUDIT_LIMIT}.")
        if not (self.registry._roles(ctx) & set(AUDIT_ROLES)):
            raise PolicyViolationError("Reading the audit log needs role admin or auditor.")
        log = self.registry.audit_log
        bad = self.registry.verify_audit_chain()
        entries = copy.deepcopy(log[-limit:]) if limit else []
        return {"entries": entries, "total": len(log), "returned": len(entries),
                "chain_intact": bad is None, "first_bad_index": bad}


def open_api(store_path) -> OntologyAgentAPI:
    """An API backed by the ontology store file (fresh seeded registry if there is no file yet)."""
    return OntologyAgentAPI(open_registry(store_path), store_path=store_path)


# ---------------------------------------------------------------------- REST surface
_STATUS_BY_CODE = {
    "invalid_argument": 400,
    "unknown_tool": 404,
    "policy_denied": 403,
    "precondition_failed": 409,
    "ontology_error": 400,
    "internal_error": 500,
}


def _status_for(code: str) -> int:
    return _STATUS_BY_CODE.get(code, 400)


def _call(api: OntologyAgentAPI, tool: str, arguments: Dict[str, Any],
          ctx: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    res = api.call_tool(tool, arguments, ctx)
    if res["ok"]:
        return 200, res
    return _status_for(res["error"]["code"]), res


def _query(body: Optional[Dict[str, Any]], params: Dict[str, List[str]], key: str) -> Any:
    if key in params and params[key]:
        return params[key][0]
    if isinstance(body, dict) and key in body:
        return body[key]
    return None


def _int_arg(value: Any, key: str) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        raise AgentAPIError(f"'{key}' must be an integer.")
    if isinstance(value, str) and _INT_RE.match(value):
        return int(value)
    if isinstance(value, int):
        return value
    raise AgentAPIError(f"'{key}' must be an integer.")


def handle_http(api: OntologyAgentAPI, method: str, path: str,
                body: Optional[Dict[str, Any]] = None,
                context: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    """Pure REST router: ``(status, payload)``. No sockets, so tests call it directly.

    Routes:
      GET  /ontology/health
      GET  /ontology/tools
      POST /ontology/tools/<tool>            body = arguments (e.g. {"type": "Agent"})
      GET  /ontology/types
      GET  /ontology/types/<type>
      POST /ontology/search                  {type, filters?, order_by?, descending?, limit?}
      GET|POST /ontology/neighbors           ?type=&pk=&direction=&link_types=a,b
      GET|POST /ontology/paths               ?type=&pk=&max_depth=&direction=&target_type=
      GET|POST /ontology/reachable
      GET|POST /ontology/metric              ?metric=&group_by=
      GET  /ontology/lineage?node=&direction=
      POST /ontology/actions/<action>        {"params": {...}, "dry_run": false}
      GET  /ontology/audit?limit=
    """
    ctx = dict(context or {})
    method = (method or "GET").upper()
    parts = [unquote(p) for p in urlsplit(path or "/").path.split("/") if p]
    params = parse_qs(urlsplit(path or "/").query)
    body = body if isinstance(body, dict) else ({} if body is None else None)
    if body is None:
        return 400, {"ok": False, "error": {"code": "invalid_argument", "message": "Body must be a JSON object."}}

    if not parts or parts[0] != "ontology":
        return 404, {"ok": False, "error": {"code": "not_found", "message": "Unknown route."}}
    rest = parts[1:]

    try:
        if method == "GET" and rest == ["health"]:
            return 200, {"ok": True, "result": {"status": "ok", "api_version": API_VERSION}}
        if method == "GET" and rest == ["tools"]:
            return 200, {"ok": True, "result": {"tools": api.tools()}}
        if method == "POST" and len(rest) == 2 and rest[0] == "tools":
            return _call(api, rest[1], body, ctx)
        if method == "GET" and rest == ["types"]:
            return _call(api, "ontology.describe", {}, ctx)
        if method == "GET" and len(rest) == 2 and rest[0] == "types":
            return _call(api, "ontology.describe_type", {"type": rest[1]}, ctx)
        if method == "POST" and rest == ["search"]:
            return _call(api, "ontology.search", body, ctx)
        if method in ("GET", "POST") and rest == ["neighbors"]:
            args: Dict[str, Any] = {"type": _query(body, params, "type"), "pk": _query(body, params, "pk")}
            for key in ("direction", "link_types"):
                val = _query(body, params, key)
                if val is not None:
                    args[key] = [s for s in val.split(",") if s] if key == "link_types" and isinstance(val, str) else val
            return _call(api, "ontology.neighbors", args, ctx)
        if method in ("GET", "POST") and rest in (["paths"], ["reachable"]):
            args = {"type": _query(body, params, "type"), "pk": _query(body, params, "pk")}
            for key in ("direction", "link_types", "target_type"):
                val = _query(body, params, key)
                if val is not None:
                    args[key] = [s for s in val.split(",") if s] if key == "link_types" and isinstance(val, str) else val
            depth = _int_arg(_query(body, params, "max_depth"), "max_depth")
            if depth is not None:
                args["max_depth"] = depth
            if rest == ["paths"]:
                limit = _int_arg(_query(body, params, "limit"), "limit")
                if limit is not None:
                    args["limit"] = limit
            return _call(api, "ontology." + rest[0], args, ctx)
        if method in ("GET", "POST") and rest == ["metric"]:
            args = {"metric": _query(body, params, "metric")}
            for key in ("group_by", "filters"):
                val = _query(body, params, key)
                if val is not None:
                    args[key] = val
            return _call(api, "ontology.metric", args, ctx)
        if method == "GET" and rest == ["lineage"]:
            args = {}
            node = _query(body, params, "node")
            direction = _query(body, params, "direction")
            if node is not None:
                args["node"] = node
            if direction is not None:
                args["direction"] = direction
            return _call(api, "ontology.lineage", args, ctx)
        if method == "POST" and len(rest) == 2 and rest[0] == "actions":
            return _call(api, "ontology.action", {**body, "action": rest[1]}, ctx)
        if method == "GET" and rest == ["audit"]:
            args = {}
            limit = _int_arg(_query(body, params, "limit"), "limit")
            if limit is not None:
                args["limit"] = limit
            return _call(api, "ontology.audit", args, ctx)
    except AgentAPIError as exc:
        return _status_for(exc.code), {"ok": False, "error": {"code": exc.code, "message": str(exc)}}
    return 404, {"ok": False, "error": {"code": "not_found", "message": "Unknown route."}}


def make_handler(api: OntologyAgentAPI, context_provider: Optional[Callable[[Dict[str, str]], Dict[str, Any]]] = None):
    """Build a stdlib ``BaseHTTPRequestHandler`` serving the REST router.

    The caller context comes from ``context_provider(headers)`` only; request headers are
    never trusted as roles by default, so an unauthenticated caller gets an empty context.
    """
    from http.server import BaseHTTPRequestHandler

    class OntologyHandler(BaseHTTPRequestHandler):
        server_version = "ZerkaloOntology/" + API_VERSION

        def _dispatch(self, method: str) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            raw = self.rfile.read(length) if length > 0 else b""
            body: Any = None
            if raw:
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    self._send(400, {"ok": False, "error": {"code": "invalid_argument",
                                                             "message": "Body must be JSON."}})
                    return
            ctx = context_provider(dict(self.headers)) if context_provider else {}
            status, payload = handle_http(api, method, self.path, body, ctx)
            self._send(status, payload)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def log_message(self, fmt, *args) -> None:  # quiet: never write request data to logs
            return

        def _send(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return OntologyHandler


def make_server(api: OntologyAgentAPI, host: str = "127.0.0.1", port: int = 0,
                context_provider: Optional[Callable[[Dict[str, str]], Dict[str, Any]]] = None):
    """A local ``ThreadingHTTPServer`` for the REST router (loopback by default)."""
    from http.server import ThreadingHTTPServer

    return ThreadingHTTPServer((host, port), make_handler(api, context_provider))
