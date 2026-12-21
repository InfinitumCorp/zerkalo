# Zerkalo Unity Ontology

The Zerkalo Unity Ontology provides a Databricks-style and Palantir-style governed semantic layer over core domain entities, telemetry, rules, and actions. It eliminates ambiguity for AI agents and automated reasoning by defining canonical objects, relationships, lineage, metrics, and actions in a typed registry.

## 1. Semantic Object and Relationship Layer

- **Object Types**: Strongly typed domain entities (e.g., `Device`, `MetricStream`, `AlertRule`) with primary keys, typed properties, schema versioning, and metadata tags.
- **Link Types**: Explicit directional or multi-way relationships between object types with cardinality constraints (`one-to-one`, `one-to-many`, `many-to-one`, `many-to-many`).
- **Property & Metric Definitions**: Governed KPIs and derived attributes with canonical computation expressions.

Rules enforced by `OntologyRegistry` (`zerkalo/ontology/core.py`):

- Property types: `string`, `int`, `float`, `bool`, `datetime` (ISO 8601 string), `list`, `dict`. `bool` never counts as a number, floats must be finite (no NaN/Infinity), unknown properties are rejected on write, and the primary key (a `string` or `int` property) must be present.
- Schema versions: re-registering an identical schema is a no-op. A changed schema needs a higher `schema_version`, every stored object must still be valid under it, and each version is kept in `schema_history` (persisted) with a `SCHEMA_VERSION` audit entry. Deprecated types refuse writes.
- Link types: source and target types must be registered, and cardinality is enforced on every `put_link` (`one-to-many`: a target has one source; `many-to-one`: a source has one target; `one-to-one`: both).
- Metrics: one name, one canonical computation, either as `AGG(Type.property)` (`AVG`, `SUM`, `MIN`, `MAX`, `COUNT`, `COUNT_DISTINCT`, `COUNT(Type.*)`) or `aggregation=`/`property=`/`filters=`. Numeric aggregations need a numeric property; redefining a name differently is rejected. `compute_metric(name, group_by=..., filters=...)` evaluates it; an empty average/min/max is `None`, an empty sum/count is `0`.

## 2. Lineage and Provenance Graph

Tracks upstream data sources, transformations, ontology objects, and downstream consumers. Supports automated impact analysis (`impact_analysis(node)`) to determine all dependent objects when an upstream schema or entity changes. The inverse, `upstream_of(node)`, returns provenance: every file field, ontology field or metric a node is derived from. Every edge carries a `recorded_at` UTC audit timestamp; duplicates (same upstream, downstream, type) are ignored. `export_graph()` returns the whole graph as JSON (`nodes` with kind source_field/source/field/object and in/out degree, `edges`, `roots`, `leaves`); agents get it with `ontology.lineage {"graph": true}`.

## 3. Governed Action Types and Agent Bindings

Declarative action types (`ActionType`) are bound to one object type. Examples: `ResetDevice` (Device) and `SetForecastConfidence` (Forecast, Zerkalo domain: analysts re-grade a run forecast to low/medium/high).

- **Parameters** map name -> property type. Every value is type-checked with the same rules as object properties, and unknown or missing parameters are rejected.
- **Preconditions** come in two forms. Callables `(registry, params, ctx) -> True | "reason"`, or declarative strings: `"<param> exists"` (an object of the bound type with that primary key exists) and `"role in a,b"`. Unsupported strings are rejected when the action is built, so a precondition is never silently ignored. Failures raise `PreconditionError`.
- **Action policies** (`policies=[fn(params, ctx) -> bool]`) give RBAC/ABAC on the call itself.
- **Row policies** (`registry.register_row_policy(type, name, fn(obj, ctx) -> bool)`) decide which rows a caller may see or change. They apply to the action's `target_param` object, to both the before and after state of every planned write, and to `read_object` / `read_objects`.
- **Column policies** (`registry.register_column_policy(type, prop, read_roles=[...], write_roles=[...])`) control per-property access. Reads drop columns the caller may not see; an action that would change a write-protected column is denied. The primary key can't be hidden. Roles come from `ctx["role"]` and/or `ctx["roles"]`. Column policies are saved by `serialize()` and by the file store (§7).
- **Execution order:** parameter types -> action policies -> target row policies -> preconditions -> handler runs in a **sandbox** (a deep copy of the data) -> the change set is diffed -> column/row write checks.
- **Dry run** (`dry_run=True`) returns `{"status": "dry_run_success", "changes": {"objects": [{op, type, pk, changed, before, after}], "links": [...]}, "result": ...}` and changes nothing, including the audit log.
- **Commit** validates the whole change set first, then applies it through `put_object` (plus link and delete events). It is all-or-nothing: a handler exception or an invalid write leaves the registry unchanged.
- **Audit:** `PUT_OBJECT` / `DELETE_OBJECT` / `PUT_LINK` / `DELETE_LINK` entries are written, followed by `EXECUTE_ACTION` (params, result, change summary, actor). Denials are recorded as `ACTION_DENIED` and failed preconditions as `ACTION_REJECTED`.
- **Immutable, hash-chained audit log:** every entry stores a deep copy of its details and a SHA-256 hash over the entry plus `prev_hash`. `registry.verify_audit_chain()` returns `None` when the chain is intact, or the index of the first tampered entry.
- `ActionType.descriptor()` returns a JSON-safe, tool-style description (name, parameters, preconditions, target) for agent/MCP surfaces.

## 4. Query and Indexing Engine

Provides filtered object search, multi-hop link traversal, and semantic metric aggregations with real file/JSON serialization and persistence.

`OntologyQueryEngine` (`zerkalo/ontology/domain.py`):

- `search_objects(type, filters, order_by=None, descending=False, limit=None)`: a filter value is a literal (equality) or `{op: arg}` with `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `contains`. Filtering or sorting on a property the type doesn't declare raises `ValueError`, so a misspelt field never quietly returns nothing. Values that can't be compared simply don't match.
- `traverse_links(type, pk, link_type, direction="out"|"in")`: one hop over one link type, in either direction.
- `neighbors(type, pk, direction="both", link_types=None)`: every object one hop away as `{link_type, direction, type, pk, object}`. Self-links such as `PostReplyTo` work both ways.
- `find_paths(type, pk, max_depth=2, direction, link_types, target_type, limit=1000)`: breadth-first multi-hop paths that never revisit a node. `max_depth` must be 1..`MAX_DEPTH` (6), and partial paths per hop are capped at `MAX_FRONTIER`.
- `reachable(type, pk, max_depth=2, ...)`: distinct reachable objects with their shortest hop distance, using a single visited-set BFS, so cost grows linearly with the graph.

```python
engine = OntologyQueryEngine(reg)
engine.find_paths("Post", "run1:post:1", max_depth=2, target_type="Segment",
                  link_types=["PostAuthor", "AgentSegment"])   # post -> author -> segment
engine.reachable("Segment", "run1:segment:students", 2, target_type="Post")
engine.search_objects("Agent", {"stance": {"gte": 0.5}}, order_by="stance_shift", descending=True)
```

## 5. Domain Seeding and API Access

Pre-seeded with real Zerkalo domain models (the Device/MetricStream/AlertRule types plus the
Zerkalo run domain in §6). Agents use the governed tool/REST surface in §8; Python callers can
use `OntologyRegistry`, `OntologyQueryEngine`, `OntologyAgentAPI` and the store directly.

## 6. The Zerkalo Run Domain (`zerkalo/ontology/zerkalo_domain.py`)

`register_zerkalo_domain(registry)` declares what a simulation run writes to disk
(`seed_zerkalo_ontology()` calls it too, next to the Device types):

| Object type | Primary key | Source file |
|---|---|---|
| `Run` | `run_id` (the run folder name) | `summary.json` |
| `Segment` | `<run>:segment:<name>` | `summary.json#segments` (`shift` = final - initial) |
| `Agent` | `<run>:agent:<id>` | `agents.json` (`stance_shift` = stance - initial_stance) |
| `Post` | `<run>:post:<id>` | `posts.jsonl` (`engagement` = likes + 2·reposts + 2·comments) |
| `RoundSnapshot` | `<run>:round:<n>` | `timeline.json` |
| `Forecast` | `<run>:forecast` | `forecast.json` |

Links: `RunSegments`, `RunAgents`, `RunPosts`, `RunTimeline` (one-to-many), `AgentSegment`,
`PostAuthor`, `PostReplyTo` (many-to-one), `RunForecast` (one-to-one).

Governed metrics: `AverageFinalSupport`, `AverageSupportDelta`, `RunCount`, `RealRunCount`
(`mock == False`), `AgentCount`, `AverageStanceShift`, `AverageSegmentShift`, `TotalEngagement`,
`PostCount`, `PeakExposure`. All accept `group_by` and `filters`, e.g.
`registry.compute_metric("AverageStanceShift", group_by="segment", filters={"run_id": "baseline"})`.

Field-level lineage runs from file fields (`file:agents.json#stance`) through ontology fields
(`Agent.stance` → `Agent.stance_shift`) to metrics (`metric:AverageStanceShift`) and consumers
(`consumer:report.md`, `consumer:compare`, `consumer:agent`); `lineage.impact_analysis(node)` lists
everything downstream.

`ingest_run(registry, run_folder)` loads a saved run (plaintext or inf512-encrypted, via
`zerkalo.rundata`) through `put_object`/`put_link`, so every row is schema-checked and lands in the
hash-chained audit log. `summary.json` is required; the other files are optional. Damaged files raise
`RunDataError`. `ingest_runs(registry, folder)` loads every run folder in `folder`.

## 7. Persistence (`zerkalo/ontology/store.py`)

The ontology state is kept in one JSON store file, `ontology.json` by default (`default_store_path(runs_folder)`). It is a file, so `ingest_runs` never mistakes it for a run folder.

- `save_registry(registry, path)` writes atomically: a temp file in the same folder, fsync, then rename, using the same `rundata` helpers as run artifacts. It is sealed with inf512-v1 when `INF512_MASTER_KEY` is set. Parent folders are created. It refuses to save a registry whose audit chain is already broken.
- The document holds `format` (`zerkalo-ontology-store`), `version` (1), a `schemas` snapshot (object/link types with schema versions, metric and action names), a SHA-256 `checksum` of the canonical state, and `state`: objects, links, lineage, the hash-chained audit log, schema history and column policies.
- `load_registry(path, registry=None)` / `loads_registry(text, registry=None)` load into a registry that already has its types registered (by default a fresh `seed_zerkalo_ontology()`). They reject an unknown format or version, a checksum mismatch (the file was edited by hand), a broken audit hash chain, objects of unregistered types or objects that no longer fit the current schema, rows stored under the wrong primary key, and links with an unknown type or a missing endpoint. Nothing in the target registry changes unless the whole document checks out. Int primary keys come back as ints, not JSON strings. Rows of a type that was deprecated after they were saved still load, but new writes to that type stay blocked.
- `open_registry(path)` returns the stored registry, or a fresh seeded one if there is no file yet.
- Code is never persisted: action handlers, row policies and metric computations come from the registered domain at load time.
- After a load, new writes continue the same audit chain (the first new entry's `prev_hash` is the stored tail hash).

Tests: `tests/test_ontology_store.py`.

## 8. Agent Surface: MCP-style Tools and REST (`zerkalo/ontology/agent_api.py`)

`OntologyAgentAPI(registry=None, store_path=None)` wraps a registry (a fresh
`seed_zerkalo_ontology()` when none is given) and exposes one policy-aware surface to AI
agents. `open_api(path)` opens the API on a store file (`open_registry`), so an agent process
can be restarted without losing state. When `store_path` is set, a successful (non-dry-run)
action commit is written to the store with `save_registry`.

**Tools** (`api.tools()` returns the descriptors, `api.mcp_list_tools()` the MCP `tools/list`
shape). Each has a name, description and JSON-Schema `inputSchema` with
`additionalProperties: false`; unknown tools and unknown arguments are rejected.

| Tool | Arguments | Returns |
|---|---|---|
| `ontology.describe` | - | object types (schema, version, metadata), link types, metrics, action descriptors |
| `ontology.describe_type` | `type` | that type's schema, touching links, metrics, bound actions |
| `ontology.search` | `type`, `filters?`, `order_by?`, `descending?`, `limit?` | matching objects the caller may see |
| `ontology.neighbors` | `type`, `pk`, `direction?` (`out`/`in`/`both`), `link_types?` | one-hop neighbours with their visible objects |
| `ontology.paths` | `type`, `pk`, `max_depth?` (1..6), `direction?`, `link_types?`, `target_type?`, `limit?` | multi-hop paths (list of steps) |
| `ontology.reachable` | same as paths without `limit` | distinct reachable objects with shortest depth |
| `ontology.metric` | `metric`, `group_by?`, `filters?` | the governed metric value (or `{group: value}`) |
| `ontology.lineage` | `node?`, `direction?` (`downstream`/`upstream`) | all lineage edges, or impact / provenance of a node |
| `ontology.action` | `action`, `params?`, `dry_run?` | `execute_action` result (planned change set or committed) |
| `ontology.audit` | `limit?` (0..1000) | recent audit entries, `chain_intact`, `first_bad_index` |

**Calling:** `api.call_tool(name, arguments, context)` returns
`{"ok": true, "result": ...}` or `{"ok": false, "error": {"code", "message"}}`;
`api.mcp_call(...)` wraps the same in MCP `tools/call` content shape (`isError`). Error codes:
`invalid_argument`, `unknown_tool`, `policy_denied`, `precondition_failed`, `ontology_error`,
`internal_error`. A numeric string is accepted as `pk` for an `int` primary key.

**Policies apply to every read.** Search, neighbours, reachable and metric rows come from
`read_objects` (row policies drop hidden rows, column policies drop hidden columns).
Filtering, ordering, grouping or aggregating on a column the caller may not read raises
`policy_denied` instead of leaking through a count, so a governed metric only ever aggregates
the rows and columns its caller can see. Actions run through `execute_action`, so parameter
types, action policies, row policies, preconditions, column write checks, dry-run and the
hash-chained audit log all apply unchanged. Reading the audit log needs role `admin` or
`auditor`.

**REST router:** `handle_http(api, method, path, body=None, context=None)` is pure (no sockets)
and returns `(status, payload)`; statuses are 200, 400 (`invalid_argument`/`ontology_error`),
403 (`policy_denied`), 404 (`unknown_tool`/unknown route), 409 (`precondition_failed`), 500.

| Method | Path | Equivalent tool |
|---|---|---|
| GET | `/ontology/health` | `{"status": "ok", "api_version": ...}` |
| GET | `/ontology/tools` | `tools()` |
| POST | `/ontology/tools/<tool>` | body = tool arguments, e.g. `{"type": "Agent"}` |
| GET | `/ontology/types` | `ontology.describe` |
| GET | `/ontology/types/<type>` | `ontology.describe_type` |
| POST | `/ontology/search` | body = search arguments |
| GET/POST | `/ontology/neighbors` | query `type`, `pk`, `direction`, `link_types=a,b` |
| GET/POST | `/ontology/paths` | query `type`, `pk`, `max_depth`, `direction`, `link_types`, `target_type`, `limit` |
| GET/POST | `/ontology/reachable` | same as paths without `limit` |
| GET/POST | `/ontology/metric` | query/body `metric`, `group_by`, `filters` |
| GET | `/ontology/lineage?node=&direction=` | `ontology.lineage` |
| POST | `/ontology/actions/<action>` | body `{"params": {...}, "dry_run": false}`; the path names the action |
| GET | `/ontology/audit?limit=` | `ontology.audit` |

**Local HTTP server:** `make_server(api, host="127.0.0.1", port=0, context_provider=None)`
(stdlib `ThreadingHTTPServer`) and `make_handler(...)` serve the router. It binds loopback by
default, writes no request logs, and takes the caller context only from
`context_provider(headers)`: request headers are never trusted as roles, so without a provider
every call has an empty context (guest). Put real authentication in front of it before
exposing it beyond localhost.

```python
from zerkalo.ontology.agent_api import open_api, make_server
api = open_api("runs/ontology.json")
api.call_tool("ontology.search", {"type": "Agent", "filters": {"stance": {"gte": 0.5}}},
              {"role": "analyst"})
api.call_tool("ontology.action", {"action": "SetForecastConfidence",
              "params": {"forecast_id": "run1:forecast", "confidence": "high"}, "dry_run": True},
              {"role": "analyst"})
server = make_server(api, port=8765, context_provider=my_authenticator)
```

Tests: `tests/test_ontology_agent_api.py` (tool descriptors, policy-filtered queries and
metrics, action validation/denial, audit roles, persistence round-trip, router statuses and a
live loopback HTTP round-trip).

## 9. Command line

`zerkalo ontology [--store FILE] [--role ROLE] [--user NAME] <command>`:

- `tools`: print the MCP-style tool descriptors as JSON.
- `call TOOL --args '{...}'`: call one tool through the agent API (policies, dry-run and audit apply). Exit code 0 on success, 1 on a structured error, 2 on bad input.
- `serve [--port N]`: serve the REST surface on 127.0.0.1 with the `--role` context for every caller.

The default role is `viewer`, which cannot write or read the audit log.
