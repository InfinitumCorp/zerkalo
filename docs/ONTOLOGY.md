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

Tracks upstream data sources, transformations, ontology objects, and downstream consumers. Supports automated impact analysis (`impact_analysis(node)`) to determine all dependent objects when an upstream schema or entity changes.

## 3. Governed Action Types and Agent Bindings

Declarative action types (e.g., `ResetDevice`) bound to object types, featuring:
- Typed parameter validation.
- RBAC/ABAC role policy checks.
- Dry-run simulation mode returning planned changes without state commitment.
- Immutable, cryptographically hash-chained audit logging (`audit_log` with SHA-256 prev_hash chaining).

## 4. Query and Indexing Engine

Provides filtered object search, multi-hop link traversal, and semantic metric aggregations with real file/JSON serialization and persistence.

## 5. Domain Seeding and API Access

Pre-seeded with real Zerkalo domain models. Usable via Python API, CLI, and agent tool bindings.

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
