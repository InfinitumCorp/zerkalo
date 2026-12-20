# Zerkalo Unity Ontology

The Zerkalo Unity Ontology provides a Databricks-style and Palantir-style governed semantic layer over core domain entities, telemetry, rules, and actions. It eliminates ambiguity for AI agents and automated reasoning by defining canonical objects, relationships, lineage, metrics, and actions in a typed registry.

## 1. Semantic Object and Relationship Layer

- **Object Types**: Strongly typed domain entities (e.g., `Device`, `MetricStream`, `AlertRule`) with primary keys, typed properties, schema versioning, and metadata tags.
- **Link Types**: Explicit directional or multi-way relationships between object types with cardinality constraints (`one-to-one`, `one-to-many`, `many-to-one`, `many-to-many`).
- **Property & Metric Definitions**: Governed KPIs and derived attributes with canonical computation expressions.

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
