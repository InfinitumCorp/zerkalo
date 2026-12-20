"""
Databricks-style Unity Ontology implementation for Zerkalo.
Provides typed Object Types, Link Types, Property/Metric definitions, schema validation,
lineage, policy checks, actions, and query/traversal engine.
"""

import json
import hashlib
import math
import re
from typing import Dict, Any, List, Optional, Set, Callable
from datetime import datetime, timezone

class OntologyError(Exception):
    pass

class SchemaValidationError(OntologyError):
    pass

class PolicyViolationError(OntologyError):
    pass

PROPERTY_TYPES = frozenset({"string", "int", "float", "bool", "datetime", "list", "dict"})
CARDINALITIES = frozenset({"one-to-one", "one-to-many", "many-to-one", "many-to-many"})
AGGREGATIONS = frozenset({"avg", "sum", "min", "max", "count", "count_distinct"})
NUMERIC_TYPES = frozenset({"int", "float"})


def check_value(type_str: str, val: Any) -> bool:
    """True when ``val`` is a valid value of ontology property type ``type_str``.

    ``bool`` is not accepted as a number (``True`` is an ``int`` in Python), and a
    float must be finite so NaN/Infinity never reach a governed metric or the JSON store.
    """
    if type_str == "string":
        return isinstance(val, str)
    if type_str == "bool":
        return isinstance(val, bool)
    if type_str == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if type_str == "float":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        return math.isfinite(val)
    if type_str == "datetime":
        if not isinstance(val, str):
            return False
        try:
            datetime.fromisoformat(val.replace("Z", "+00:00"))
        except ValueError:
            return False
        return True
    if type_str == "list":
        return isinstance(val, list)
    if type_str == "dict":
        return isinstance(val, dict)
    return False


class ObjectType:
    def __init__(self, name: str, primary_key: str, properties: Dict[str, str],
                 schema_version: int = 1, metadata: Optional[Dict[str, Any]] = None,
                 deprecated: bool = False):
        if not isinstance(name, str) or not name:
            raise SchemaValidationError("Object type name must be a non-empty string.")
        if not properties:
            raise SchemaValidationError(f"Object type '{name}' needs at least one property.")
        for prop, ptype in properties.items():
            if ptype not in PROPERTY_TYPES:
                raise SchemaValidationError(
                    f"Property '{prop}' of '{name}' has unknown type '{ptype}' "
                    f"(allowed: {', '.join(sorted(PROPERTY_TYPES))}).")
        if primary_key not in properties:
            raise SchemaValidationError(f"Primary key '{primary_key}' of '{name}' is not one of its properties.")
        if properties[primary_key] not in ("string", "int"):
            raise SchemaValidationError(f"Primary key '{primary_key}' of '{name}' must be string or int.")
        if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
            raise SchemaValidationError(f"Schema version of '{name}' must be a positive int.")
        self.name = name
        self.primary_key = primary_key
        self.properties = dict(properties)  # prop_name -> type_str
        self.schema_version = schema_version
        self.metadata = metadata or {}
        self.deprecated = deprecated

    def schema(self) -> Dict[str, Any]:
        return {"primary_key": self.primary_key, "properties": dict(self.properties)}

    def validate_instance(self, data: Dict[str, Any]) -> None:
        if self.deprecated:
            raise SchemaValidationError(f"Object type '{self.name}' is deprecated.")
        if not isinstance(data, dict):
            raise SchemaValidationError(f"An object of type '{self.name}' must be a dict.")
        if data.get(self.primary_key) is None:
            raise SchemaValidationError(f"Missing primary key '{self.primary_key}' for object type '{self.name}'.")
        unknown = sorted(set(data) - set(self.properties))
        if unknown:
            raise SchemaValidationError(f"Unknown properties for '{self.name}': {', '.join(unknown)}.")
        for prop, ptype in self.properties.items():
            if prop in data and data[prop] is not None:
                val = data[prop]
                if not check_value(ptype, val):
                    raise SchemaValidationError(
                        f"Property '{prop}' must be {ptype}, got {type(val).__name__}")


class LinkType:
    def __init__(self, name: str, source_type: str, target_type: str,
                 cardinality: str = "many-to-many", metadata: Optional[Dict[str, Any]] = None):
        if cardinality not in CARDINALITIES:
            raise SchemaValidationError(
                f"Link type '{name}' has unknown cardinality '{cardinality}' "
                f"(allowed: {', '.join(sorted(CARDINALITIES))}).")
        self.name = name
        self.source_type = source_type
        self.target_type = target_type
        self.cardinality = cardinality  # "one-to-one", "one-to-many", "many-to-one", "many-to-many"
        self.metadata = metadata or {}

    def definition(self) -> Dict[str, Any]:
        return {"source_type": self.source_type, "target_type": self.target_type,
                "cardinality": self.cardinality}


_EXPR = re.compile(r"^\s*(AVG|SUM|MIN|MAX|COUNT|COUNT_DISTINCT)\(\s*(\w+)\.(\w+|\*)\s*\)\s*$", re.I)


class MetricDefinition:
    """A governed metric: one name, one canonical computation.

    The computation is ``aggregation`` over ``property`` of every object of
    ``object_type`` that matches ``filters`` (exact property values). It can be given
    directly or as an expression such as ``AVG(Device.rssi)`` / ``COUNT(Run.*)``.
    """

    def __init__(self, name: str, object_type: str, expression: str = "",
                 description: str = "", metadata: Optional[Dict[str, Any]] = None,
                 aggregation: Optional[str] = None, property: Optional[str] = None,
                 filters: Optional[Dict[str, Any]] = None):
        if aggregation is None:
            m = _EXPR.match(expression or "")
            if not m:
                raise SchemaValidationError(
                    f"Metric '{name}': expression '{expression}' is not AGG(Type.property).")
            if m.group(2) != object_type:
                raise SchemaValidationError(
                    f"Metric '{name}': expression names '{m.group(2)}' but the metric is on '{object_type}'.")
            aggregation = m.group(1).lower()
            property = None if m.group(3) == "*" else m.group(3)
        aggregation = aggregation.lower()
        if aggregation not in AGGREGATIONS:
            raise SchemaValidationError(f"Metric '{name}': unknown aggregation '{aggregation}'.")
        if property is None and aggregation != "count":
            raise SchemaValidationError(f"Metric '{name}': {aggregation} needs a property.")
        self.name = name
        self.object_type = object_type
        self.aggregation = aggregation
        self.property = property
        self.filters = dict(filters or {})
        self.expression = expression or f"{aggregation.upper()}({object_type}.{property or '*'})"
        self.description = description
        self.metadata = metadata or {}

    def definition(self) -> Dict[str, Any]:
        return {"object_type": self.object_type, "aggregation": self.aggregation,
                "property": self.property, "filters": self.filters}

    def compute(self, objects: List[Dict[str, Any]]) -> Any:
        rows = [o for o in objects if all(o.get(k) == v for k, v in self.filters.items())]
        if self.aggregation == "count":
            if self.property is None:
                return len(rows)
            return sum(1 for o in rows if o.get(self.property) is not None)
        values = [o.get(self.property) for o in rows if o.get(self.property) is not None]
        if self.aggregation == "count_distinct":
            return len({json.dumps(v, sort_keys=True) for v in values})
        if self.aggregation == "sum":
            return sum(values) if values else 0
        if not values:
            return None
        if self.aggregation == "avg":
            return sum(values) / len(values)
        if self.aggregation == "min":
            return min(values)
        return max(values)

class ActionType:
    def __init__(self, name: str, object_type: str, parameters: Dict[str, str],
                 preconditions: List[str] = None, policies: List[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
                 handler: Optional[Callable[..., Any]] = None):
        self.name = name
        self.object_type = object_type
        self.parameters = parameters # param_name -> type_str
        self.preconditions = preconditions or []
        self.policies = policies or []
        self.handler = handler

    def validate_params(self, params: Dict[str, Any]) -> None:
        for p, ptype in self.parameters.items():
            if p not in params:
                raise SchemaValidationError(f"Action '{self.name}' missing parameter '{p}'.")
            val = params[p]
            if ptype == "int" and not isinstance(val, int):
                raise SchemaValidationError(f"Parameter '{p}' must be int.")
            elif ptype == "string" and not isinstance(val, str):
                raise SchemaValidationError(f"Parameter '{p}' must be string.")

class LineageGraph:
    def __init__(self):
        self.edges: List[Dict[str, str]] = [] # list of {"upstream": ..., "downstream": ..., "type": ...}

    def add_edge(self, upstream: str, downstream: str, edge_type: str = "data_flow"):
        edge = {"upstream": upstream, "downstream": downstream, "type": edge_type}
        if edge not in self.edges:
            self.edges.append(edge)

    def impact_analysis(self, node: str) -> Set[str]:
        impacted = set()
        queue = [node]
        while queue:
            current = queue.pop(0)
            for edge in self.edges:
                if edge["upstream"] == current and edge["downstream"] not in impacted:
                    impacted.add(edge["downstream"])
                    queue.append(edge["downstream"])
        return impacted

    def upstream_of(self, node: str) -> Set[str]:
        """Provenance: every node this one is (transitively) derived from."""
        sources = set()
        queue = [node]
        while queue:
            current = queue.pop(0)
            for edge in self.edges:
                if edge["downstream"] == current and edge["upstream"] not in sources:
                    sources.add(edge["upstream"])
                    queue.append(edge["upstream"])
        sources.discard(node)
        return sources

class OntologyRegistry:
    def __init__(self):
        self.object_types: Dict[str, ObjectType] = {}
        self.link_types: Dict[str, LinkType] = {}
        self.metrics: Dict[str, MetricDefinition] = {}
        self.actions: Dict[str, ActionType] = {}
        self.objects: Dict[str, Dict[str, Dict[str, Any]]] = {} # type_name -> {pk_val: data}
        self.links: List[Dict[str, Any]] = [] # {"link_type": ..., "source": ..., "target": ...}
        self.lineage = LineageGraph()
        self.audit_log: List[Dict[str, Any]] = []
        self.schema_history: Dict[str, List[Dict[str, Any]]] = {}

    def register_object_type(self, obj_type: ObjectType) -> None:
        """Register an object type, or a new schema version of one.

        Re-registering the same schema is a no-op (deprecation/metadata may change).
        A changed schema needs a higher ``schema_version``, and every stored object
        must still be valid under it; each version is recorded in ``schema_history``.
        """
        existing = self.object_types.get(obj_type.name)
        if existing is not None:
            same = existing.schema() == obj_type.schema()
            if same and obj_type.schema_version == existing.schema_version:
                self.object_types[obj_type.name] = obj_type
                return
            if obj_type.schema_version <= existing.schema_version:
                raise SchemaValidationError(
                    f"Object type '{obj_type.name}' changed but schema_version {obj_type.schema_version} "
                    f"is not above {existing.schema_version}.")
            if not obj_type.deprecated:
                for pk, data in self.objects.get(obj_type.name, {}).items():
                    try:
                        obj_type.validate_instance(data)
                    except SchemaValidationError as e:
                        raise SchemaValidationError(
                            f"Schema v{obj_type.schema_version} of '{obj_type.name}' rejects "
                            f"stored object {pk!r}: {e}") from None
        self.object_types[obj_type.name] = obj_type
        self.schema_history.setdefault(obj_type.name, []).append(
            {"schema_version": obj_type.schema_version, **obj_type.schema()})
        if obj_type.name not in self.objects:
            self.objects[obj_type.name] = {}
        if existing is not None:
            self._record_audit("SCHEMA_VERSION", obj_type.name, obj_type.schema_version,
                               {"from": existing.schema_version, "to": obj_type.schema_version})

    def register_link_type(self, link_type: LinkType) -> None:
        for role, tname in (("source", link_type.source_type), ("target", link_type.target_type)):
            if tname not in self.object_types:
                raise SchemaValidationError(
                    f"Link type '{link_type.name}': {role} type '{tname}' is not registered.")
        existing = self.link_types.get(link_type.name)
        if existing is not None and existing.definition() != link_type.definition():
            raise SchemaValidationError(f"Link type '{link_type.name}' is already defined differently.")
        self.link_types[link_type.name] = link_type

    def register_metric(self, metric: MetricDefinition) -> None:
        ot = self.object_types.get(metric.object_type)
        if ot is None:
            raise SchemaValidationError(
                f"Metric '{metric.name}': object type '{metric.object_type}' is not registered.")
        if metric.property is not None:
            if metric.property not in ot.properties:
                raise SchemaValidationError(
                    f"Metric '{metric.name}': '{metric.object_type}' has no property '{metric.property}'.")
            if metric.aggregation in ("avg", "sum", "min", "max") and \
                    ot.properties[metric.property] not in NUMERIC_TYPES:
                raise SchemaValidationError(
                    f"Metric '{metric.name}': {metric.aggregation} needs a numeric property, "
                    f"'{metric.property}' is {ot.properties[metric.property]}.")
        for k in metric.filters:
            if k not in ot.properties:
                raise SchemaValidationError(f"Metric '{metric.name}': filter on unknown property '{k}'.")
        existing = self.metrics.get(metric.name)
        if existing is not None and existing.definition() != metric.definition():
            raise SchemaValidationError(
                f"Metric '{metric.name}' already has a canonical computation; register a new name instead.")
        self.metrics[metric.name] = metric

    def compute_metric(self, metric_name: str, group_by: Optional[str] = None,
                       filters: Optional[Dict[str, Any]] = None) -> Any:
        """Evaluate a governed metric, optionally narrowed by ``filters`` and split by ``group_by``.

        With ``group_by`` the result is ``{group_value: metric_value}`` (objects without a
        value for the group property fall under ``None``).
        """
        metric = self.metrics.get(metric_name)
        if metric is None:
            raise OntologyError(f"Unknown metric '{metric_name}'.")
        ot = self.object_types[metric.object_type]
        for k in list(filters or {}) + ([group_by] if group_by else []):
            if k not in ot.properties:
                raise OntologyError(f"'{metric.object_type}' has no property '{k}'.")
        rows = [o for o in self.objects.get(metric.object_type, {}).values()
                if all(o.get(k) == v for k, v in (filters or {}).items())]
        if group_by is None:
            return metric.compute(rows)
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for o in rows:
            groups.setdefault(o.get(group_by), []).append(o)
        return {g: metric.compute(members) for g, members in groups.items()}

    def register_action(self, action: ActionType):
        self.actions[action.name] = action

    def put_object(self, type_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
        if type_name not in self.object_types:
            raise SchemaValidationError(f"Unknown object type '{type_name}'.")
        ot = self.object_types[type_name]
        ot.validate_instance(data)
        pk = data[ot.primary_key]
        self.objects[type_name][pk] = data
        self._record_audit("PUT_OBJECT", type_name, pk, data)
        return data

    def get_object(self, type_name: str, pk: Any) -> Optional[Dict[str, Any]]:
        return self.objects.get(type_name, {}).get(pk)

    def put_link(self, link_type_name: str, source_pk: Any, target_pk: Any):
        if link_type_name not in self.link_types:
            raise SchemaValidationError(f"Unknown link type '{link_type_name}'.")
        lt = self.link_types[link_type_name]
        if source_pk not in self.objects.get(lt.source_type, {}):
            raise SchemaValidationError(f"Source object {source_pk} of type {lt.source_type} not found.")
        if target_pk not in self.objects.get(lt.target_type, {}):
            raise SchemaValidationError(f"Target object {target_pk} of type {lt.target_type} not found.")
        
        link_entry = {"link_type": link_type_name, "source": source_pk, "target": target_pk}
        if link_entry not in self.links:
            same = [l for l in self.links if l["link_type"] == link_type_name]
            # one-to-many: a target has at most one source; many-to-one: a source has at most one target.
            if lt.cardinality in ("one-to-one", "one-to-many") and any(l["target"] == target_pk for l in same):
                raise SchemaValidationError(
                    f"Link '{link_type_name}' is {lt.cardinality}: {lt.target_type} {target_pk!r} already has a source.")
            if lt.cardinality in ("one-to-one", "many-to-one") and any(l["source"] == source_pk for l in same):
                raise SchemaValidationError(
                    f"Link '{link_type_name}' is {lt.cardinality}: {lt.source_type} {source_pk!r} already has a target.")
            self.links.append(link_entry)
            self._record_audit("PUT_LINK", link_type_name, f"{source_pk}->{target_pk}", link_entry)

    def execute_action(self, action_name: str, params: Dict[str, Any], context: Optional[Dict[str, Any]] = None, dry_run: bool = False) -> Dict[str, Any]:
        if action_name not in self.actions:
            raise OntologyError(f"Action '{action_name}' not found.")
        action = self.actions[action_name]
        action.validate_params(params)
        ctx = context or {}
        
        # Policy checks
        for policy in action.policies:
            if not policy(params, ctx):
                raise PolicyViolationError(f"Policy check failed for action '{action_name}'.")

        # Dry run simulation
        if dry_run:
            return {"status": "dry_run_success", "action": action_name, "params": params}

        # Execute handler if present
        result = None
        if action.handler:
            result = action.handler(self, params, ctx)

        self._record_audit("EXECUTE_ACTION", action.name, None, {"params": params, "result": result})
        return {"status": "success", "action": action_name, "result": result}

    def _record_audit(self, event_type: str, target_type: str, target_id: Any, details: Any):
        prev_hash = self.audit_log[-1]["hash"] if self.audit_log else "0" * 64
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "target_type": target_type,
            "target_id": target_id,
            "details": details,
            "prev_hash": prev_hash
        }
        canonical_str = json.dumps(payload, sort_keys=True)
        h = hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()
        payload["hash"] = h
        self.audit_log.append(payload)

    def serialize(self) -> str:
        data = {
            "objects": self.objects,
            "links": self.links,
            "lineage": self.lineage.edges,
            "audit_log": self.audit_log,
            "schema_history": self.schema_history,
        }
        return json.dumps(data, indent=2)

    def deserialize(self, json_str: str):
        data = json.loads(json_str)
        self.objects = data.get("objects", {})
        self.links = data.get("links", [])
        self.lineage.edges = data.get("lineage", [])
        self.audit_log = data.get("audit_log", [])
        self.schema_history = data.get("schema_history", {})
