"""
Databricks-style Unity Ontology implementation for Zerkalo.
Provides typed Object Types, Link Types, Property/Metric definitions, schema validation,
lineage, policy checks, actions, and query/traversal engine.
"""

import json
import hashlib
from typing import Dict, Any, List, Optional, Set, Callable
from datetime import datetime, timezone

class OntologyError(Exception):
    pass

class SchemaValidationError(OntologyError):
    pass

class PolicyViolationError(OntologyError):
    pass

class ObjectType:
    def __init__(self, name: str, primary_key: str, properties: Dict[str, str], 
                 schema_version: int = 1, metadata: Optional[Dict[str, Any]] = None, 
                 deprecated: bool = False):
        self.name = name
        self.primary_key = primary_key
        self.properties = properties # prop_name -> type_str (e.g. "string", "int", "float", "bool", "datetime")
        self.schema_version = schema_version
        self.metadata = metadata or {}
        self.deprecated = deprecated

    def validate_instance(self, data: Dict[str, Any]) -> None:
        if self.deprecated:
            raise SchemaValidationError(f"Object type '{self.name}' is deprecated.")
        if self.primary_key not in data:
            raise SchemaValidationError(f"Missing primary key '{self.primary_key}' for object type '{self.name}'.")
        for prop, ptype in self.properties.items():
            if prop in data and data[prop] is not None:
                val = data[prop]
                if ptype == "int" and not isinstance(val, int):
                    raise SchemaValidationError(f"Property '{prop}' must be int, got {type(val).__name__}")
                elif ptype == "float" and not isinstance(val, (int, float)):
                    raise SchemaValidationError(f"Property '{prop}' must be float/int, got {type(val).__name__}")
                elif ptype == "string" and not isinstance(val, str):
                    raise SchemaValidationError(f"Property '{prop}' must be string, got {type(val).__name__}")
                elif ptype == "bool" and not isinstance(val, bool):
                    raise SchemaValidationError(f"Property '{prop}' must be bool, got {type(val).__name__}")

class LinkType:
    def __init__(self, name: str, source_type: str, target_type: str, 
                 cardinality: str = "many-to-many", metadata: Optional[Dict[str, Any]] = None):
        self.name = name
        self.source_type = source_type
        self.target_type = target_type
        self.cardinality = cardinality # "one-to-one", "one-to-many", "many-to-one", "many-to-many"
        self.metadata = metadata or {}

class MetricDefinition:
    def __init__(self, name: str, object_type: str, expression: str, 
                 description: str = "", metadata: Optional[Dict[str, Any]] = None):
        self.name = name
        self.object_type = object_type
        self.expression = expression # canonical computation expression or formula description
        self.description = description
        self.metadata = metadata or {}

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

    def register_object_type(self, obj_type: ObjectType):
        self.object_types[obj_type.name] = obj_type
        if obj_type.name not in self.objects:
            self.objects[obj_type.name] = {}

    def register_link_type(self, link_type: LinkType):
        self.link_types[link_type.name] = link_type

    def register_metric(self, metric: MetricDefinition):
        self.metrics[metric.name] = metric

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
            "audit_log": self.audit_log
        }
        return json.dumps(data, indent=2)

    def deserialize(self, json_str: str):
        data = json.loads(json_str)
        self.objects = data.get("objects", {})
        self.links = data.get("links", [])
        self.lineage.edges = data.get("lineage", [])
        self.audit_log = data.get("audit_log", [])
