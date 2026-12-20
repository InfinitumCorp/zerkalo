"""
Domain seeding and API/Query engine for Zerkalo Unity Ontology.
"""

from zerkalo.ontology.core import OntologyRegistry, ObjectType, LinkType, MetricDefinition, ActionType, LineageGraph

def seed_zerkalo_ontology() -> OntologyRegistry:
    registry = OntologyRegistry()

    # 1. Object Types for Zerkalo domain
    registry.register_object_type(ObjectType(
        name="Device",
        primary_key="device_id",
        properties={"device_id": "string", "name": "string", "status": "string", "rssi": "int"},
        schema_version=1,
        metadata={"domain": "hardware"}
    ))

    registry.register_object_type(ObjectType(
        name="MetricStream",
        primary_key="stream_id",
        properties={"stream_id": "string", "metric_name": "string", "value": "float", "timestamp": "int"},
        schema_version=1,
        metadata={"domain": "telemetry"}
    ))

    registry.register_object_type(ObjectType(
        name="AlertRule",
        primary_key="rule_id",
        properties={"rule_id": "string", "severity": "string", "threshold": "float", "enabled": "bool"},
        schema_version=1,
        metadata={"domain": "governance"}
    ))

    # 2. Link Types
    registry.register_link_type(LinkType(
        name="DeviceStreams",
        source_type="Device",
        target_type="MetricStream",
        cardinality="one-to-many"
    ))

    registry.register_link_type(LinkType(
        name="RuleTargetDevice",
        source_type="AlertRule",
        target_type="Device",
        cardinality="many-to-many"
    ))

    # 3. Governed Metrics
    registry.register_metric(MetricDefinition(
        name="AverageSignalStrength",
        object_type="Device",
        expression="AVG(Device.rssi)",
        description="Average RSSI signal strength across active devices"
    ))

    # 4. Lineage Edges
    registry.lineage.add_edge("Device", "MetricStream", "telemetry_emission")
    registry.lineage.add_edge("MetricStream", "AlertRule", "evaluation_flow")

    # 5. Action Types
    def reset_device_handler(reg: OntologyRegistry, params: dict, ctx: dict):
        dev_id = params["device_id"]
        dev = reg.get_object("Device", dev_id)
        if dev:
            reg.put_object("Device", {**dev, "status": "reset"})
            return {"device_id": dev_id, "new_status": "reset"}
        return {"error": "device_not_found"}

    registry.register_action(ActionType(
        name="ResetDevice",
        object_type="Device",
        parameters={"device_id": "string"},
        preconditions=["device_id exists"],
        policies=[lambda p, c: c.get("role") in ["admin", "operator"]],
        handler=reset_device_handler,
        target_param="device_id",
        description="Set a device's status to 'reset'.",
    ))

    # 6. The simulation domain itself: runs, segments, agents, posts, rounds, forecasts.
    from zerkalo.ontology.zerkalo_domain import register_zerkalo_domain
    register_zerkalo_domain(registry)

    return registry

class OntologyQueryEngine:
    def __init__(self, registry: OntologyRegistry):
        self.registry = registry

    # Comparison operators for ``search_objects`` filters written as ``{"prop": {"gte": 3}}``.
    _OPS = {
        "eq": lambda a, b: a == b,
        "ne": lambda a, b: a != b,
        "gt": lambda a, b: a is not None and a > b,
        "gte": lambda a, b: a is not None and a >= b,
        "lt": lambda a, b: a is not None and a < b,
        "lte": lambda a, b: a is not None and a <= b,
        "in": lambda a, b: a in b,
        "contains": lambda a, b: isinstance(a, (str, list)) and b in a,
    }
    MAX_DEPTH = 6  # hard ceiling for multi-hop traversal, whatever the caller asks for
    MAX_FRONTIER = 50_000  # partial paths kept per hop in find_paths (bounds work on dense graphs)

    def _matches(self, obj: dict, filters: dict) -> bool:
        for k, cond in filters.items():
            val = obj.get(k)
            if isinstance(cond, dict) and cond and set(cond) <= set(self._OPS):
                for op, arg in cond.items():
                    try:
                        if not self._OPS[op](val, arg):
                            return False
                    except TypeError:
                        return False  # incomparable values never match
            elif val != cond:
                return False
        return True

    def search_objects(self, type_name: str, filters: dict = None, order_by: str = None,
                       descending: bool = False, limit: int = None) -> list:
        """Filtered object search.

        A filter value is either a literal (equality) or ``{op: arg}`` with ops
        eq/ne/gt/gte/lt/lte/in/contains. Filters on unknown properties raise, so an agent
        never silently gets an empty answer for a misspelt field. A registry loaded from a
        snapshot without its types registered can still be searched (unchecked).
        """
        ot = self.registry.object_types.get(type_name)
        if ot is None and type_name not in self.registry.objects:
            raise ValueError(f"Unknown object type '{type_name}'")
        filters = filters or {}
        for k in list(filters) + ([order_by] if order_by else []):
            if ot is not None and k not in ot.properties:
                raise ValueError(f"'{type_name}' has no property '{k}'")
        results = [o for o in self.registry.objects.get(type_name, {}).values() if self._matches(o, filters)]
        if order_by:
            present = [o for o in results if o.get(order_by) is not None]
            missing = [o for o in results if o.get(order_by) is None]
            present.sort(key=lambda o: o[order_by], reverse=descending)
            results = present + missing
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be >= 0")
            results = results[:limit]
        return results

    def traverse_links(self, source_type: str, source_pk: any, link_type_name: str,
                       direction: str = "out") -> list:
        """Objects one hop away over one link type.

        ``direction="out"`` follows source->target (``source_type`` must be the link's
        source type); ``"in"`` follows target->source (``source_type`` must be its target type).
        """
        lt = self.registry.link_types.get(link_type_name)
        if not lt:
            return []
        if direction not in ("out", "in"):
            raise ValueError("direction must be 'out' or 'in'")
        here, there, other_type = ("source", "target", lt.target_type) if direction == "out" \
            else ("target", "source", lt.source_type)
        expected = lt.source_type if direction == "out" else lt.target_type
        if source_type != expected:
            return []
        out = []
        for l in self.registry.links:
            if l["link_type"] == link_type_name and l[here] == source_pk:
                obj = self.registry.get_object(other_type, l[there])
                if obj is not None:
                    out.append(obj)
        return out

    def neighbors(self, type_name: str, pk: any, direction: str = "both", link_types: list = None) -> list:
        """Every object one hop away, over all (or the given) link types.

        Returns ``[{"link_type", "direction", "type", "pk", "object"}]``; self-links such as
        PostReplyTo are handled by checking each endpoint's declared type.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in' or 'both'")
        if link_types is not None:
            unknown = [n for n in link_types if n not in self.registry.link_types]
            if unknown:
                raise ValueError(f"Unknown link types: {unknown}")
        out = []
        for l in self.registry.links:
            name = l["link_type"]
            if link_types is not None and name not in link_types:
                continue
            lt = self.registry.link_types.get(name)
            if lt is None:
                continue
            if direction in ("out", "both") and lt.source_type == type_name and l["source"] == pk:
                obj = self.registry.get_object(lt.target_type, l["target"])
                if obj is not None:
                    out.append({"link_type": name, "direction": "out", "type": lt.target_type,
                                "pk": l["target"], "object": obj})
            if direction in ("in", "both") and lt.target_type == type_name and l["target"] == pk:
                obj = self.registry.get_object(lt.source_type, l["source"])
                if obj is not None:
                    out.append({"link_type": name, "direction": "in", "type": lt.source_type,
                                "pk": l["source"], "object": obj})
        return out

    def find_paths(self, type_name: str, pk: any, max_depth: int = 2, direction: str = "both",
                   link_types: list = None, target_type: str = None, limit: int = 1000) -> list:
        """Multi-hop paths (breadth first, no node visited twice on one path).

        Each path is a list of steps ``{"link_type", "direction", "type", "pk"}`` from the start
        node. ``max_depth`` is capped at ``MAX_DEPTH``; ``target_type`` keeps only paths ending
        on that type; at most ``limit`` paths are returned.
        """
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1:
            raise ValueError("max_depth must be a positive int")
        if max_depth > self.MAX_DEPTH:
            raise ValueError(f"max_depth is limited to {self.MAX_DEPTH}")
        if self.registry.get_object(type_name, pk) is None:
            raise ValueError(f"No {type_name} object {pk!r}")
        if target_type is not None and target_type not in self.registry.object_types:
            raise ValueError(f"Unknown object type '{target_type}'")
        results = []
        frontier = [((type_name, pk), [], {(type_name, pk)})]
        for _ in range(max_depth):
            nxt = []
            for (t, p), path, seen in frontier:
                for n in self.neighbors(t, p, direction=direction, link_types=link_types):
                    node = (n["type"], n["pk"])
                    if node in seen:
                        continue
                    step = {"link_type": n["link_type"], "direction": n["direction"],
                            "type": n["type"], "pk": n["pk"]}
                    new_path = path + [step]
                    if target_type is None or n["type"] == target_type:
                        results.append(new_path)
                        if len(results) >= limit:
                            return results
                    nxt.append((node, new_path, seen | {node}))
                    if len(nxt) >= self.MAX_FRONTIER:
                        break
            frontier = nxt
            if not frontier:
                break
        return results

    def reachable(self, type_name: str, pk: any, max_depth: int = 2, direction: str = "both",
                  link_types: list = None, target_type: str = None) -> list:
        """Distinct objects reachable within ``max_depth`` hops, with their shortest distance.

        Plain breadth-first search with one global visited set, so cost stays linear in the
        graph size however many paths exist.
        """
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1:
            raise ValueError("max_depth must be a positive int")
        if max_depth > self.MAX_DEPTH:
            raise ValueError(f"max_depth is limited to {self.MAX_DEPTH}")
        if self.registry.get_object(type_name, pk) is None:
            raise ValueError(f"No {type_name} object {pk!r}")
        if target_type is not None and target_type not in self.registry.object_types:
            raise ValueError(f"Unknown object type '{target_type}'")
        start = (type_name, pk)
        seen = {start}
        frontier = [start]
        found = []
        for depth in range(1, max_depth + 1):
            nxt = []
            for t, p in frontier:
                for n in self.neighbors(t, p, direction=direction, link_types=link_types):
                    node = (n["type"], n["pk"])
                    if node in seen:
                        continue
                    seen.add(node)
                    nxt.append(node)
                    if target_type is None or n["type"] == target_type:
                        found.append({"type": n["type"], "pk": n["pk"], "depth": depth, "object": n["object"]})
            frontier = nxt
            if not frontier:
                break
        return sorted(found, key=lambda r: (r["depth"], r["type"], str(r["pk"])))

    def aggregate_metric(self, metric_name: str, group_by: str = None, filters: dict = None):
        """Evaluate a governed metric through its one canonical computation."""
        if metric_name not in self.registry.metrics:
            raise ValueError(f"Unknown metric '{metric_name}'")
        return self.registry.compute_metric(metric_name, group_by=group_by, filters=filters)
