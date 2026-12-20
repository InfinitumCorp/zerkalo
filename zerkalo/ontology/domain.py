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
        handler=reset_device_handler
    ))

    # 6. The simulation domain itself: runs, segments, agents, posts, rounds, forecasts.
    from zerkalo.ontology.zerkalo_domain import register_zerkalo_domain
    register_zerkalo_domain(registry)

    return registry

class OntologyQueryEngine:
    def __init__(self, registry: OntologyRegistry):
        self.registry = registry

    def search_objects(self, type_name: str, filters: dict) -> list:
        objects = self.registry.objects.get(type_name, {}).values()
        results = []
        for obj in objects:
            match = True
            for k, v in filters.items():
                if obj.get(k) != v:
                    match = False
                    break
            if match:
                results.append(obj)
        return results

    def traverse_links(self, source_type: str, source_pk: any, link_type_name: str) -> list:
        lt = self.registry.link_types.get(link_type_name)
        if not lt:
            return []
        target_type = lt.target_type
        target_pks = []
        for l in self.registry.links:
            if l["link_type"] == link_type_name and l["source"] == source_pk:
                target_pks.append(l["target"])
        
        target_objs = []
        for tpk in target_pks:
            obj = self.registry.get_object(target_type, tpk)
            if obj:
                target_objs.append(obj)
        return target_objs

    def aggregate_metric(self, metric_name: str, group_by: str = None, filters: dict = None):
        """Evaluate a governed metric through its one canonical computation."""
        if metric_name not in self.registry.metrics:
            raise ValueError(f"Unknown metric '{metric_name}'")
        return self.registry.compute_metric(metric_name, group_by=group_by, filters=filters)
