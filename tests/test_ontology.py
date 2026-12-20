import pytest
from zerkalo.ontology.core import OntologyRegistry, ObjectType, LinkType, MetricDefinition, ActionType, SchemaValidationError, PolicyViolationError
from zerkalo.ontology.domain import seed_zerkalo_ontology, OntologyQueryEngine

def test_registry_validation():
    registry = OntologyRegistry()
    ot = ObjectType(name="User", primary_key="user_id", properties={"user_id": "string", "age": "int"})
    registry.register_object_type(ot)

    # Valid put
    registry.put_object("User", {"user_id": "u1", "age": 30})
    assert registry.get_object("User", "u1") == {"user_id": "u1", "age": 30}

    # Invalid type
    with pytest.raises(SchemaValidationError):
        registry.put_object("User", {"user_id": "u2", "age": "thirty"})

    # Missing primary key
    with pytest.raises(SchemaValidationError):
        registry.put_object("User", {"age": 25})

def test_links_and_cardinality():
    registry = seed_zerkalo_ontology()
    registry.put_object("Device", {"device_id": "dev-1", "name": "Sensor 1", "status": "active", "rssi": -65})
    registry.put_object("MetricStream", {"stream_id": "str-1", "metric_name": "rssi", "value": -65.0, "timestamp": 1234567890})

    registry.put_link("DeviceStreams", "dev-1", "str-1")
    assert len(registry.links) == 1

    # Missing target
    with pytest.raises(SchemaValidationError):
        registry.put_link("DeviceStreams", "dev-1", "str-999")

def test_metrics_and_lineage():
    registry = seed_zerkalo_ontology()
    registry.put_object("Device", {"device_id": "dev-1", "name": "Sensor 1", "status": "active", "rssi": -60})
    registry.put_object("Device", {"device_id": "dev-2", "name": "Sensor 2", "status": "active", "rssi": -80})

    engine = OntologyQueryEngine(registry)
    avg_rssi = engine.aggregate_metric("AverageSignalStrength")
    assert avg_rssi == -70.0

    impact = registry.lineage.impact_analysis("Device")
    assert "MetricStream" in impact
    assert "AlertRule" in impact

def test_action_validation_and_dry_run():
    registry = seed_zerkalo_ontology()
    registry.put_object("Device", {"device_id": "dev-1", "name": "Sensor 1", "status": "active", "rssi": -65})

    # Policy denial
    with pytest.raises(PolicyViolationError):
        registry.execute_action("ResetDevice", {"device_id": "dev-1"}, context={"role": "guest"})

    # Dry run
    res = registry.execute_action("ResetDevice", {"device_id": "dev-1"}, context={"role": "admin"}, dry_run=True)
    assert res["status"] == "dry_run_success"

    # Actual execution
    res2 = registry.execute_action("ResetDevice", {"device_id": "dev-1"}, context={"role": "admin"}, dry_run=False)
    assert res2["status"] == "success"
    assert registry.get_object("Device", "dev-1")["status"] == "reset"

def test_audit_log_immutability():
    registry = seed_zerkalo_ontology()
    registry.put_object("Device", {"device_id": "dev-1", "name": "Sensor 1", "status": "active", "rssi": -65})
    registry.put_object("Device", {"device_id": "dev-2", "name": "Sensor 2", "status": "active", "rssi": -70})

    assert len(registry.audit_log) >= 2
    # Verify hash chaining
    for i in range(1, len(registry.audit_log)):
        prev = registry.audit_log[i - 1]
        curr = registry.audit_log[i]
        assert curr["prev_hash"] == prev["hash"]

def test_query_engine_and_persistence():
    registry = seed_zerkalo_ontology()
    registry.put_object("Device", {"device_id": "dev-1", "name": "Sensor 1", "status": "active", "rssi": -65})
    
    serialized = registry.serialize()
    assert "dev-1" in serialized

    registry2 = OntologyRegistry()
    registry2.deserialize(serialized)
    assert registry2.get_object("Device", "dev-1")["rssi"] == -65

    engine = OntologyQueryEngine(registry2)
    devs = engine.search_objects("Device", {"status": "active"})
    assert len(devs) == 1
    assert devs[0]["device_id"] == "dev-1"
