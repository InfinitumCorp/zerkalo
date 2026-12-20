import unittest
from zerkalo.ontology.core import OntologyRegistry, ObjectType, LinkType, ActionType, SchemaValidationError
from zerkalo.ontology.domain import seed_zerkalo_ontology, OntologyQueryEngine

class TestOntology(unittest.TestCase):
    def setUp(self):
        self.registry = seed_zerkalo_ontology()
        self.engine = OntologyQueryEngine(self.registry)

    def test_object_registration_and_validation(self):
        dev = {"device_id": "d1", "name": "Sensor 1", "rssi": -50}
        self.registry.put_object("Device", dev)
        self.assertEqual(self.registry.get_object("Device", "d1")["name"], "Sensor 1")
        
        with self.assertRaises(SchemaValidationError):
            self.registry.put_object("Device", {"device_id": "d2", "rssi": "invalid"})

    def test_links_and_traversal(self):
        self.registry.put_object("Device", {"device_id": "d1", "name": "D1", "rssi": -50})
        self.registry.put_object("MetricStream", {"stream_id": "s1", "metric_name": "temp", "value": 25.5, "timestamp": 12345})
        self.registry.put_link("DeviceStreams", "d1", "s1")
        
        streams = self.engine.traverse_links("Device", "d1", "DeviceStreams")
        self.assertEqual(len(streams), 1)
        self.assertEqual(streams[0]["stream_id"], "s1")

    def test_actions_and_policy(self):
        self.registry.put_object("Device", {"device_id": "d1", "name": "D1", "rssi": -50})
        # Test admin access
        res = self.registry.execute_action("ResetDevice", {"device_id": "d1"}, {"role": "admin"})
        self.assertEqual(res["status"], "success")
        self.assertEqual(self.registry.get_object("Device", "d1")["status"], "reset")
        
        # Test unauthorized
        with self.assertRaises(Exception): # Should be PolicyViolationError
            self.registry.execute_action("ResetDevice", {"device_id": "d1"}, {"role": "guest"})

    def test_metrics(self):
        self.registry.put_object("Device", {"device_id": "d1", "name": "D1", "rssi": -50})
        self.registry.put_object("Device", {"device_id": "d2", "name": "D2", "rssi": -70})
        avg = self.engine.aggregate_metric("AverageSignalStrength")
        self.assertEqual(avg, -60.0)

    def test_lineage(self):
        impact = self.registry.lineage.impact_analysis("Device")
        self.assertIn("MetricStream", impact)
        self.assertIn("AlertRule", impact)

if __name__ == "__main__":
    unittest.main()
