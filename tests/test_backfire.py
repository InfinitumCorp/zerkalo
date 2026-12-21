import pytest
import math
from zerkalo.backfire import detect_backfire

def test_detect_backfire_basic():
    timeline = [
        {"round": 1, "segments": {"A": 0.5, "B": 0.5}},
        {"round": 2, "segments": {"A": 0.4, "B": 0.55}, "message": "Test message"}
    ]
    events = detect_backfire(timeline, threshold=-0.05)
    assert len(events) == 1
    assert events[0]["segment"] == "A"
    assert math.isclose(events[0]["delta"], -0.1)
    assert events[0]["message"] == "Test message"

def test_detect_backfire_no_effect():
    timeline = [
        {"round": 1, "segments": {"A": 0.5}},
        {"round": 2, "segments": {"A": 0.48}}
    ]
    events = detect_backfire(timeline, threshold=-0.05)
    assert len(events) == 0
