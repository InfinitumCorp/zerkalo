import pytest
from zerkalo.echo import EchoRegistry, EchoState

def test_echo_registry_lifecycle():
    registry = EchoRegistry()
    state = EchoState(
        round_id=1,
        message_id="msg_001",
        payload="test message",
        integrity_hash="abc123"
    )
    
    registry.record(state)
    
    retrieved = registry.get_state(1)
    assert retrieved is not None
    assert retrieved.message_id == "msg_001"
    assert registry.verify_integrity(1, "abc123") is True
    assert registry.verify_integrity(1, "wrong") is False
    assert registry.get_state(99) is None

def test_echo_state_validation():
    with pytest.raises(Exception):
        # Missing required fields
        EchoState(round_id=1)
