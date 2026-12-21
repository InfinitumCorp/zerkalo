import pytest
from pathlib import Path
from zerkalo.persistence import SnapshotManager

def test_snapshot_lifecycle(tmp_path: Path):
    manager = SnapshotManager(tmp_path)
    state = {
        "round": 5,
        "metrics": {"support": 0.6, "oppose": 0.4},
        "metadata": {"tags": ["test", "simulation"]}
    }
    
    # Save
    path = manager.save("checkpoint_001", state)
    assert path.exists()
    
    # Load
    loaded = manager.load("checkpoint_001")
    assert loaded["round"] == 5
    assert loaded["metrics"]["support"] == 0.6
    assert loaded["metadata"]["tags"] == ["test", "simulation"]

def test_snapshot_scrubbing(tmp_path: Path):
    manager = SnapshotManager(tmp_path)
    # Include a surrogate character that would normally break JSON
    state = {"data": "bad\ud800char"}
    
    manager.save("scrub_test", state)
    loaded = manager.load("scrub_test")
    
    # The scrub function replaces \ud800 with \ufffd
    assert loaded["data"] == "bad\ufffdchar"

def test_missing_snapshot(tmp_path: Path):
    manager = SnapshotManager(tmp_path)
    with pytest.raises(FileNotFoundError):
        manager.load("nonexistent")
