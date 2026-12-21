"""Tests for the trajectory module."""

import pytest

from zerkalo.trajectory import Trajectory


def test_trajectory_calculations():
    timeline = [
        {"round": 0, "support": 0.50},
        {"round": 1, "support": 0.55},
        {"round": 2, "support": 0.65},
        {"round": 3, "support": 0.60},
    ]

    traj = Trajectory(timeline)

    velocities = traj.calculate_velocity()
    assert velocities == pytest.approx([0.05, 0.10, -0.05])

    accelerations = traj.calculate_acceleration()
    assert accelerations == pytest.approx([0.05, -0.15])

    summary = traj.get_summary()
    assert summary["avg_velocity"] == pytest.approx((0.05 + 0.10 - 0.05) / 3)
    assert summary["avg_acceleration"] == pytest.approx((0.05 - 0.15) / 2)
    assert summary["final_momentum"] == pytest.approx(-0.05)


def test_empty_timeline():
    traj = Trajectory([])
    assert traj.calculate_velocity() == []
    assert traj.calculate_acceleration() == []
    assert traj.get_summary()["avg_velocity"] == 0.0
    assert traj.get_summary()["final_momentum"] == 0.0
    assert traj.momentum_label() == "flat"


def test_single_round():
    traj = Trajectory([{"round": 0, "support": 0.5}])
    assert traj.calculate_velocity() == []
    assert traj.calculate_acceleration() == []
    assert traj.momentum_label() == "flat"


def test_momentum_labels():
    rising = Trajectory([
        {"round": 0, "support": 0.40},
        {"round": 1, "support": 0.50},
    ])
    assert rising.momentum_label() == "rising"

    falling = Trajectory([
        {"round": 0, "support": 0.60},
        {"round": 1, "support": 0.50},
    ])
    assert falling.momentum_label() == "falling"

    flat = Trajectory([
        {"round": 0, "support": 0.50},
        {"round": 1, "support": 0.50},
    ])
    assert flat.momentum_label() == "flat"


def test_inflection_points():
    # Velocity: +0.10, +0.05, -0.05, -0.10
    # Acceleration: -0.05, -0.10, -0.05  -> no sign change
    timeline = [
        {"round": 0, "support": 0.30},
        {"round": 1, "support": 0.40},
        {"round": 2, "support": 0.45},
        {"round": 3, "support": 0.40},
        {"round": 4, "support": 0.30},
    ]
    traj = Trajectory(timeline)
    assert traj.inflection_points() == []

    # Velocity: +0.10, -0.05, +0.10
    # Acceleration: -0.15, +0.15 -> sign change at acceleration index 1 -> round 2
    reversal = [
        {"round": 0, "support": 0.30},
        {"round": 1, "support": 0.40},
        {"round": 2, "support": 0.35},
        {"round": 3, "support": 0.45},
    ]
    traj2 = Trajectory(reversal)
    assert traj2.inflection_points() == [2]
