from __future__ import annotations

import numpy as np
import pytest

from aorta_pipeline.washout import CycleClock, Plane, detect_crossings


def test_cycle_clock_scalar_and_array_phase():
    clock = CycleClock(period_frames=10.0, phase_zero_frame=1.0, frame_rate=5_000.0)

    assert clock.phase(1.0) == pytest.approx(0.0)
    assert clock.phase(6.0) == pytest.approx(0.5)
    assert clock.phase(11.0) == pytest.approx(0.0)
    np.testing.assert_allclose(clock.phase(np.array([1.0, 3.5, 12.0])), [0.0, 0.25, 0.1])


def test_cycle_clock_cycle_index_and_normalization():
    clock = CycleClock(period_frames=10.0, phase_zero_frame=1.0)

    np.testing.assert_array_equal(clock.cycle_index(np.array([0.0, 1.0, 10.0, 11.0])), [-1, 0, 0, 1])
    assert clock.normalize(25.0) == pytest.approx(2.5)
    np.testing.assert_allclose(clock.normalize(np.array([0.0, 5.0, 20.0])), [0.0, 0.5, 2.0])


@pytest.mark.parametrize(
    ("period", "origin", "frame_rate"),
    [
        (0.0, 0.0, None),
        (-1.0, 0.0, None),
        (np.nan, 0.0, None),
        (np.inf, 0.0, None),
        (10.0, np.nan, None),
        (10.0, 0.0, 0.0),
        (10.0, 0.0, -1.0),
    ],
)
def test_cycle_clock_rejects_invalid_configuration(period, origin, frame_rate):
    with pytest.raises(ValueError):
        CycleClock(period_frames=period, phase_zero_frame=origin, frame_rate=frame_rate)


def test_plane_builds_orthonormal_basis_and_projects_points():
    plane = Plane(name="inlet", center=np.array([1.0, 2.0, 3.0]), normal=np.array([2.0, 0.0, 0.0]))

    np.testing.assert_allclose(plane.normal, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(plane.e1 @ plane.normal, 0.0, atol=1e-12)
    np.testing.assert_allclose(plane.e2 @ plane.normal, 0.0, atol=1e-12)
    np.testing.assert_allclose(plane.e1 @ plane.e2, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(plane.e1), 1.0)
    np.testing.assert_allclose(np.linalg.norm(plane.e2), 1.0)

    points = np.array([[2.0, 2.0, 3.0], [1.0, 2.0, 4.0], [0.0, 2.0, 3.0]])
    np.testing.assert_allclose(plane.signed_distance(points), [1.0, 0.0, -1.0])
    u, v = plane.project(points)
    assert u.shape == v.shape == (3,)
    assert np.isfinite(u).all()
    assert np.isfinite(v).all()


def test_plane_rejects_zero_or_nonorthogonal_basis():
    with pytest.raises(ValueError):
        Plane(name="bad", center=np.zeros(3), normal=np.zeros(3))

    with pytest.raises(ValueError):
        Plane(
            name="bad",
            center=np.zeros(3),
            normal=np.array([1.0, 0.0, 0.0]),
            e1=np.array([1.0, 0.0, 0.0]),
        )


def test_detect_crossings_interpolates_entry_and_exit():
    plane = Plane(name="valve", center=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
    clock = CycleClock(period_frames=10.0, phase_zero_frame=0.0)
    trajid = np.array([1, 1, 1, 2, 2, 2])
    time = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    pos = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
        ]
    )

    events = detect_crossings(trajid, time, pos, plane, clock=clock)

    assert events["direction"].tolist() == ["entry", "exit"]
    np.testing.assert_allclose(events["time"], [0.5, 0.5])
    np.testing.assert_allclose(events["x"], [0.0, 0.0])
    np.testing.assert_allclose(events["phase"], [0.05, 0.05])
    np.testing.assert_array_equal(events["cycle"], [0, 0])
    assert events["boundary_id"].tolist() == ["valve", "valve"]


def test_detect_crossings_handles_multiple_crossings_and_exact_plane_hit():
    plane = Plane(name="boundary", center=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
    trajid = np.ones(4, dtype=int)
    time = np.arange(4.0)
    pos = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    events = detect_crossings(trajid, time, pos, plane)

    assert events["direction"].tolist() == ["entry", "exit", "entry"]
    np.testing.assert_allclose(events["time"], [0.5, 1.5, 2.5])


def test_detect_crossings_ignores_tangency_and_track_boundaries():
    plane = Plane(name="boundary", center=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
    trajid = np.array([1, 1, 1, 2, 2])
    time = np.array([0.0, 1.0, 2.0, 0.0, 1.0])
    pos = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ]
    )

    events = detect_crossings(trajid, time, pos, plane)

    assert events.empty
    assert {"trajid", "direction", "time", "x", "y", "z"}.issubset(events.columns)


def test_detect_crossings_zero_run_counted_once_and_flagged():
    plane = Plane(name="boundary", center=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
    trajid = np.ones(4, dtype=int)
    time = np.arange(4.0)
    pos = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    events = detect_crossings(trajid, time, pos, plane)

    assert len(events) == 1
    assert events.iloc[0]["direction"] == "entry"
    assert bool(events.iloc[0]["exact_plane"])
    assert 1.0 <= events.iloc[0]["time"] <= 2.0


def test_detect_crossings_preserves_source_provenance_and_last_time():
    plane = Plane(name="boundary", center=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
    trajid = np.array([1, 1, 1])
    time = np.array([0.0, 1.0, 2.0])
    pos = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

    events = detect_crossings(
        trajid,
        time,
        pos,
        plane,
        source_type=np.array(["measured", "virtual_lagrangian", "virtual_lagrangian"]),
    )

    assert events.iloc[0]["source_type"] == "mixed"
    assert events.iloc[0]["track_last_time"] == 2.0


@pytest.mark.parametrize(
    ("trajid", "time", "pos"),
    [
        (np.array([1, 1]), np.array([0.0, 0.0]), np.zeros((2, 3))),
        (np.array([1, 1]), np.array([1.0, 0.0]), np.zeros((2, 3))),
        (np.array([1, 2, 1]), np.array([0.0, 0.0, 1.0]), np.zeros((3, 3))),
        (np.array([1, 1]), np.array([0.0, 1.0]), np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])),
    ],
)
def test_detect_crossings_rejects_invalid_trajectory_tables(trajid, time, pos):
    plane = Plane(name="boundary", center=np.zeros(3), normal=np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        detect_crossings(trajid, time, pos, plane)
