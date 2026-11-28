from __future__ import annotations

import numpy as np
import pytest

from aorta_pipeline.washout import CycleClock, Plane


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
