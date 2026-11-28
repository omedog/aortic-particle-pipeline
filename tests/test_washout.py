from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aorta_pipeline.cli import build_parser, main
from aorta_pipeline.geometry import ProjectedROI
from aorta_pipeline.washout import (
    CycleClock,
    Plane,
    assign_particle_age,
    build_residence_episodes,
    detect_crossings,
    detect_roi_crossings,
    read_washout_trajectories,
    summarize_regional_age,
    summarize_residence,
)
from aorta_pipeline.washout_integration import run_washout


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


def test_detect_crossings_handles_multiple_crossings():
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
    assert events.iloc[0]["time"] == pytest.approx(2.0)
    assert events.iloc[0]["x"] == pytest.approx(0.0)
    assert events.iloc[0]["direction"] == "entry"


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


def _event_table(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if "trajid" not in frame:
        frame["trajid"] = pd.Series(dtype="int64")
    if "time" not in frame:
        frame["time"] = pd.Series(dtype="float64")
    defaults = {
        "boundary_id": "roi",
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "u": np.nan,
        "v": np.nan,
        "cycle": 0,
        "phase": 0.0,
        "source_type": "measured",
        "track_last_time": 10.0,
        "exact_plane": False,
    }
    for name, value in defaults.items():
        if name not in frame:
            frame[name] = value
    return frame


def test_build_residence_episodes_pairs_first_exit_and_reentry():
    clock = CycleClock(period_frames=2.0)
    entries = _event_table(
        [
            {"trajid": 1, "time": 1.0},
            {"trajid": 2, "time": 2.0, "track_last_time": 5.0},
            {"trajid": 3, "time": 0.0},
            {"trajid": 3, "time": 3.0},
        ]
    )
    exits = _event_table(
        [
            {"trajid": 1, "time": 4.0},
            {"trajid": 3, "time": 1.0},
            {"trajid": 3, "time": 6.0},
        ]
    )

    episodes = build_residence_episodes(entries, exits, clock)

    assert episodes["trajid"].tolist() == [1, 2, 3, 3]
    assert episodes["censored"].tolist() == [False, True, False, False]
    np.testing.assert_allclose(episodes["rt_frames"], [3.0, np.nan, 1.0, 3.0], equal_nan=True)
    np.testing.assert_allclose(episodes["rt_over_t"], [1.5, np.nan, 0.5, 1.5], equal_nan=True)
    np.testing.assert_allclose(episodes["follow_up_over_t"], [1.5, 1.5, 0.5, 1.5])
    assert episodes.iloc[1]["censor_reason"] == "track_end"


def test_build_residence_episodes_applies_observation_end():
    clock = CycleClock(period_frames=2.0)
    entries = _event_table([{"trajid": 1, "time": 1.0, "track_last_time": 10.0}])
    exits = _event_table([{"trajid": 1, "time": 8.0}])

    episodes = build_residence_episodes(entries, exits, clock, observation_end=3.0)

    assert bool(episodes.iloc[0]["censored"])
    assert episodes.iloc[0]["censor_reason"] == "observation_end"
    assert episodes.iloc[0]["follow_up_frames"] == pytest.approx(2.0)
    assert np.isnan(episodes.iloc[0]["rt_over_t"])


def test_summarize_residence_phase_only_counts_and_kaplan_meier():
    clock = CycleClock(period_frames=1.0)
    entries = _event_table(
        [
            {"trajid": 1, "time": 0.1, "phase": 0.1},
            {"trajid": 2, "time": 0.1, "phase": 0.1, "track_last_time": 1.0},
            {"trajid": 3, "time": 0.1, "phase": 0.1},
            {"trajid": 4, "time": 0.6, "phase": 0.6},
        ]
    )
    exits = _event_table(
        [
            {"trajid": 1, "time": 1.1},
            {"trajid": 3, "time": 3.1},
            {"trajid": 4, "time": 4.6},
        ]
    )
    episodes = build_residence_episodes(entries, exits, clock)

    summary = summarize_residence(episodes, u_bins=None, phase_bins=np.array([0.0, 0.5, 1.0]))

    assert summary["n_entries"].tolist() == [3, 1]
    assert summary["n_completed"].tolist() == [2, 1]
    assert summary["n_censored"].tolist() == [1, 0]
    assert summary.iloc[0]["completed_median_over_t"] == pytest.approx(2.0)
    assert summary.iloc[0]["km_median_over_t"] == pytest.approx(1.0)
    assert summary.iloc[1]["km_median_over_t"] == pytest.approx(4.0)


def test_summarize_residence_groups_by_inlet_and_phase_bins():
    clock = CycleClock(period_frames=1.0)
    entries = _event_table(
        [
            {"trajid": 1, "time": 0.1, "phase": 0.1, "u": -0.5},
            {"trajid": 2, "time": 0.1, "phase": 0.1, "u": 0.5},
            {"trajid": 3, "time": 0.6, "phase": 0.6, "u": -0.5},
        ]
    )
    exits = _event_table(
        [
            {"trajid": 1, "time": 1.1},
            {"trajid": 2, "time": 2.1},
            {"trajid": 3, "time": 3.6},
        ]
    )
    episodes = build_residence_episodes(entries, exits, clock)

    summary = summarize_residence(
        episodes,
        u_bins=np.array([-1.0, 0.0, 1.0]),
        phase_bins=np.array([0.0, 0.5, 1.0]),
    )

    assert summary["n_entries"].tolist() == [1, 1, 1]
    assert summary["u_bin"].tolist() == [0, 0, 1]
    assert summary["phase_bin"].tolist() == [0, 1, 0]


def test_assign_particle_age_exact_left_censored_and_outside():
    clock = CycleClock(period_frames=2.0)
    trajid = np.array([1, 1, 1, 2, 2, 2])
    time = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    entries = _event_table([{"trajid": 1, "time": 1.5}, {"trajid": 2, "time": 0.0}])
    inside = np.array([True, True, True, True, False, True])

    samples = assign_particle_age(trajid, time, entries, clock, inside=inside)

    np.testing.assert_allclose(samples["age_over_t"], [np.nan, np.nan, 0.25, 0.0, np.nan, 1.0], equal_nan=True)
    assert samples["left_censored"].tolist() == [True, True, False, False, False, False]
    assert samples["inside"].tolist() == [True, True, True, True, False, True]
    np.testing.assert_allclose(samples["entry_time_used"], [np.nan, np.nan, 1.5, 0.0, np.nan, 0.0], equal_nan=True)


def test_assign_particle_age_resets_on_reentry_and_tracks_cycle_phase():
    clock = CycleClock(period_frames=2.0, phase_zero_frame=0.0)
    trajid = np.ones(4, dtype=int)
    time = np.array([0.0, 2.0, 3.0, 4.0])
    entries = _event_table([{"trajid": 1, "time": 1.0}, {"trajid": 1, "time": 3.0}])

    samples = assign_particle_age(trajid, time, entries, clock)

    np.testing.assert_allclose(samples["age_over_t"], [np.nan, 0.5, 0.0, 0.5], equal_nan=True)
    np.testing.assert_array_equal(samples["cycle"], [0, 1, 1, 2])
    np.testing.assert_allclose(samples["phase"], [0.0, 0.0, 0.5, 0.0])


def test_summarize_regional_age_counts_and_exact_statistics():
    clock = CycleClock(period_frames=10.0)
    trajid = np.array([1, 1, 2, 2, 3, 3])
    time = np.arange(6.0)
    entries = _event_table([{"trajid": 1, "time": 0.0}, {"trajid": 2, "time": 1.0}])
    samples = assign_particle_age(trajid, time, entries, clock)
    samples["region"] = ["a", "a", "a", "b", "b", "b"]

    summary = summarize_regional_age(samples, "region", n_phase_bins=1, chunk_size=1)
    unchunked = summarize_regional_age(samples, "region", n_phase_bins=1)
    pd.testing.assert_frame_equal(summary, unchunked)

    assert summary["region"].tolist() == ["a", "b"]
    assert summary["n_samples"].tolist() == [3, 3]
    assert summary["n_particles"].tolist() == [2, 2]
    assert summary["n_left_censored"].tolist() == [0, 2]
    assert summary["n_valid_age"].tolist() == [3, 1]
    np.testing.assert_allclose(summary["age_mean"], [0.2 / 3.0, 0.2])


def test_summarize_regional_age_merges_missing_labels_across_chunks():
    clock = CycleClock(period_frames=10.0)
    samples = assign_particle_age(
        np.array([1, 1, 2, 2]),
        np.array([0.0, 1.0, 0.0, 1.0]),
        _event_table([]),
        clock,
    )
    labels = np.array([np.nan, None, pd.NA, np.nan], dtype=object)

    summary = summarize_regional_age(samples, labels, n_phase_bins=1, chunk_size=1)

    assert len(summary) == 1
    assert summary.iloc[0]["n_samples"] == 4
    assert summary.iloc[0]["n_particles"] == 2
    assert summary.iloc[0]["n_left_censored"] == 4


def test_summarize_regional_age_accepts_array_labels():
    clock = CycleClock(period_frames=1.0)
    samples = assign_particle_age(
        np.array([1, 1]),
        np.array([0.0, 1.0]),
        _event_table([{"trajid": 1, "time": 0.0}]),
        clock,
    )

    summary = summarize_regional_age(samples, np.array(["left", "right"]), n_phase_bins=1)

    assert summary["region"].tolist() == ["left", "right"]
    assert summary["n_valid_age"].tolist() == [1, 1]


def _box_roi() -> ProjectedROI:
    polygon = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    return ProjectedROI(xy_polygon=polygon, xz_polygon=polygon, yz_polygon=polygon)


def test_read_washout_trajectories_rejects_missing_explicit_group(tmp_path):
    import zarr

    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    root.create_array("trajid", data=np.array([1, 1], dtype=np.int64))
    root.create_array("time", data=np.array([1, 2], dtype=np.int64))
    root.create_array("pos", data=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]))

    with pytest.raises(ValueError, match="filtered_trajectories"):
        read_washout_trajectories(tmp_path / "run.zarr", group="filtered_trajectories")


def test_read_washout_trajectories_rejects_linkage_substitution(tmp_path):
    import zarr

    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    for name in ("trajectories", "filtered_trajectories"):
        group = root.create_group(name)
        group.create_array("trajid", data=np.array([1, 1], dtype=np.int64))
        group.create_array("time", data=np.array([1, 2], dtype=np.int64))
        group.create_array("pos", data=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]))
    root.create_group("linkage").create_group("ptv_is")

    with pytest.raises(ValueError, match="linkage"):
        read_washout_trajectories(tmp_path / "run.zarr", group="filtered_trajectories")


def test_read_washout_trajectories_preserves_table_source_type(tmp_path):
    path = tmp_path / "tracks.parquet"
    pd.DataFrame(
        {
            "trajid": [1, 1],
            "time": [1, 2],
            "x": [0.0, 0.1],
            "y": 0.0,
            "z": 0.0,
            "source_type": ["measured", "virtual_lagrangian"],
        }
    ).to_parquet(path, index=False)

    table, info = read_washout_trajectories(path)

    assert table["source_type"].tolist() == ["measured", "virtual_lagrangian"]
    assert info["reader"] == "aorta_pipeline.io.read_trajectories"


def test_read_washout_trajectories_uses_flowtracks_zarr_reader(tmp_path):
    import zarr

    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    group = root.create_group("trajectories")
    group.create_array("trajid", data=np.array([2, 2, 1, 1], dtype=np.int64))
    group.create_array("time", data=np.array([2, 3, 1, 2], dtype=np.int64))
    group.create_array(
        "pos",
        data=np.array([[0.2, 0.0, 0.0], [0.3, 0.0, 0.0], [-0.2, 0.0, 0.0], [-0.1, 0.0, 0.0]]),
    )

    table, info = read_washout_trajectories(tmp_path / "run.zarr")

    assert table["trajid"].tolist() == [1, 1, 2, 2]
    assert table["time"].tolist() == [1, 2, 2, 3]
    assert info["reader"] == "flowtracks.io.read_zarr_arrays"
    assert info["requested_group"] == "trajectories"
    assert info["resolved_group"] == "trajectories"
    assert len(info["content_hash"]) == 64
    assert info["n_tracks"] == 2

    original_hash = info["content_hash"]
    group["pos"][0, 0] = 0.25
    _, changed_info = read_washout_trajectories(tmp_path / "run.zarr")
    assert changed_info["content_hash"] != original_hash


def test_run_washout_manifest_records_resolved_zarr_content(tmp_path):
    import zarr

    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    group = root.create_group("trajectories")
    group.create_array("trajid", data=np.array([1, 1], dtype=np.int64))
    group.create_array("time", data=np.array([1, 2], dtype=np.int64))
    group.create_array("pos", data=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]))
    roi_path = tmp_path / "roi.json"
    roi_path.write_text(
        json.dumps(
            {
                "xy_polygon": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                "xz_polygon": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                "yz_polygon": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            }
        ),
        encoding="utf-8",
    )
    config = {
        "geometry": {"roi": str(roi_path)},
        "washout": {
            "frame_rate": 10.0,
            "period_frames": 10.0,
            "phase_bins": 2,
            "age_grid": {"cell_size_m": 0.5, "max_cells": [10, 10, 10]},
        },
    }
    _, expected_info = read_washout_trajectories(tmp_path / "run.zarr")

    outputs = run_washout(tmp_path / "run.zarr", tmp_path / "run", config)
    manifest = json.loads(Path(outputs["manifest"]).read_text(encoding="utf-8"))

    assert manifest["input"]["resolved_group"] == "trajectories"
    assert manifest["input"]["resolved_source"].endswith("#trajectories")
    assert manifest["input"]["content_hash"] == expected_info["content_hash"]


def test_detect_roi_crossings_interpolates_and_flags_gaps():
    clock = CycleClock(period_frames=10.0, phase_zero_frame=0.0)
    table = pd.DataFrame(
        {
            "trajid": [1, 1, 1, 1, 2, 2],
            "time": [0.0, 1.0, 2.0, 3.0, 0.0, 5.0],
            "x": [-2.0, -0.5, 0.5, 2.0, -2.0, 0.5],
            "y": 0.0,
            "z": 0.0,
        }
    )

    result = detect_roi_crossings(table, _box_roi(), clock, maximum_gap_frames=2)
    events, inside = result.events, result.inside

    assert inside.tolist() == [False, True, True, False, False, True]
    assert events["direction"].tolist() == ["entry", "exit"]
    np.testing.assert_allclose(events["time"], [2.0 / 3.0, 7.0 / 3.0])
    np.testing.assert_allclose(events["x"], [-1.0, 1.0], atol=1e-5)
    assert events["gap_frames"].tolist() == [1.0, 1.0]
    assert events["gap_exceeds_limit"].tolist() == [False, False]
    assert events["boundary_id"].tolist() == ["roi", "roi"]
    assert events["u"].isna().all()
    assert len(result.gaps) == 1
    assert len(np.unique(result.continuity_group)) == 3


def test_roi_crossing_near_boundary_uses_float64_geometry():
    table = pd.DataFrame(
        {
            "trajid": [1, 1],
            "time": [0.0, 1.0],
            "x": [1.0 - 1e-7, 1.0 + 1e-7],
            "y": 0.0,
            "z": 0.0,
        }
    )

    result = detect_roi_crossings(table, _box_roi(), CycleClock(period_frames=10.0))

    assert result.inside.tolist() == [True, False]
    assert result.events["direction"].tolist() == ["exit"]
    assert result.events.iloc[0]["time"] == pytest.approx(0.5)
    assert result.events.iloc[0]["x"] == pytest.approx(1.0)


def test_concave_roi_detects_multiple_crossings_in_one_segment():
    polygon = np.array(
        [
            [-2.0, -1.0],
            [2.0, -1.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, -0.5],
            [-1.0, -0.5],
            [-1.0, 1.0],
            [-2.0, 1.0],
        ]
    )
    roi = ProjectedROI(xy_polygon=polygon, xz_polygon=None)
    table = pd.DataFrame(
        {
            "trajid": [1, 1],
            "time": [0.0, 1.0],
            "x": [-3.0, 3.0],
            "y": 0.0,
            "z": 0.0,
        }
    )

    result = detect_roi_crossings(table, roi, CycleClock(period_frames=10.0))

    assert result.events["direction"].tolist() == ["entry", "exit", "entry", "exit"]
    np.testing.assert_allclose(result.events["time"], [1.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0, 5.0 / 6.0])
    np.testing.assert_allclose(result.events["x"], [-2.0, -1.0, 1.0, 2.0], atol=1e-6)


def test_concave_vertex_tangency_does_not_create_exit_entry_pair():
    polygon = np.array(
        [
            [-2.0, -1.0],
            [2.0, -1.0],
            [2.0, 1.0],
            [0.2, 1.0],
            [0.0, 0.0],
            [-0.2, 1.0],
            [-2.0, 1.0],
        ]
    )
    roi = ProjectedROI(xy_polygon=polygon, xz_polygon=None)
    table = pd.DataFrame(
        {
            "trajid": [1, 1],
            "time": [0.0, 1.0],
            "x": [-1.0, 1.0],
            "y": 0.0,
            "z": 0.0,
        }
    )

    result = detect_roi_crossings(table, roi, CycleClock(period_frames=10.0))

    assert result.events.empty
    assert result.inside.tolist() == [True, True]


def test_long_inside_gap_breaks_episode_and_age_continuity():
    clock = CycleClock(period_frames=10.0)
    table = pd.DataFrame(
        {
            "trajid": [1, 1, 1, 1, 1],
            "time": [0.0, 1.0, 2.0, 100.0, 101.0],
            "x": [-2.0, -0.5, 0.5, 0.5, 2.0],
            "y": 0.0,
            "z": 0.0,
        }
    )
    result = detect_roi_crossings(table, _box_roi(), clock, maximum_gap_frames=2)

    assert len(result.gaps) == 1
    assert result.gaps.iloc[0]["gap_frames"] == 98.0
    assert result.events["direction"].tolist() == ["entry", "exit"]
    assert result.events["continuity_group"].tolist() == [0, 1]

    entries = result.events[result.events["direction"] == "entry"]
    exits = result.events[result.events["direction"] == "exit"]
    episodes = build_residence_episodes(entries, exits, clock)
    assert len(episodes) == 1
    assert bool(episodes.iloc[0]["censored"])
    assert episodes.iloc[0]["censor_reason"] == "observation_gap"
    assert episodes.iloc[0]["follow_up_frames"] == pytest.approx(4.0 / 3.0)

    samples = assign_particle_age(
        table["trajid"].to_numpy(),
        table["time"].to_numpy(float),
        entries,
        clock,
        inside=result.inside,
        continuity_group=result.continuity_group,
    )
    assert samples.loc[3, "left_censored"]
    assert np.isnan(samples.loc[3, "age_over_t"])


def test_residence_episodes_exclude_entries_after_observation_end():
    clock = CycleClock(period_frames=10.0)
    entries = _event_table([{"trajid": 1, "time": 1.0}, {"trajid": 2, "time": 20.0}])
    exits = _event_table([])

    episodes = build_residence_episodes(entries, exits, clock, observation_end=10.0)

    assert episodes["trajid"].tolist() == [1]
    assert bool(episodes.iloc[0]["censored"])


def test_regional_age_counts_all_particles_and_empty_schema():
    clock = CycleClock(period_frames=10.0)
    samples = assign_particle_age(
        np.array([1, 1, 2]),
        np.array([0.0, 1.0, 0.0]),
        _event_table([]),
        clock,
    )
    summary = summarize_regional_age(samples, np.array(["a", "a", "b"]), n_phase_bins=1)

    assert summary["n_particles"].tolist() == [1, 1]
    assert summary["n_valid_age"].tolist() == [0, 0]

    empty = summarize_regional_age(samples.iloc[:0], np.array([], dtype=str), n_phase_bins=1)
    assert empty.empty
    assert {"region", "cycle", "phase_bin", "n_samples", "n_particles", "age_mean"}.issubset(empty.columns)


def test_residence_summary_empty_schema():
    clock = CycleClock(period_frames=10.0)
    episodes = build_residence_episodes(_event_table([]), _event_table([]), clock)
    summary = summarize_residence(episodes, u_bins=None, phase_bins=np.array([0.0, 1.0]))

    assert summary.empty
    assert {"phase_bin", "n_entries", "n_completed", "n_censored", "km_median_over_t"}.issubset(summary.columns)


def test_washout_cli_stage_is_opt_in():
    args = build_parser().parse_args(["washout", "--input", "run.zarr", "--run-dir", "out"])

    assert args.stage == "washout"
    assert args.input.as_posix() == "run.zarr"
    assert args.run_dir.as_posix() == "out"


def test_washout_cli_requires_only_roi_and_all_skips_washout(tmp_path, monkeypatch):
    from aorta_pipeline import cli, washout_integration

    roi = tmp_path / "roi.json"
    roi.write_text("{}", encoding="utf-8")
    config = {"geometry": {"roi": str(roi)}}
    monkeypatch.setattr(cli, "load_settings", lambda _path=None: config)
    calls = []
    monkeypatch.setattr(washout_integration, "run_washout", lambda *args: calls.append(args) or {})

    assert cli.main(["washout", "--input", "tracks.parquet", "--run-dir", str(tmp_path / "run")]) == 0
    assert len(calls) == 1

    monkeypatch.setattr(cli, "require_files", lambda *_args: None)
    monkeypatch.setattr(cli, "run_filtration", lambda *_args: {"trajectories": tmp_path / "tracks.parquet"})
    monkeypatch.setattr(cli, "run_eulerian", lambda *_args: tmp_path / "eulerian.pvd")
    monkeypatch.setattr(cli, "run_extension", lambda *_args, **_kwargs: tmp_path / "points")
    monkeypatch.setattr(cli, "run_cohorts", lambda *_args: {})
    monkeypatch.setattr(cli, "run_validation", lambda *_args: tmp_path / "validation")
    assert cli.main(["all", "--input", "tracks.parquet", "--run-dir", str(tmp_path / "all")]) == 0
    assert len(calls) == 1


def test_run_washout_synthetic_outputs_and_manifest(tmp_path):
    roi_path = tmp_path / "roi.json"
    polygon = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    roi_path.write_text(
        json.dumps(
            {
                "point_rule": "all_points_inside",
                "combine_rule": "and",
                "xy_polygon": polygon,
                "xz_polygon": polygon,
                "yz_polygon": polygon,
            }
        ),
        encoding="utf-8",
    )
    trajectory_path = tmp_path / "tracks.parquet"
    pd.DataFrame(
        {
            "trajid": [1, 1, 1, 1, 2, 2, 2],
            "time": [0, 1, 2, 3, 0, 1, 2],
            "x": [-2.0, -0.5, 0.5, 2.0, 0.5, 1.5, 2.5],
            "y": 0.0,
            "z": 0.0,
            "source_type": ["measured", "measured", "measured", "measured", "measured", "virtual_lagrangian", "virtual_lagrangian"],
        }
    ).to_parquet(trajectory_path, index=False)
    config = {
        "geometry": {"roi": str(roi_path)},
        "washout": {
            "frame_rate": 10.0,
            "period_frames": 10.0,
            "phase_zero_frame": 0.0,
            "maximum_crossing_gap_frames": 2,
            "phase_bins": 2,
            "trajectory_group": "trajectories",
            "region_name": "measured_roi",
            "roi_edge_cell_size_m": 0.5,
            "age_grid": {"cell_size_m": 1.0, "max_cells": [10, 10, 10], "chunk_size": 2},
        },
    }

    outputs = run_washout(trajectory_path, tmp_path / "run", config)

    expected = {
        "boundary_events",
        "residence_episodes",
        "residence_by_phase",
        "particle_age",
        "regional_age_summary",
        "age_grid",
        "age_grid_series",
        "manifest",
    }
    assert expected.issubset(outputs)
    assert all(Path(path).exists() for path in outputs.values())

    import xarray as xr

    grid = xr.open_zarr(outputs["age_grid"])
    left_cell = grid.isel(x=0, y=1, z=1, phase=0)
    right_cell = grid.isel(x=1, y=1, z=1, phase=0)
    assert int(left_cell["n_samples"]) == 1
    assert int(left_cell["n_valid_age"]) == 1
    assert float(left_cell["age_mean_over_t"]) == pytest.approx(1.0 / 30.0)
    assert int(right_cell["n_samples"]) == 2
    assert int(right_cell["n_valid_age"]) == 1
    assert int(right_cell["n_left_censored"]) == 1
    assert float(right_cell["age_mean_over_t"]) == pytest.approx(2.0 / 15.0)
    assert float(right_cell["age_std_over_t"]) == pytest.approx(0.0)

    episodes = pd.read_parquet(outputs["residence_episodes"])
    assert len(episodes) == 1
    assert not bool(episodes.iloc[0]["censored"])
    assert episodes.iloc[0]["rt_over_t"] == pytest.approx(1.0 / 6.0)

    manifest = json.loads(Path(outputs["manifest"]).read_text(encoding="utf-8"))
    assert manifest["counts"]["n_tracks"] == 2
    assert manifest["counts"]["n_entries"] == 1
    assert manifest["counts"]["n_exits"] == 2
    assert manifest["counts"]["n_left_censored_tracks"] == 1
    assert manifest["counts"]["n_virtual_samples"] == 2
    assert manifest["geometry"]["boundary"] == "projected_roi"
    assert manifest["geometry"]["inlet_plane_available"] is False
    assert manifest["clock"]["period_frames"] == 10.0
    assert manifest["phase_qc"]["status"] == "ok"
    assert manifest["phase_qc"]["mismatch_count"] == 0
    assert len(manifest["analysis_config"]["sha256"]) == 64
    assert any("Observed coverage" in item for item in manifest["limitations"])

    config_path = tmp_path / "washout.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cli_run = tmp_path / "cli_run"
    assert main(
        [
            "washout",
            "--input",
            str(trajectory_path),
            "--run-dir",
            str(cli_run),
            "--config",
            str(config_path),
        ]
    ) == 0
    assert (cli_run / "results" / "washout" / "washout_manifest.json").exists()


def test_age_grid_chunking_accumulates_multiple_exact_ages():
    from aorta_pipeline.washout_integration import _build_age_grid

    table = pd.DataFrame({"x": [0.0, 0.0, 0.0], "y": 0.0, "z": 0.0})
    samples = pd.DataFrame(
        {
            "inside": [True, True, True],
            "left_censored": [False, False, False],
            "age_over_t": [0.1, 0.2, 0.3],
            "phase": [0.0, 0.0, 0.0],
        }
    )

    grid, info = _build_age_grid(
        table,
        samples,
        _box_roi(),
        n_phase_bins=2,
        grid_config={"cell_size_m": 1.0, "max_cells": [10, 10, 10], "chunk_size": 1},
    )
    cell = grid.isel(x=1, y=1, z=1, phase=0)

    assert info["n_grid_valid_age"] == 3
    assert int(cell["n_samples"]) == 3
    assert int(cell["n_valid_age"]) == 3
    assert float(cell["age_mean_over_t"]) == pytest.approx(0.2)
    assert float(cell["age_std_over_t"]) == pytest.approx(np.std([0.1, 0.2, 0.3]))


def test_run_washout_xy_only_roi_uses_trajectory_bounds(tmp_path):
    roi_path = tmp_path / "roi.json"
    roi_path.write_text(
        json.dumps(
            {
                "xy_polygon": [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]],
                "xz_polygon": None,
                "yz_polygon": None,
            }
        ),
        encoding="utf-8",
    )
    trajectory_path = tmp_path / "tracks.parquet"
    pd.DataFrame(
        {
            "trajid": [1, 1],
            "time": [1, 2],
            "x": [-0.05, 0.0],
            "y": [0.2, 0.3],
            "z": [-0.3, -0.2],
        }
    ).to_parquet(trajectory_path, index=False)
    config = {
        "geometry": {"roi": str(roi_path)},
        "washout": {
            "frame_rate": 10.0,
            "period_frames": 10.0,
            "phase_bins": 2,
            "age_grid": {"cell_size_m": 0.1, "max_cells": [10, 10, 10]},
        },
    }

    outputs = run_washout(trajectory_path, tmp_path / "run", config)
    manifest = json.loads(Path(outputs["manifest"]).read_text(encoding="utf-8"))

    assert manifest["age_grid"]["shape"] == [2, 2, 4, 2]
    assert manifest["geometry"]["bounds_source"] == ["roi_polygon", "roi_polygon", "trajectory_fallback"]
    assert manifest["counts"]["n_entries"] == 0
    residence = pd.read_csv(outputs["residence_by_phase"])
    assert residence.empty
    assert {"phase_bin", "n_entries", "n_completed", "n_censored"}.issubset(residence.columns)
