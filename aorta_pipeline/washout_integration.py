"""Opt-in ROI-based integration for cardiac-normalized washout analysis."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .geometry import ProjectedROI
from .io import file_sha256
from .washout import (
    CycleClock,
    assign_particle_age,
    build_residence_episodes,
    detect_roi_crossings,
    read_washout_trajectories,
    summarize_regional_age,
    summarize_residence,
)


def _roi_bounds(
    roi: ProjectedROI,
    fallback_lower: np.ndarray | None = None,
    fallback_upper: np.ndarray | None = None,
    padding: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    projections = (
        (roi.xy_polygon, (0, 1)),
        (roi.xz_polygon, (0, 2)),
        (roi.yz_polygon, (1, 2)),
    )
    for polygon, axes in projections:
        if polygon is None:
            continue
        for column, axis in enumerate(axes):
            lower[axis] = min(lower[axis], float(np.min(polygon[:, column])))
            upper[axis] = max(upper[axis], float(np.max(polygon[:, column])))
    sources = []
    for axis in range(3):
        if np.isfinite(lower[axis]) and np.isfinite(upper[axis]):
            sources.append("roi_polygon")
            continue
        if fallback_lower is None or fallback_upper is None:
            raise ValueError(f"ROI does not constrain axis {axis} and no trajectory bounds were supplied")
        lower[axis] = float(fallback_lower[axis]) - padding
        upper[axis] = float(fallback_upper[axis]) + padding
        sources.append("trajectory_fallback")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower):
        raise ValueError("ROI and trajectory bounds do not define finite 3D bounds")
    return lower, upper, sources


def _write_particle_age(path: Path, samples: pd.DataFrame, table: pd.DataFrame, clock: CycleClock) -> None:
    import zarr

    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="w")
    chunk = max(1, min(500_000, len(samples)))
    arrays = {
        "trajid": samples["trajid"].to_numpy(np.int64),
        "time": samples["time"].to_numpy(float),
        "x": table["x"].to_numpy(float),
        "y": table["y"].to_numpy(float),
        "z": table["z"].to_numpy(float),
        "entry_time_used": samples["entry_time_used"].to_numpy(float),
        "age_over_t": samples["age_over_t"].to_numpy(float),
        "left_censored": samples["left_censored"].to_numpy(bool),
        "inside": samples["inside"].to_numpy(bool),
        "cycle": samples["cycle"].to_numpy(np.int64),
        "phase": samples["phase"].to_numpy(float),
    }
    for name, values in arrays.items():
        chunks = (chunk,)
        if hasattr(root, "create_array"):
            root.create_array(name, data=values, chunks=chunks)
        else:  # Zarr v2 compatibility
            root.create_dataset(name, data=values, chunks=chunks)
    root.attrs.update(
        {
            "period_frames": clock.period_frames,
            "phase_zero_frame": clock.phase_zero_frame,
            "frame_rate": clock.frame_rate,
            "age_definition": "time since most recent observed domain entry",
        }
    )


def _build_age_grid(
    table: pd.DataFrame,
    samples: pd.DataFrame,
    roi: ProjectedROI,
    n_phase_bins: int,
    grid_config: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    import xarray as xr

    cell_size = float(grid_config.get("cell_size_m", 0.002))
    max_cells = np.asarray(grid_config.get("max_cells", [80, 80, 60]), dtype=int)
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("washout.age_grid.cell_size_m must be finite and positive")
    if max_cells.shape != (3,) or np.any(max_cells < 1):
        raise ValueError("washout.age_grid.max_cells must contain three positive integers")

    fallback_lower = np.asarray([table[axis].min() for axis in "xyz"], dtype=float)
    fallback_upper = np.asarray([table[axis].max() for axis in "xyz"], dtype=float)
    lower, upper, bounds_source = _roi_bounds(
        roi,
        fallback_lower=fallback_lower,
        fallback_upper=fallback_upper,
        padding=cell_size,
    )
    shape = np.maximum(1, np.ceil((upper - lower) / cell_size).astype(int))
    if np.any(shape > max_cells):
        raise ValueError(
            f"ROI age grid shape {tuple(shape)} exceeds max_cells {tuple(max_cells)}; "
            "increase cell_size_m or max_cells"
        )
    axes = [lower[axis] + (np.arange(shape[axis]) + 0.5) * cell_size for axis in range(3)]
    chunk_size = int(grid_config.get("chunk_size", 500_000))
    if chunk_size < 1:
        raise ValueError("washout.age_grid.chunk_size must be positive")

    nx, ny, nz = (int(value) for value in shape)
    size = nx * ny * nz * n_phase_bins
    count = np.zeros(size, dtype=np.int64)
    left_count = np.zeros(size, dtype=np.int64)
    exact_count = np.zeros(size, dtype=np.int64)
    age_sum = np.zeros(size, dtype=float)
    age_sumsq = np.zeros(size, dtype=float)
    for start in range(0, len(table), chunk_size):
        stop = min(start + chunk_size, len(table))
        block = table.iloc[start:stop]
        sample_block = samples.iloc[start:stop]
        positions = np.empty((len(block), 3), dtype=float)
        for column, axis in enumerate("xyz"):
            positions[:, column] = block[axis].to_numpy(float)
        indices = np.floor((positions - lower) / cell_size).astype(np.int32)
        inside = sample_block["inside"].to_numpy(bool)
        in_grid = np.all((indices >= 0) & (indices < shape), axis=1)
        phase = sample_block["phase"].to_numpy(float)
        valid = inside & in_grid & np.isfinite(phase)
        phase_bin = np.floor(phase * n_phase_bins)
        valid &= (phase_bin >= 0) & (phase_bin < n_phase_bins)
        selected = np.flatnonzero(valid)
        if len(selected) == 0:
            continue
        flat = ((indices[selected, 0] * ny + indices[selected, 1]) * nz + indices[selected, 2]) * n_phase_bins
        flat = flat + phase_bin[selected].astype(np.int64)
        left = sample_block["left_censored"].to_numpy(bool)[selected]
        age = sample_block["age_over_t"].to_numpy(float)[selected]
        exact = ~left & np.isfinite(age)
        count += np.bincount(flat, minlength=size)
        left_count += np.bincount(flat[left], minlength=size)
        exact_flat = flat[exact]
        exact_count += np.bincount(exact_flat, minlength=size)
        age_sum += np.bincount(exact_flat, weights=age[exact], minlength=size)
        age_sumsq += np.bincount(exact_flat, weights=age[exact] ** 2, minlength=size)
    mean = np.divide(age_sum, exact_count, out=np.full(size, np.nan), where=exact_count > 0)
    variance = np.divide(age_sumsq, exact_count, out=np.full(size, np.nan), where=exact_count > 0) - mean**2
    std = np.sqrt(np.maximum(variance, 0.0))

    dims = (nx, ny, nz, n_phase_bins)
    dataset = xr.Dataset(
        data_vars={
            "n_samples": (("x", "y", "z", "phase"), count.reshape(dims)),
            "n_valid_age": (("x", "y", "z", "phase"), exact_count.reshape(dims)),
            "n_left_censored": (("x", "y", "z", "phase"), left_count.reshape(dims)),
            "age_mean_over_t": (("x", "y", "z", "phase"), mean.reshape(dims)),
            "age_std_over_t": (("x", "y", "z", "phase"), std.reshape(dims)),
        },
        coords={
            "x": axes[0],
            "y": axes[1],
            "z": axes[2],
            "phase": np.arange(n_phase_bins, dtype=np.int64),
        },
        attrs={
            "period_frames": None,
            "age_definition": "time since most recent observed domain entry",
            "cell_size_m": cell_size,
        },
    )
    info = {
        "shape": [nx, ny, nz, n_phase_bins],
        "cell_size_m": cell_size,
        "lower_m": lower.tolist(),
        "upper_m": upper.tolist(),
        "bounds_source": bounds_source,
        "n_grid_samples": int(count.sum()),
        "n_grid_valid_age": int(exact_count.sum()),
    }
    return dataset, info


def _phase_crosscheck(table: pd.DataFrame, clock: CycleClock) -> dict[str, Any]:
    from flowtracks.phasing import phase_of_frame

    frames = np.unique(table["time"].to_numpy(float))
    integer_frames = np.isclose(frames, np.round(frames), rtol=0.0, atol=1e-9)
    integer_period = np.isclose(clock.period_frames, round(clock.period_frames), rtol=0.0, atol=1e-9)
    integer_origin = np.isclose(clock.phase_zero_frame, round(clock.phase_zero_frame), rtol=0.0, atol=1e-9)
    if not integer_frames.all() or not integer_period or not integer_origin:
        return {
            "status": "skipped_non_integer_clock",
            "helper": "flowtracks.phasing.phase_of_frame",
            "mismatch_count": None,
            "max_circular_error": None,
        }
    expected = np.asarray(
        [phase_of_frame(int(frame), round(clock.period_frames), round(clock.phase_zero_frame)) for frame in frames]
    )
    actual = np.asarray(clock.phase(frames), dtype=float)
    circular_error = np.abs((expected - actual + 0.5) % 1.0 - 0.5)
    mismatches = circular_error > 1e-9
    return {
        "status": "ok" if not mismatches.any() else "mismatch",
        "helper": "flowtracks.phasing.phase_of_frame",
        "n_frames_checked": len(frames),
        "mismatch_count": int(mismatches.sum()),
        "max_circular_error": float(circular_error.max()) if len(circular_error) else 0.0,
    }


def _source_identity(path: Path, input_info: dict[str, Any]) -> dict[str, Any]:
    identity = dict(input_info)
    if path.suffix.lower() != ".zarr" and not (path.is_dir() and (path / "zarr.json").exists()):
        identity["sha256"] = file_sha256(path)
        return identity
    import zarr
    from flowtracks.provenance import read_runs

    root = zarr.open_group(str(path), mode="r")
    if "meta" in root:
        attrs = dict(root["meta"].attrs)
        if "source_hash" in attrs:
            identity["source_hash"] = attrs["source_hash"]
        identity["schema_version"] = attrs.get("schema_version")
        identity["raw_units"] = attrs.get("raw_units")
        identity["trajectories_units"] = attrs.get("trajectories_units")
    identity["provenance_runs"] = read_runs(path)
    return identity


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run_washout(trajectory_path: Path, run_dir: Path, config: dict) -> dict[str, Path]:
    """Run first-exit RT/T and global age/T analysis through a projected ROI."""
    trajectory_path = Path(trajectory_path)
    run_dir = Path(run_dir)
    settings = config.get("washout", {})
    period = settings.get("period_frames")
    frame_rate = settings.get("frame_rate")
    if period is None or frame_rate is None:
        raise ValueError("washout.period_frames and washout.frame_rate are required")
    roi_path = Path(config["geometry"]["roi"])
    if not roi_path.exists():
        raise FileNotFoundError(roi_path)

    clock = CycleClock(
        period_frames=float(period),
        phase_zero_frame=float(settings.get("phase_zero_frame", 0.0)),
        frame_rate=float(frame_rate),
    )
    n_phase_bins = int(settings.get("phase_bins", 24))
    if n_phase_bins < 1:
        raise ValueError("washout.phase_bins must be positive")
    roi = ProjectedROI.from_json(roi_path)
    table, input_info = read_washout_trajectories(
        trajectory_path,
        group=str(settings.get("trajectory_group", "trajectories")),
    )
    if table.empty:
        raise ValueError("No trajectories found for washout analysis")

    crossing_result = detect_roi_crossings(
        table,
        roi,
        clock,
        maximum_gap_frames=float(settings.get("maximum_crossing_gap_frames", 2.0)),
        edge_cell_size_m=float(settings.get("roi_edge_cell_size_m", 0.002)),
    )
    events, inside = crossing_result.events, crossing_result.inside
    entries = events[events["direction"] == "entry"].copy()
    exits = events[events["direction"] == "exit"].copy()
    episodes = build_residence_episodes(entries, exits, clock)
    phase_edges = np.linspace(0.0, 1.0, n_phase_bins + 1)
    residence_summary = summarize_residence(episodes, u_bins=None, phase_bins=phase_edges)

    age_samples = assign_particle_age(
        table["trajid"].to_numpy(),
        table["time"].to_numpy(float),
        entries,
        clock,
        inside=inside,
        continuity_group=crossing_result.continuity_group,
    )
    region_name = str(settings.get("region_name", "measured_roi"))
    regional_summary = summarize_regional_age(
        age_samples,
        np.full(len(age_samples), region_name, dtype=object),
        n_phase_bins=n_phase_bins,
    )

    output_dir = run_dir / "results" / "washout"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "boundary_events": output_dir / "boundary_events.parquet",
        "residence_episodes": output_dir / "residence_episodes.parquet",
        "residence_by_phase": output_dir / "residence_by_phase.csv",
        "particle_age": output_dir / "particle_age.zarr",
        "regional_age_summary": output_dir / "regional_age_summary.csv",
        "age_grid": output_dir / "age_grid.zarr",
    }
    events.to_parquet(paths["boundary_events"], index=False)
    episodes.to_parquet(paths["residence_episodes"], index=False)
    residence_summary.to_csv(paths["residence_by_phase"], index=False)
    regional_summary.to_csv(paths["regional_age_summary"], index=False)
    _write_particle_age(paths["particle_age"], age_samples, table, clock)

    grid_config = settings.get("age_grid", {})
    if not isinstance(grid_config, dict):
        raise TypeError("washout.age_grid must be an object")
    age_grid, grid_info = _build_age_grid(table, age_samples, roi, n_phase_bins, grid_config)
    age_grid.attrs["period_frames"] = clock.period_frames
    age_grid.attrs["phase_zero_frame"] = clock.phase_zero_frame
    age_grid.to_zarr(paths["age_grid"], mode="w")

    from flowtracks.writers import write_eulerian_series

    period_seconds = clock.period_frames / clock.frame_rate
    paths["age_grid_series"] = write_eulerian_series(
        age_grid,
        output_dir / "age_grid_vtk",
        prefix="age",
        time_dim="phase",
        dt=period_seconds / n_phase_bins,
        keep_nan=True,
        units={"age_mean_over_t": "1", "age_std_over_t": "1"},
    )

    lower = np.asarray(grid_info["lower_m"], dtype=float)
    upper = np.asarray(grid_info["upper_m"], dtype=float)
    left_mask = age_samples["left_censored"].to_numpy(bool)
    n_left_tracks = int(age_samples.loc[left_mask, "trajid"].nunique())
    cycles = np.unique(age_samples["cycle"].to_numpy())
    first_frame = float(table["time"].min())
    last_frame = float(table["time"].max())
    periods_covered = (last_frame - first_frame + 1) / clock.period_frames
    limitations = [
        "Projected ROI boundary is a measured-volume domain, not a validated anatomical ventricle/aorta mask.",
        "No 2-D inlet plane is available; inlet-position stratification is not produced.",
        "Phase zero is acquisition-referenced unless a physiological trigger is supplied.",
        "Track IDs are tracking identities; shared particles and unresolved dropouts may affect particle-level interpretation.",
    ]
    if periods_covered < 3.0:
        context = f" for {settings['pilot_context']}" if settings.get("pilot_context") else ""
        limitations.append(
            f"Observed coverage is {periods_covered:.3f} periods{context}; this is not a 3-5-cycle validation."
        )
    config_json = json.dumps(settings, sort_keys=True, default=_json_default)
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    virtual_samples = sum(
        int((table["source_type"] == label).sum())
        for label in table["source_type"].unique()
        if "virtual" in str(label)
    )

    manifest_path = output_dir / "washout_manifest.json"
    paths["manifest"] = manifest_path
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "input": _source_identity(trajectory_path, input_info),
        "geometry": {
            "boundary": "projected_roi",
            "roi_path": str(roi_path.resolve()),
            "roi_sha256": file_sha256(roi_path),
            "roi_lower_m": lower.tolist(),
            "roi_upper_m": upper.tolist(),
            "bounds_source": grid_info["bounds_source"],
            "inlet_plane_available": False,
            "region_name": region_name,
        },
        "clock": asdict(clock),
        "phase_reference": "acquisition_frame_1" if clock.phase_zero_frame == 1.0 else "configured_frame",
        "phase_qc": _phase_crosscheck(table, clock),
        "analysis_config": {"sha256": config_hash, "settings": settings},
        "counts": {
            "n_samples": len(table),
            "n_tracks": int(table["trajid"].nunique()),
            "n_inside_samples": int(inside.sum()),
            "n_entries": len(entries),
            "n_exits": len(exits),
            "n_episodes": len(episodes),
            "n_completed_episodes": int((~episodes["censored"]).sum()) if len(episodes) else 0,
            "n_censored_episodes": int(episodes["censored"].sum()) if len(episodes) else 0,
            "n_observation_gap_episodes": int((episodes["censor_reason"] == "observation_gap").sum()) if len(episodes) else 0,
            "n_left_censored_tracks": n_left_tracks,
            "n_long_gap_events": len(crossing_result.gaps),
            "n_virtual_samples": virtual_samples,
        },
        "coverage": {
            "first_frame": first_frame,
            "last_frame": last_frame,
            "frames": int(last_frame - first_frame + 1),
            "periods_covered": periods_covered,
            "cycles_observed": cycles.tolist(),
        },
        "age_grid": grid_info,
        "limitations": limitations,
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return paths


__all__ = ["run_washout"]
