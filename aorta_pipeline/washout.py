"""Cardiac-normalized Lagrangian washout metrics.

The implementation lives in the aortic pipeline while the scientific workflow
is being validated. Existing Flowtracks helpers are reused at the integration
boundary; the numerical primitives here operate on plain NumPy arrays and
pandas tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .geometry import ProjectedROI


def _scalar_or_array(value: np.ndarray, original: Any):
    return float(value) if np.ndim(original) == 0 else value


@dataclass(frozen=True)
class CycleClock:
    """Constant-period cardiac clock in acquisition-frame units."""

    period_frames: float
    phase_zero_frame: float = 0.0
    frame_rate: float | None = None

    def __post_init__(self) -> None:
        period = float(self.period_frames)
        origin = float(self.phase_zero_frame)
        if not np.isfinite(period) or period <= 0:
            raise ValueError("period_frames must be finite and positive")
        if not np.isfinite(origin):
            raise ValueError("phase_zero_frame must be finite")
        if self.frame_rate is not None:
            frame_rate = float(self.frame_rate)
            if not np.isfinite(frame_rate) or frame_rate <= 0:
                raise ValueError("frame_rate must be finite and positive")
            object.__setattr__(self, "frame_rate", frame_rate)
        object.__setattr__(self, "period_frames", period)
        object.__setattr__(self, "phase_zero_frame", origin)

    def phase(self, time):
        """Return fractional cardiac phase in ``[0, 1)``."""
        original = time
        values = np.asarray(time, dtype=float)
        phase = ((values - self.phase_zero_frame) % self.period_frames) / self.period_frames
        return _scalar_or_array(phase, original)

    def cycle_index(self, time):
        """Return the zero-based cycle index for each time value."""
        original = time
        values = np.asarray(time, dtype=float)
        index = np.floor((values - self.phase_zero_frame) / self.period_frames).astype(np.int64)
        return _scalar_or_array(index, original)

    def normalize(self, duration):
        """Normalize an elapsed duration by the cardiac period."""
        original = duration
        values = np.asarray(duration, dtype=float) / self.period_frames
        return _scalar_or_array(values, original)


@dataclass(frozen=True)
class Plane:
    """Fixed 3D plane whose normal points into the analysis domain."""

    name: str
    center: np.ndarray
    normal: np.ndarray
    e1: np.ndarray | None = None
    e2: np.ndarray | None = None

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=float)
        normal = np.asarray(self.normal, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("plane center must be a finite 3-vector")
        if normal.shape != (3,) or not np.isfinite(normal).all():
            raise ValueError("plane normal must be a finite 3-vector")
        norm = float(np.linalg.norm(normal))
        if norm <= np.finfo(float).eps:
            raise ValueError("plane normal must be nonzero")
        normal = normal / norm
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "normal", normal)

        e1 = None if self.e1 is None else np.asarray(self.e1, dtype=float)
        e2 = None if self.e2 is None else np.asarray(self.e2, dtype=float)
        for label, vector in (("e1", e1), ("e2", e2)):
            if vector is not None and (vector.shape != (3,) or not np.isfinite(vector).all()):
                raise ValueError(f"plane {label} must be a finite 3-vector")

        if e1 is None and e2 is None:
            axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
            e1 = np.cross(normal, axis)
        elif e1 is None:
            e1 = np.cross(e2, normal)
        if e2 is None:
            e2 = np.cross(normal, e1)

        e1_norm = float(np.linalg.norm(e1))
        e2_norm = float(np.linalg.norm(e2))
        if e1_norm <= np.finfo(float).eps or e2_norm <= np.finfo(float).eps:
            raise ValueError("plane basis vectors must be nonzero")
        e1 = e1 / e1_norm
        e2 = e2 / e2_norm
        if abs(float(e1 @ normal)) > 1e-10 or abs(float(e2 @ normal)) > 1e-10:
            raise ValueError("plane basis vectors must be perpendicular to the normal")
        if abs(float(e1 @ e2)) > 1e-10:
            raise ValueError("plane basis vectors must be orthogonal")
        object.__setattr__(self, "e1", e1)
        object.__setattr__(self, "e2", e2)

    def signed_distance(self, points) -> np.ndarray:
        """Signed distance to the plane; positive is inside the domain."""
        values = np.asarray(points, dtype=float)
        if values.shape[-1] != 3:
            raise ValueError("plane points must have a final dimension of 3")
        return (values - self.center) @ self.normal

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Return in-plane ``(u, v)`` coordinates."""
        relative = np.asarray(points, dtype=float) - self.center
        return relative @ self.e1, relative @ self.e2


_EVENT_COLUMNS = [
    "trajid",
    "boundary_id",
    "direction",
    "time",
    "x",
    "y",
    "z",
    "u",
    "v",
    "cycle",
    "phase",
    "source_type",
    "track_last_time",
    "segment_start",
    "segment_end",
    "exact_plane",
]


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="float64") for name in _EVENT_COLUMNS})


def detect_crossings(
    trajid,
    time,
    pos,
    plane: Plane,
    clock: CycleClock | None = None,
    source_type=None,
) -> pd.DataFrame:
    """Detect directed plane crossings along grouped trajectory samples.

    Rows must be contiguous by trajectory and strictly increasing in time
    within each trajectory. The plane normal points into the domain, so a
    negative-to-positive signed-distance change is an entry.
    """
    ids = np.asarray(trajid)
    times = np.asarray(time, dtype=float)
    positions = np.asarray(pos, dtype=float)
    if ids.ndim != 1 or times.ndim != 1 or positions.ndim != 2:
        raise ValueError("trajid/time must be 1-D and pos must be (N, 3)")
    n = len(ids)
    if len(times) != n or positions.shape != (n, 3):
        raise ValueError("trajid, time, and pos must have matching lengths")
    if not np.isfinite(times).all() or not np.isfinite(positions).all():
        raise ValueError("time and positions must be finite")
    if n == 0:
        return _empty_events()

    same_track = ids[1:] == ids[:-1]
    if np.any(same_track & (times[1:] <= times[:-1])):
        raise ValueError("time must be strictly increasing within each trajectory")
    starts = np.r_[0, np.flatnonzero(~same_track) + 1]
    ends = np.r_[starts[1:], n]
    if len(starts) != len(np.unique(ids)):
        raise ValueError("each trajectory id must occupy one contiguous block")

    if source_type is None:
        sources = np.full(n, "measured", dtype=object)
    elif isinstance(source_type, str):
        sources = np.full(n, source_type, dtype=object)
    else:
        sources = np.asarray(source_type, dtype=object)
        if sources.ndim != 1 or len(sources) != n:
            raise ValueError("source_type must be scalar or aligned with the samples")

    distances = plane.signed_distance(positions)
    filled_sign = np.zeros(n, dtype=np.int8)
    track_last_time = np.empty(n, dtype=float)
    for start, end in zip(starts, ends):
        signs = np.sign(distances[start:end]).astype(np.int8)
        local = np.arange(end - start)
        previous = np.maximum.accumulate(np.where(signs != 0, local, -1))
        valid = previous >= 0
        filled_sign[start:end][valid] = signs[previous[valid]]
        track_last_time[start:end] = times[end - 1]

    pair_mask = same_track & (filled_sign[:-1] != 0) & (filled_sign[1:] != 0)
    pair_mask &= filled_sign[:-1] != filled_sign[1:]
    left = np.flatnonzero(pair_mask)
    if len(left) == 0:
        return _empty_events()
    right = left + 1

    d0 = distances[left]
    d1 = distances[right]
    alpha = np.clip(d0 / (d0 - d1), 0.0, 1.0)
    event_time = times[left] + alpha * (times[right] - times[left])
    event_pos = positions[left] + alpha[:, None] * (positions[right] - positions[left])
    u, v = plane.project(event_pos)
    direction = np.where(filled_sign[left] < 0, "entry", "exit")
    event_source = np.where(sources[left] == sources[right], sources[left], "mixed")
    exact_plane = np.isclose(d0, 0.0, atol=1e-12) | np.isclose(d1, 0.0, atol=1e-12)

    if clock is None:
        cycle = np.full(len(left), -1, dtype=np.int64)
        phase = np.full(len(left), np.nan, dtype=float)
    else:
        cycle = np.asarray(clock.cycle_index(event_time), dtype=np.int64)
        phase = np.asarray(clock.phase(event_time), dtype=float)

    return pd.DataFrame(
        {
            "trajid": ids[left],
            "boundary_id": plane.name,
            "direction": direction,
            "time": event_time,
            "x": event_pos[:, 0],
            "y": event_pos[:, 1],
            "z": event_pos[:, 2],
            "u": u,
            "v": v,
            "cycle": cycle,
            "phase": phase,
            "source_type": event_source,
            "track_last_time": track_last_time[left],
            "segment_start": left,
            "segment_end": right,
            "exact_plane": exact_plane,
        }
    )


_EPISODE_COLUMNS = [
    "trajid",
    "entry_time",
    "entry_x",
    "entry_y",
    "entry_z",
    "entry_u",
    "entry_v",
    "entry_cycle",
    "entry_phase",
    "entry_source_type",
    "entry_exact_plane",
    "exit_time",
    "exit_x",
    "exit_y",
    "exit_z",
    "exit_source_type",
    "exit_exact_plane",
    "rt_frames",
    "rt_over_t",
    "follow_up_frames",
    "follow_up_over_t",
    "censored",
    "censor_reason",
]


def _empty_episodes() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="float64") for name in _EPISODE_COLUMNS})


def _require_event_columns(table: pd.DataFrame, name: str) -> None:
    required = {"trajid", "time", "x", "y", "z", "track_last_time"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"{name} events lack columns: {missing}")


def build_residence_episodes(
    entries: pd.DataFrame,
    exits: pd.DataFrame,
    clock: CycleClock,
    observation_end: float | None = None,
) -> pd.DataFrame:
    """Pair each observed entry with its first subsequent exit.

    Unpaired entries are right-censored at the last observed sample or at an
    explicit observation end. No exit is inferred from track termination.
    """
    _require_event_columns(entries, "entry")
    _require_event_columns(exits, "exit")
    if observation_end is not None and not np.isfinite(float(observation_end)):
        raise ValueError("observation_end must be finite")
    if entries.empty:
        return _empty_episodes()

    limit = None if observation_end is None else float(observation_end)
    exit_groups = {}
    for trajid, group in exits.groupby("trajid", sort=False):
        ordered = group.sort_values("time", kind="mergesort")
        if limit is not None:
            ordered = ordered[ordered["time"] <= limit]
        exit_groups[trajid] = ordered

    rows = []
    for entry in entries.sort_values(["trajid", "time"], kind="mergesort").itertuples(index=False):
        entry_time = float(entry.time)
        last_track_time = float(entry.track_last_time)
        if last_track_time < entry_time:
            raise ValueError("track_last_time cannot precede an entry event")
        last_observed = last_track_time if limit is None else min(last_track_time, limit)
        follow_up = max(0.0, last_observed - entry_time)

        group = exit_groups.get(entry.trajid)
        exit_row = None
        if group is not None and not group.empty:
            exit_times = group["time"].to_numpy(float)
            position = int(np.searchsorted(exit_times, entry_time, side="right"))
            if position < len(group):
                exit_row = group.iloc[position]

        censored = exit_row is None
        if censored:
            exit_time = np.nan
            rt_frames = np.nan
            reason = "observation_end" if limit is not None and limit <= last_track_time else "track_end"
            exit_x = exit_y = exit_z = np.nan
            exit_source = ""
            exit_exact = False
        else:
            exit_time = float(exit_row["time"])
            rt_frames = exit_time - entry_time
            reason = ""
            exit_x = float(exit_row["x"])
            exit_y = float(exit_row["y"])
            exit_z = float(exit_row["z"])
            exit_source = str(exit_row.get("source_type", ""))
            exit_exact = bool(exit_row.get("exact_plane", False))
            follow_up = rt_frames

        rows.append(
            {
                "trajid": entry.trajid,
                "entry_time": entry_time,
                "entry_x": float(entry.x),
                "entry_y": float(entry.y),
                "entry_z": float(entry.z),
                "entry_u": float(entry.u) if "u" in entries.columns else np.nan,
                "entry_v": float(entry.v) if "v" in entries.columns else np.nan,
                "entry_cycle": int(entry.cycle) if "cycle" in entries.columns else -1,
                "entry_phase": float(entry.phase) if "phase" in entries.columns else np.nan,
                "entry_source_type": str(entry.source_type) if "source_type" in entries.columns else "",
                "entry_exact_plane": bool(entry.exact_plane) if "exact_plane" in entries.columns else False,
                "exit_time": exit_time,
                "exit_x": exit_x,
                "exit_y": exit_y,
                "exit_z": exit_z,
                "exit_source_type": exit_source,
                "exit_exact_plane": exit_exact,
                "rt_frames": rt_frames,
                "rt_over_t": clock.normalize(rt_frames),
                "follow_up_frames": follow_up,
                "follow_up_over_t": clock.normalize(follow_up),
                "censored": censored,
                "censor_reason": reason,
            }
        )
    return pd.DataFrame(rows, columns=_EPISODE_COLUMNS)


def _bin_edges(bins, name: str, values: np.ndarray):
    if bins is None:
        return None
    array = np.asarray(bins, dtype=float)
    if array.ndim == 0:
        count = int(array)
        if count < 1:
            raise ValueError(f"{name} bin count must be positive")
        finite = values[np.isfinite(values)]
        lower, upper = (0.0, 1.0) if name == "phase" or len(finite) == 0 else (finite.min(), finite.max())
        if lower == upper:
            upper = lower + 1.0
        array = np.linspace(lower, upper, count + 1)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all() or np.any(np.diff(array) <= 0):
        raise ValueError(f"{name} bins must be finite, strictly increasing edges")
    return array


def _kaplan_meier_median(durations: np.ndarray, events: np.ndarray, period: float) -> float:
    if len(durations) == 0 or not events.any():
        return float("nan")
    survival = 1.0
    for event_time in np.unique(durations[events]):
        at_risk = int(np.count_nonzero(durations >= event_time))
        deaths = int(np.count_nonzero(events & np.isclose(durations, event_time, rtol=0.0, atol=1e-12)))
        if at_risk == 0 or deaths == 0:
            continue
        survival *= 1.0 - deaths / at_risk
        if survival <= 0.5:
            return float(event_time / period)
    return float("nan")


def summarize_residence(
    episodes: pd.DataFrame,
    u_bins,
    phase_bins,
    v_bins=None,
) -> pd.DataFrame:
    """Summarize first-exit RT by inlet coordinates and entry-phase bin."""
    if episodes.empty:
        return pd.DataFrame()
    required = {"entry_phase", "rt_frames", "rt_over_t", "follow_up_frames", "follow_up_over_t", "censored"}
    missing = sorted(required.difference(episodes.columns))
    if missing:
        raise ValueError(f"residence episodes lack columns: {missing}")

    phase_edges = _bin_edges(phase_bins, "phase", episodes["entry_phase"].to_numpy(float))
    u_edges = _bin_edges(u_bins, "u", episodes["entry_u"].to_numpy(float)) if "entry_u" in episodes else None
    v_edges = _bin_edges(v_bins, "v", episodes["entry_v"].to_numpy(float)) if "entry_v" in episodes else None
    if u_edges is None and v_edges is not None:
        raise ValueError("v_bins require u_bins")

    work = episodes.copy()
    work["phase_bin"] = np.digitize(work["entry_phase"], phase_edges, right=False) - 1
    valid = (work["phase_bin"] >= 0) & (work["phase_bin"] < len(phase_edges) - 1)
    group_columns = ["phase_bin"]
    if u_edges is not None:
        work["u_bin"] = np.digitize(work["entry_u"], u_edges, right=False) - 1
        valid &= (work["u_bin"] >= 0) & (work["u_bin"] < len(u_edges) - 1)
        group_columns.insert(0, "u_bin")
    if v_edges is not None:
        work["v_bin"] = np.digitize(work["entry_v"], v_edges, right=False) - 1
        valid &= (work["v_bin"] >= 0) & (work["v_bin"] < len(v_edges) - 1)
        group_columns.insert(1, "v_bin")
    work = work[valid]

    rows = []
    for keys, group in work.groupby(group_columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(group_columns, keys))
        completed = group.loc[~group["censored"], "rt_over_t"].to_numpy(float)
        durations = np.where(group["censored"], group["follow_up_over_t"], group["rt_over_t"]).astype(float)
        events = ~group["censored"].to_numpy(bool)
        row = dict(key_map)
        row.update(
            {
                "n_entries": len(group),
                "n_completed": int((~group["censored"]).sum()),
                "n_censored": int(group["censored"].sum()),
                "completed_mean_over_t": float(np.mean(completed)) if len(completed) else np.nan,
                "completed_q25_over_t": float(np.quantile(completed, 0.25)) if len(completed) else np.nan,
                "completed_median_over_t": float(np.quantile(completed, 0.5)) if len(completed) else np.nan,
                "completed_q75_over_t": float(np.quantile(completed, 0.75)) if len(completed) else np.nan,
                "followup_median_over_t": float(np.median(group["follow_up_over_t"])),
                "km_median_over_t": _kaplan_meier_median(durations, events, 1.0),
            }
        )
        row["phase_lower"] = phase_edges[int(key_map["phase_bin"])]
        row["phase_upper"] = phase_edges[int(key_map["phase_bin"]) + 1]
        if u_edges is not None:
            index = int(key_map["u_bin"])
            row["u_lower"] = u_edges[index]
            row["u_upper"] = u_edges[index + 1]
        if v_edges is not None:
            index = int(key_map["v_bin"])
            row["v_lower"] = v_edges[index]
            row["v_upper"] = v_edges[index + 1]
        rows.append(row)
    return pd.DataFrame(rows)


_AGE_COLUMNS = [
    "trajid",
    "time",
    "entry_time_used",
    "age_over_t",
    "left_censored",
    "inside",
    "cycle",
    "phase",
]


def _empty_age_samples() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="float64") for name in _AGE_COLUMNS})


def assign_particle_age(
    trajid,
    time,
    entries: pd.DataFrame,
    clock: CycleClock,
    inside=None,
) -> pd.DataFrame:
    """Assign global age since the most recent observed domain entry."""
    ids = np.asarray(trajid)
    times = np.asarray(time, dtype=float)
    if ids.ndim != 1 or times.ndim != 1 or len(ids) != len(times):
        raise ValueError("trajid and time must be aligned 1-D arrays")
    if not np.isfinite(times).all():
        raise ValueError("time must be finite")
    if not {"trajid", "time"}.issubset(entries.columns):
        raise ValueError("entry events require trajid and time columns")
    n = len(ids)
    if n == 0:
        return _empty_age_samples()
    if inside is None:
        inside_mask = np.ones(n, dtype=bool)
    else:
        inside_mask = np.asarray(inside, dtype=bool)
        if inside_mask.ndim != 1 or len(inside_mask) != n:
            raise ValueError("inside must be a boolean mask aligned with samples")

    same_track = ids[1:] == ids[:-1]
    if np.any(same_track & (times[1:] <= times[:-1])):
        raise ValueError("time must be strictly increasing within each trajectory")
    starts = np.r_[0, np.flatnonzero(~same_track) + 1]
    ends = np.r_[starts[1:], n]
    if len(starts) != len(np.unique(ids)):
        raise ValueError("each trajectory id must occupy one contiguous block")

    entry_groups = {
        key: group.sort_values("time", kind="mergesort")["time"].to_numpy(float)
        for key, group in entries.groupby("trajid", sort=False)
    }
    entry_used = np.full(n, np.nan, dtype=float)
    age = np.full(n, np.nan, dtype=float)
    for start, end in zip(starts, ends):
        entry_times = entry_groups.get(ids[start])
        if entry_times is None or len(entry_times) == 0:
            continue
        positions = np.searchsorted(entry_times, times[start:end], side="right") - 1
        valid = positions >= 0
        local_indices = np.flatnonzero(valid)
        if len(local_indices) == 0:
            continue
        selected = entry_times[positions[valid]]
        rows = start + local_indices
        entry_used[rows] = selected
        age[rows] = clock.normalize(times[rows] - selected)

    left_censored = inside_mask & ~np.isfinite(entry_used)
    entry_used[~inside_mask] = np.nan
    age[~inside_mask] = np.nan
    return pd.DataFrame(
        {
            "trajid": ids,
            "time": times,
            "entry_time_used": entry_used,
            "age_over_t": age,
            "left_censored": left_censored,
            "inside": inside_mask,
            "cycle": clock.cycle_index(times),
            "phase": clock.phase(times),
        }
    )


def summarize_regional_age(
    samples: pd.DataFrame,
    region_id,
    n_phase_bins: int,
) -> pd.DataFrame:
    """Summarize exact global ages of particles currently inside each region."""
    required = {"trajid", "age_over_t", "left_censored", "inside", "cycle", "phase"}
    missing = sorted(required.difference(samples.columns))
    if missing:
        raise ValueError(f"age samples lack columns: {missing}")
    if int(n_phase_bins) < 1:
        raise ValueError("n_phase_bins must be positive")
    n_phase_bins = int(n_phase_bins)
    if samples.empty:
        return pd.DataFrame()

    if isinstance(region_id, str) and region_id in samples.columns:
        labels = samples[region_id].to_numpy()
    else:
        labels = np.asarray(region_id)
        if labels.ndim == 0:
            labels = np.full(len(samples), labels.item())
        if labels.ndim != 1 or len(labels) != len(samples):
            raise ValueError("region_id must be a column name or aligned labels")

    work = samples.copy()
    work["_region"] = labels
    work["phase_bin"] = np.floor(work["phase"] * n_phase_bins)
    valid = work["inside"] & np.isfinite(work["phase"])
    valid &= (work["phase_bin"] >= 0) & (work["phase_bin"] < n_phase_bins)
    work = work[valid]
    work["phase_bin"] = work["phase_bin"].astype(int)
    if work.empty:
        return pd.DataFrame()

    rows = []
    for (region, cycle, phase_bin), group in work.groupby(
        ["_region", "cycle", "phase_bin"], sort=False, dropna=False
    ):
        exact = group["inside"] & ~group["left_censored"] & np.isfinite(group["age_over_t"])
        ages = group.loc[exact, "age_over_t"].to_numpy(float)
        rows.append(
            {
                "region": region,
                "cycle": int(cycle),
                "phase_bin": int(phase_bin),
                "phase_lower": phase_bin / n_phase_bins,
                "phase_upper": (phase_bin + 1) / n_phase_bins,
                "n_samples": len(group),
                "n_particles": int(group.loc[exact, "trajid"].nunique()),
                "n_left_censored": int(group["left_censored"].sum()),
                "n_valid_age": len(ages),
                "age_mean": float(np.mean(ages)) if len(ages) else np.nan,
                "age_std": float(np.std(ages)) if len(ages) else np.nan,
                "age_min": float(np.min(ages)) if len(ages) else np.nan,
                "age_max": float(np.max(ages)) if len(ages) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def read_washout_trajectories(
    path: Path,
    group: str = "trajectories",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read trajectories through Flowtracks for Zarr and the pipeline for tables."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".zarr" or (path.is_dir() and (path / "zarr.json").exists()):
        from flowtracks.io import read_zarr_trajectories

        tracks = read_zarr_trajectories(path, group=group)
        ids = []
        times = []
        positions = []
        for trajectory in tracks:
            track_time = np.asarray(trajectory.time(), dtype=float)
            if len(track_time) == 0:
                continue
            times.append(track_time)
            ids.append(np.full(len(track_time), trajectory.trajid(), dtype=np.int64))
            positions.append(np.asarray(trajectory.pos(), dtype=float))
        if positions:
            pos_all = np.concatenate(positions)
            table = pd.DataFrame(
                {
                    "trajid": np.concatenate(ids),
                    "time": np.concatenate(times),
                    "x": pos_all[:, 0],
                    "y": pos_all[:, 1],
                    "z": pos_all[:, 2],
                    "source_type": "measured",
                }
            )
        else:
            table = pd.DataFrame(columns=["trajid", "time", "x", "y", "z", "source_type"])
        info = {
            "reader": "flowtracks.io.read_zarr_trajectories",
            "group": group,
            "source_path": str(path.resolve()),
        }
    else:
        from .io import read_trajectories

        table = read_trajectories(path)
        table["source_type"] = "measured"
        info = {
            "reader": "aorta_pipeline.io.read_trajectories",
            "group": None,
            "source_path": str(path.resolve()),
        }

    if not table.empty:
        info.update(
            {
                "n_tracks": int(table["trajid"].nunique()),
                "n_samples": len(table),
                "first_frame": float(table["time"].min()),
                "last_frame": float(table["time"].max()),
            }
        )
    else:
        info.update({"n_tracks": 0, "n_samples": 0, "first_frame": None, "last_frame": None})
    return table, info


def _empty_roi_events() -> pd.DataFrame:
    frame = _empty_events()
    frame["gap_frames"] = pd.Series(dtype="float64")
    frame["gap_exceeds_limit"] = pd.Series(dtype="bool")
    return frame


def detect_roi_crossings(
    table: pd.DataFrame,
    roi: ProjectedROI,
    clock: CycleClock,
    maximum_gap_frames: float = 2.0,
    bisection_iterations: int = 30,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Detect projected-ROI entries/exits and return the aligned inside mask."""
    required = {"trajid", "time", "x", "y", "z"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"ROI trajectory table lacks columns: {missing}")
    if not np.isfinite(float(maximum_gap_frames)) or maximum_gap_frames < 0:
        raise ValueError("maximum_gap_frames must be finite and non-negative")
    if int(bisection_iterations) < 1:
        raise ValueError("bisection_iterations must be positive")

    ids = table["trajid"].to_numpy()
    times = table["time"].to_numpy(float)
    positions = table[["x", "y", "z"]].to_numpy(float)
    n = len(table)
    if n == 0:
        return _empty_roi_events(), np.zeros(0, dtype=bool)
    if not np.isfinite(times).all() or not np.isfinite(positions).all():
        raise ValueError("ROI trajectory times and positions must be finite")
    same_track = ids[1:] == ids[:-1]
    if np.any(same_track & (times[1:] <= times[:-1])):
        raise ValueError("ROI trajectory rows must be time-ordered within each track")
    starts = np.r_[0, np.flatnonzero(~same_track) + 1]
    ends = np.r_[starts[1:], n]
    if len(starts) != len(np.unique(ids)):
        raise ValueError("each trajectory id must occupy one contiguous block")

    inside = roi.contains(positions)
    entry_pairs = np.flatnonzero(same_track & ~inside[:-1] & inside[1:])
    exit_pairs = np.flatnonzero(same_track & inside[:-1] & ~inside[1:])
    left = np.sort(np.r_[entry_pairs, exit_pairs])
    if len(left) == 0:
        return _empty_roi_events(), inside
    right = left + 1
    direction = np.where(np.isin(left, entry_pairs), "entry", "exit")

    lo = np.zeros(len(left), dtype=float)
    hi = np.ones(len(left), dtype=float)
    start = positions[left]
    delta = positions[right] - start
    for _ in range(int(bisection_iterations)):
        mid = (lo + hi) / 2.0
        mid_inside = roi.contains(start + mid[:, None] * delta)
        entry = direction == "entry"
        hi = np.where(entry & mid_inside, mid, hi)
        lo = np.where(entry & ~mid_inside, mid, lo)
        lo = np.where(~entry & mid_inside, mid, lo)
        hi = np.where(~entry & ~mid_inside, mid, hi)
    alpha = (lo + hi) / 2.0
    event_time = times[left] + alpha * (times[right] - times[left])
    event_pos = start + alpha[:, None] * delta

    track_last_time = np.empty(n, dtype=float)
    for start_index, end_index in zip(starts, ends):
        track_last_time[start_index:end_index] = times[end_index - 1]
    if "source_type" in table:
        sources = table["source_type"].to_numpy(dtype=object)
        event_source = np.where(sources[left] == sources[right], sources[left], "mixed")
    else:
        event_source = np.full(len(left), "measured", dtype=object)
    gap = times[right] - times[left]

    events = pd.DataFrame(
        {
            "trajid": ids[left],
            "boundary_id": "roi",
            "direction": direction,
            "time": event_time,
            "x": event_pos[:, 0],
            "y": event_pos[:, 1],
            "z": event_pos[:, 2],
            "u": np.nan,
            "v": np.nan,
            "cycle": clock.cycle_index(event_time),
            "phase": clock.phase(event_time),
            "source_type": event_source,
            "track_last_time": track_last_time[left],
            "segment_start": left,
            "segment_end": right,
            "exact_plane": False,
            "gap_frames": gap,
            "gap_exceeds_limit": gap > float(maximum_gap_frames),
        }
    )
    return events, inside


__all__ = [
    "CycleClock",
    "Plane",
    "assign_particle_age",
    "build_residence_episodes",
    "detect_crossings",
    "detect_roi_crossings",
    "read_washout_trajectories",
    "summarize_regional_age",
    "summarize_residence",
]
