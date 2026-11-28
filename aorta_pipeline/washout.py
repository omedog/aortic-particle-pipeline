"""Cardiac-normalized Lagrangian washout metrics.

The implementation lives in the aortic pipeline while the scientific workflow
is being validated. Existing Flowtracks helpers are reused at the integration
boundary; the numerical primitives here operate on plain NumPy arrays and
pandas tables.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as PolygonPath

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
    "entry_continuity_group",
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
    has_groups = "continuity_group" in entries.columns
    if has_groups != ("continuity_group" in exits.columns):
        raise ValueError("entry and exit events must both include continuity_group")
    selected_entries = entries
    if limit is not None:
        selected_entries = entries[entries["time"] <= limit]
    if selected_entries.empty:
        return _empty_episodes()

    exit_groups = {}
    if has_groups:
        grouped_exits = exits.groupby(["trajid", "continuity_group"], sort=False)
    else:
        grouped_exits = exits.groupby("trajid", sort=False)
    for key, group in grouped_exits:
        ordered = group.sort_values("time", kind="mergesort")
        if limit is not None:
            ordered = ordered[ordered["time"] <= limit]
        exit_groups[key] = ordered

    rows = []
    for entry in selected_entries.sort_values(["trajid", "time"], kind="mergesort").itertuples(index=False):
        entry_time = float(entry.time)
        last_track_time = float(entry.track_last_time)
        continuity_last = float(entry.continuity_last_time) if has_groups else last_track_time
        if last_track_time < entry_time or continuity_last < entry_time:
            raise ValueError("last observed time cannot precede an entry event")
        last_observed = continuity_last if limit is None else min(continuity_last, limit)
        follow_up = max(0.0, last_observed - entry_time)

        key = (entry.trajid, entry.continuity_group) if has_groups else entry.trajid
        group = exit_groups.get(key)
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
            if limit is not None and limit <= continuity_last:
                reason = "observation_end"
            elif continuity_last < last_track_time:
                reason = "observation_gap"
            else:
                reason = "track_end"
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
                "entry_continuity_group": int(entry.continuity_group) if has_groups else -1,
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
    order = np.argsort(durations, kind="mergesort")
    ordered = durations[order]
    ordered_events = events[order]
    survival = 1.0
    at_risk = len(ordered)
    index = 0
    while index < len(ordered):
        event_time = ordered[index]
        stop = index + 1
        while stop < len(ordered) and np.isclose(
            ordered[stop], event_time, rtol=0.0, atol=1e-12
        ):
            stop += 1
        deaths = int(ordered_events[index:stop].sum())
        if deaths:
            survival *= 1.0 - deaths / at_risk
            if survival <= 0.5:
                return float(event_time / period)
        at_risk -= stop - index
        index = stop
    return float("nan")


_RESIDENCE_SUMMARY_COLUMNS = [
    "u_bin",
    "v_bin",
    "phase_bin",
    "n_entries",
    "n_completed",
    "n_censored",
    "completed_mean_over_t",
    "completed_q25_over_t",
    "completed_median_over_t",
    "completed_q75_over_t",
    "followup_median_over_t",
    "km_median_over_t",
    "phase_lower",
    "phase_upper",
    "u_lower",
    "u_upper",
    "v_lower",
    "v_upper",
]


def summarize_residence(
    episodes: pd.DataFrame,
    u_bins,
    phase_bins,
    v_bins=None,
) -> pd.DataFrame:
    """Summarize first-exit RT by inlet coordinates and entry-phase bin."""
    if episodes.empty:
        return pd.DataFrame(columns=_RESIDENCE_SUMMARY_COLUMNS)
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
    continuity_group=None,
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
    if continuity_group is None:
        groups = np.zeros(n, dtype=np.int64)
    else:
        groups = np.asarray(continuity_group, dtype=np.int64)
        if groups.ndim != 1 or len(groups) != n:
            raise ValueError("continuity_group must be aligned with samples")
        if "continuity_group" not in entries.columns:
            raise ValueError("entry events require continuity_group when sample groups are supplied")

    same_track = ids[1:] == ids[:-1]
    if np.any(same_track & (times[1:] <= times[:-1])):
        raise ValueError("time must be strictly increasing within each trajectory")
    starts = np.r_[0, np.flatnonzero(~same_track) + 1]
    ends = np.r_[starts[1:], n]
    if len(starts) != len(np.unique(ids)):
        raise ValueError("each trajectory id must occupy one contiguous block")

    entry_groups = {}
    for track_id, group in entries.groupby("trajid", sort=False):
        ordered = group.sort_values("time", kind="mergesort")
        if continuity_group is None:
            entry_groups[(track_id, 0)] = ordered["time"].to_numpy(float)
        else:
            for group_id, subgroup in ordered.groupby("continuity_group", sort=False):
                entry_groups[(track_id, int(group_id))] = subgroup["time"].to_numpy(float)
    entry_used = np.full(n, np.nan, dtype=float)
    age = np.full(n, np.nan, dtype=float)
    for start, end in zip(starts, ends):
        sample_groups = groups[start:end]
        for group_id in np.unique(sample_groups):
            entry_times = entry_groups.get((ids[start], int(group_id)))
            if entry_times is None or len(entry_times) == 0:
                continue
            local_rows = np.flatnonzero(sample_groups == group_id)
            positions = np.searchsorted(entry_times, times[start + local_rows], side="right") - 1
            valid = positions >= 0
            local_rows = local_rows[valid]
            if len(local_rows) == 0:
                continue
            selected = entry_times[positions[valid]]
            rows = start + local_rows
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


_MISSING_REGION_KEY = object()

_REGIONAL_AGE_SUMMARY_COLUMNS = [
    "region",
    "cycle",
    "phase_bin",
    "phase_lower",
    "phase_upper",
    "n_samples",
    "n_particles",
    "n_left_censored",
    "n_valid_age",
    "age_mean",
    "age_std",
    "age_min",
    "age_max",
]


def summarize_regional_age(
    samples: pd.DataFrame,
    region_id,
    n_phase_bins: int,
    chunk_size: int = 500_000,
) -> pd.DataFrame:
    """Summarize exact global ages of particles currently inside each region."""
    required = {"trajid", "age_over_t", "left_censored", "inside", "cycle", "phase"}
    missing = sorted(required.difference(samples.columns))
    if missing:
        raise ValueError(f"age samples lack columns: {missing}")
    if int(n_phase_bins) < 1 or int(chunk_size) < 1:
        raise ValueError("n_phase_bins and chunk_size must be positive")
    n_phase_bins = int(n_phase_bins)
    chunk_size = int(chunk_size)
    if samples.empty:
        return pd.DataFrame(columns=_REGIONAL_AGE_SUMMARY_COLUMNS)

    if isinstance(region_id, str) and region_id in samples.columns:
        labels = None
    else:
        labels = np.asarray(region_id)
        if labels.ndim == 0:
            scalar_region = labels.item()
            labels = None
        elif labels.ndim == 1 and len(labels) == len(samples):
            scalar_region = None
        else:
            raise ValueError("region_id must be a column name or aligned labels")
    if isinstance(region_id, str) and region_id in samples.columns:
        scalar_region = None

    stats: dict[tuple[Any, int, int], dict[str, Any]] = {}
    for start in range(0, len(samples), chunk_size):
        stop = min(start + chunk_size, len(samples))
        block = samples.iloc[start:stop]
        phase = block["phase"].to_numpy(float)
        phase_bin = np.floor(phase * n_phase_bins)
        valid = block["inside"].to_numpy(bool) & np.isfinite(phase)
        valid &= (phase_bin >= 0) & (phase_bin < n_phase_bins)
        if not valid.any():
            continue
        if isinstance(region_id, str) and region_id in block.columns:
            region_values = block[region_id].to_numpy()[valid]
        elif labels is not None:
            region_values = labels[start:stop][valid]
        else:
            region_values = np.full(int(valid.sum()), scalar_region, dtype=object)
        work = pd.DataFrame(
            {
                "region": region_values,
                "trajid": block["trajid"].to_numpy()[valid],
                "age_over_t": block["age_over_t"].to_numpy(float)[valid],
                "left_censored": block["left_censored"].to_numpy(bool)[valid],
                "cycle": block["cycle"].to_numpy(np.int64)[valid],
                "phase_bin": phase_bin[valid].astype(int),
            }
        )
        for (region, cycle, phase_index), group in work.groupby(
            ["region", "cycle", "phase_bin"], sort=False, dropna=False
        ):
            missing = pd.isna(region)
            is_missing = isinstance(missing, (bool, np.bool_)) and bool(missing)
            key_region = _MISSING_REGION_KEY if is_missing else region
            key = (key_region, int(cycle), int(phase_index))
            aggregate = stats.setdefault(
                key,
                {
                    "region": region,
                    "n_samples": 0,
                    "particles": set(),
                    "n_left_censored": 0,
                    "n_valid_age": 0,
                    "age_sum": 0.0,
                    "age_sumsq": 0.0,
                    "age_min": np.inf,
                    "age_max": -np.inf,
                },
            )
            exact = ~group["left_censored"].to_numpy(bool) & np.isfinite(group["age_over_t"].to_numpy(float))
            ages = group.loc[exact, "age_over_t"].to_numpy(float)
            aggregate["n_samples"] += len(group)
            aggregate["particles"].update(group["trajid"].unique().tolist())
            aggregate["n_left_censored"] += int(group["left_censored"].sum())
            aggregate["n_valid_age"] += len(ages)
            if len(ages):
                aggregate["age_sum"] += float(ages.sum())
                aggregate["age_sumsq"] += float(np.square(ages).sum())
                aggregate["age_min"] = min(aggregate["age_min"], float(ages.min()))
                aggregate["age_max"] = max(aggregate["age_max"], float(ages.max()))

    rows = []
    for (_key_region, cycle, phase_index), aggregate in stats.items():
        count = aggregate["n_valid_age"]
        mean = aggregate["age_sum"] / count if count else np.nan
        variance = aggregate["age_sumsq"] / count - mean**2 if count else np.nan
        rows.append(
            {
                "region": aggregate["region"],
                "cycle": cycle,
                "phase_bin": phase_index,
                "phase_lower": phase_index / n_phase_bins,
                "phase_upper": (phase_index + 1) / n_phase_bins,
                "n_samples": aggregate["n_samples"],
                "n_particles": len(aggregate["particles"]),
                "n_left_censored": aggregate["n_left_censored"],
                "n_valid_age": count,
                "age_mean": mean,
                "age_std": float(np.sqrt(max(variance, 0.0))) if count else np.nan,
                "age_min": aggregate["age_min"] if count else np.nan,
                "age_max": aggregate["age_max"] if count else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=_REGIONAL_AGE_SUMMARY_COLUMNS)


def _zarr_content_hash(group, chunk_size: int = 250_000) -> str:
    digest = hashlib.sha256()
    for name in ("trajid", "time", "pos"):
        array = group[name]
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        for start in range(0, array.shape[0], chunk_size):
            stop = min(start + chunk_size, array.shape[0])
            digest.update(np.ascontiguousarray(array[start:stop]).tobytes())
    return digest.hexdigest()


def read_washout_trajectories(
    path: Path,
    group: str = "trajectories",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read trajectories through Flowtracks for Zarr and the pipeline for tables."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".zarr" or (path.is_dir() and (path / "zarr.json").exists()):
        import zarr
        from flowtracks.io import read_zarr_arrays

        root = zarr.open_group(str(path), mode="r")
        if group in root:
            target = root[group]
            resolved_group = group
        elif group == "trajectories" and "trajid" in root:
            target = root
            resolved_group = "root"
        else:
            raise ValueError(
                f"Requested Zarr group {group!r} is absent; available groups: {sorted(root.keys())}"
            )
        if "linkage" in root and len(list(root["linkage"].keys())) > 0:
            raise ValueError(
                "Flowtracks reads tracker linkage instead of the requested trajectory subgroup when "
                "linkage is present; use a structured-only store or add explicit linkage support"
            )
        required = {"trajid", "time", "pos"}
        missing = sorted(required.difference(target.keys()))
        if missing:
            raise ValueError(f"Resolved Zarr source {resolved_group!r} lacks arrays: {missing}")
        content_hash = _zarr_content_hash(target)

        arrays = read_zarr_arrays(path, group=group)
        ids = np.asarray(arrays["trajid"], dtype=np.int64)
        times = np.asarray(arrays["time"], dtype=float)
        pos_all = np.asarray(arrays["pos"], dtype=float)
        if len(ids) and (
            np.any(ids[1:] < ids[:-1])
            or np.any((ids[1:] == ids[:-1]) & (times[1:] <= times[:-1]))
        ):
            order = np.lexsort((times, ids))
            ids, times, pos_all = ids[order], times[order], pos_all[order]
        if len(ids):
            table = pd.DataFrame(
                {
                    "trajid": ids,
                    "time": times,
                    "x": pos_all[:, 0],
                    "y": pos_all[:, 1],
                    "z": pos_all[:, 2],
                    "source_type": "measured",
                },
                copy=False,
            )
            table["source_type"] = table["source_type"].astype("category")
        else:
            table = pd.DataFrame(columns=["trajid", "time", "x", "y", "z", "source_type"])
        info = {
            "reader": "flowtracks.io.read_zarr_arrays",
            "requested_group": group,
            "resolved_group": resolved_group,
            "resolved_source": f"{path.resolve()}#{resolved_group}",
            "content_hash": content_hash,
            "source_path": str(path.resolve()),
        }
    else:
        from .io import read_trajectories

        table = read_trajectories(path, extra_columns=("source_type",))
        if "source_type" not in table:
            table["source_type"] = "measured"
        table["source_type"] = table["source_type"].astype("category")
        info = {
            "reader": "aorta_pipeline.io.read_trajectories",
            "requested_group": None,
            "resolved_group": None,
            "resolved_source": str(path.resolve()),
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


@dataclass(frozen=True)
class ROICrossingResult:
    events: pd.DataFrame
    inside: np.ndarray
    continuity_group: np.ndarray
    gaps: pd.DataFrame


def _empty_roi_events() -> pd.DataFrame:
    frame = _empty_events()
    frame["continuity_group"] = pd.Series(dtype="int64")
    frame["continuity_last_time"] = pd.Series(dtype="float64")
    frame["gap_frames"] = pd.Series(dtype="float64")
    frame["gap_exceeds_limit"] = pd.Series(dtype="bool")
    return frame


def _empty_gaps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trajid": pd.Series(dtype="int64"),
            "gap_start_time": pd.Series(dtype="float64"),
            "gap_end_time": pd.Series(dtype="float64"),
            "gap_frames": pd.Series(dtype="float64"),
            "group_before": pd.Series(dtype="int64"),
            "group_after": pd.Series(dtype="int64"),
        }
    )


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for lower, upper in sorted(intervals):
        if merged and lower <= merged[-1][1] + 1e-10:
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
        else:
            merged.append((lower, upper))
    return merged


def _projection_inside_intervals(
    start: np.ndarray,
    end: np.ndarray,
    polygon: np.ndarray,
    path: PolygonPath,
) -> list[tuple[float, float]]:
    """Exact parameter intervals inside one possibly concave 2D polygon."""
    delta = end - start
    cuts = [0.0, 1.0]
    for edge_start, edge_end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = edge_end - edge_start
        denominator = _cross2(delta, edge)
        if abs(denominator) <= 1e-14:
            continue
        relative = edge_start - start
        t = _cross2(relative, edge) / denominator
        u = _cross2(relative, delta) / denominator
        if -1e-10 <= t <= 1.0 + 1e-10 and -1e-10 <= u <= 1.0 + 1e-10:
            cuts.append(float(np.clip(t, 0.0, 1.0)))
    cuts = sorted(cuts)
    unique = [cuts[0]]
    for value in cuts[1:]:
        if value - unique[-1] > 1e-10:
            unique.append(value)
    intervals = []
    for lower, upper in pairwise(unique):
        if upper - lower <= 1e-10:
            continue
        midpoint = start + ((lower + upper) / 2.0) * delta
        if path.contains_point(midpoint):
            intervals.append((lower, upper))
    return _merge_intervals(intervals)


def _intersect_intervals(
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        lower = max(left[i][0], right[j][0])
        upper = min(left[i][1], right[j][1])
        if upper - lower > 1e-10:
            result.append((lower, upper))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return _merge_intervals(result)


def _projection_candidate_mask(
    start: np.ndarray,
    end: np.ndarray,
    polygon: np.ndarray,
    cell_size: float,
) -> np.ndarray:
    """Flag segments that may meet a polygon boundary using an edge grid."""
    lower = polygon.min(axis=0).astype(np.float32)
    upper = polygon.max(axis=0).astype(np.float32)
    shape = np.maximum(1, np.ceil((upper - lower) / cell_size).astype(int))
    edge_counts = np.zeros(tuple(shape), dtype=np.int16)
    for edge_start, edge_end in zip(polygon, np.roll(polygon, -1, axis=0)):
        lo = np.maximum(0, np.floor((np.minimum(edge_start, edge_end) - lower) / cell_size).astype(int) - 1)
        hi = np.minimum(shape - 1, np.floor((np.maximum(edge_start, edge_end) - lower) / cell_size).astype(int) + 1)
        for ix in range(int(lo[0]), int(hi[0]) + 1):
            for iy in range(int(lo[1]), int(hi[1]) + 1):
                edge_counts[ix, iy] += 1

    start_cell = np.floor((start - lower) / cell_size).astype(int)
    end_cell = np.floor((end - lower) / cell_size).astype(int)
    valid = np.all((start_cell >= 0) & (start_cell < shape), axis=1)
    valid &= np.all((end_cell >= 0) & (end_cell < shape), axis=1)
    same_cell = np.all(start_cell == end_cell, axis=1)
    candidate = ~valid | ~same_cell
    rows = np.flatnonzero(valid & same_cell)
    if len(rows):
        cells = start_cell[rows]
        candidate[rows] |= edge_counts[cells[:, 0], cells[:, 1]] > 0
    return candidate


def _projection_intersection_mask(
    start: np.ndarray,
    end: np.ndarray,
    polygon: np.ndarray,
    chunk_size: int = 2_000,
) -> np.ndarray:
    """Vectorized prefilter for segments that meet any polygon edge."""
    edge_start = polygon.astype(np.float32)
    edge = np.roll(edge_start, -1, axis=0) - edge_start
    hit = np.zeros(len(start), dtype=bool)
    for offset in range(0, len(start), chunk_size):
        stop = min(offset + chunk_size, len(start))
        delta = end[offset:stop] - start[offset:stop]
        relative = edge_start[None, :, :] - start[offset:stop, None, :]
        denominator = delta[:, 0, None] * edge[None, :, 1] - delta[:, 1, None] * edge[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (relative[:, :, 0] * edge[None, :, 1] - relative[:, :, 1] * edge[None, :, 0]) / denominator
            u = (relative[:, :, 0] * delta[:, None, 1] - relative[:, :, 1] * delta[:, None, 0]) / denominator
        tolerance = 1e-5
        valid = np.abs(denominator) > 1e-12
        valid &= (t >= -tolerance) & (t <= 1.0 + tolerance)
        valid &= (u >= -tolerance) & (u <= 1.0 + tolerance)
        hit[offset:stop] = valid.any(axis=1)
    return hit


def detect_roi_crossings(
    table: pd.DataFrame,
    roi: ProjectedROI,
    clock: CycleClock,
    maximum_gap_frames: float = 2.0,
    edge_cell_size_m: float = 0.002,
) -> ROICrossingResult:
    """Detect all projected-ROI transitions along continuous trajectory segments."""
    required = {"trajid", "time", "x", "y", "z"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"ROI trajectory table lacks columns: {missing}")
    if not np.isfinite(float(maximum_gap_frames)) or maximum_gap_frames < 0:
        raise ValueError("maximum_gap_frames must be finite and non-negative")
    if not np.isfinite(float(edge_cell_size_m)) or edge_cell_size_m <= 0:
        raise ValueError("edge_cell_size_m must be finite and positive")

    ids = table["trajid"].to_numpy()
    times = table["time"].to_numpy(float)
    n = len(table)
    if n == 0:
        return ROICrossingResult(_empty_roi_events(), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32), _empty_gaps())
    positions = np.empty((n, 3), dtype=float)
    for column, axis in enumerate("xyz"):
        positions[:, column] = table[axis].to_numpy(float)
    if not np.isfinite(times).all() or not np.isfinite(positions).all():
        raise ValueError("ROI trajectory times and positions must be finite")
    same_track = ids[1:] == ids[:-1]
    if np.any(same_track & (times[1:] <= times[:-1])):
        raise ValueError("ROI trajectory rows must be time-ordered within each track")
    starts = np.r_[0, np.flatnonzero(~same_track) + 1]
    ends = np.r_[starts[1:], n]
    if len(starts) != len(np.unique(ids)):
        raise ValueError("each trajectory id must occupy one contiguous block")

    dt = np.diff(times)
    long_gap = same_track & (dt > float(maximum_gap_frames))
    new_group = np.zeros(n, dtype=bool)
    new_group[1:] = ~same_track | long_gap
    continuity_group = np.cumsum(new_group, dtype=np.int32)
    group_starts = np.unique(np.r_[0, np.flatnonzero(new_group)])
    group_ends = np.r_[group_starts[1:], n]
    continuity_last_time_values = times[group_ends - 1]
    gaps = _empty_gaps()
    if long_gap.any():
        left = np.flatnonzero(long_gap)
        gaps = pd.DataFrame(
            {
                "trajid": ids[left],
                "gap_start_time": times[left],
                "gap_end_time": times[left + 1],
                "gap_frames": dt[left],
                "group_before": continuity_group[left],
                "group_after": continuity_group[left + 1],
            }
        )

    inside = roi.contains(positions)
    projections = [
        (roi.xy_polygon, (0, 1)),
        (roi.xz_polygon, (0, 2)),
        (roi.yz_polygon, (1, 2)),
    ]
    continuous = same_track & (continuity_group[:-1] == continuity_group[1:])
    candidate = np.zeros(n - 1, dtype=bool)
    paths = []
    for polygon, axes in projections:
        if polygon is None:
            continue
        start2 = positions[:-1][:, axes].astype(np.float32)
        end2 = positions[1:][:, axes].astype(np.float32)
        candidate |= _projection_candidate_mask(start2, end2, polygon, float(edge_cell_size_m))
        paths.append((polygon, axes, PolygonPath(polygon)))
    segment_indices = np.flatnonzero(continuous & candidate)
    if len(segment_indices):
        edge_hit = np.zeros(len(segment_indices), dtype=bool)
        for polygon, axes, _path in paths:
            edge_hit |= _projection_intersection_mask(
                positions[segment_indices][:, axes].astype(np.float32),
                positions[segment_indices + 1][:, axes].astype(np.float32),
                polygon,
            )
        segment_indices = segment_indices[edge_hit]

    records = []
    for segment in segment_indices:
        intervals = [(0.0, 1.0)]
        for polygon, axes, path in paths:
            projection_intervals = _projection_inside_intervals(
                positions[segment, list(axes)],
                positions[segment + 1, list(axes)],
                polygon,
                path,
            )
            intervals = _intersect_intervals(intervals, projection_intervals)
            if not intervals:
                break
        state_inside = bool(inside[segment])
        for lower, upper in intervals:
            if not state_inside and lower > 1e-10:
                records.append((segment, lower, "entry"))
            state_inside = True
            if upper < 1.0 - 1e-10:
                records.append((segment, upper, "exit"))
                state_inside = False

    if not records:
        return ROICrossingResult(_empty_roi_events(), inside, continuity_group, gaps)

    event_segment = np.asarray([row[0] for row in records], dtype=np.int64)
    alpha = np.asarray([row[1] for row in records], dtype=float)
    direction = np.asarray([row[2] for row in records], dtype=object)
    order = np.lexsort((alpha, event_segment))
    event_segment, alpha, direction = event_segment[order], alpha[order], direction[order]
    event_time = times[event_segment] + alpha * (times[event_segment + 1] - times[event_segment])
    event_pos = (
        positions[event_segment] + alpha[:, None] * (positions[event_segment + 1] - positions[event_segment])
    ).astype(float)

    keep = np.ones(len(event_time), dtype=bool)
    if len(event_time) > 1:
        same_event = (
            (ids[event_segment[1:]] == ids[event_segment[:-1]])
            & (direction[1:] == direction[:-1])
            & np.isclose(event_time[1:], event_time[:-1], rtol=0.0, atol=1e-8)
        )
        keep[1:] = ~same_event
    event_segment, alpha, direction = event_segment[keep], alpha[keep], direction[keep]
    event_time, event_pos = event_time[keep], event_pos[keep]

    track_last_time_values = times[ends - 1]
    track_index = np.searchsorted(starts, event_segment, side="right") - 1
    group_index = np.searchsorted(group_starts, event_segment, side="right") - 1
    if "source_type" in table:
        source_before = table["source_type"].iloc[event_segment].to_numpy(dtype=object)
        source_after = table["source_type"].iloc[event_segment + 1].to_numpy(dtype=object)
        event_source = np.where(source_before == source_after, source_before, "mixed")
    else:
        event_source = np.full(len(event_segment), "measured", dtype=object)

    events = pd.DataFrame(
        {
            "trajid": ids[event_segment],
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
            "track_last_time": track_last_time_values[track_index],
            "continuity_group": continuity_group[event_segment],
            "continuity_last_time": continuity_last_time_values[group_index],
            "segment_start": event_segment,
            "segment_end": event_segment + 1,
            "exact_plane": False,
            "gap_frames": times[event_segment + 1] - times[event_segment],
            "gap_exceeds_limit": False,
        }
    )
    return ROICrossingResult(events, inside, continuity_group, gaps)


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
