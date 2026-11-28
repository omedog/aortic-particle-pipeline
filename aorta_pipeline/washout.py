"""Cardiac-normalized Lagrangian washout metrics.

The implementation lives in the aortic pipeline while the scientific workflow
is being validated. Existing Flowtracks helpers are reused at the integration
boundary; the numerical primitives here operate on plain NumPy arrays and
pandas tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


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


__all__ = ["CycleClock", "Plane", "detect_crossings"]
