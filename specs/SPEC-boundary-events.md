# Spec: boundary-events

## Objective

Detect directed crossings of a fixed 3D plane along trajectories and export a
provenance-preserving event table.

## Public contract

```python
@dataclass(frozen=True)
class Plane:
    name: str
    center: np.ndarray
    normal: np.ndarray
    e1: np.ndarray | None = None
    e2: np.ndarray | None = None

    def signed_distance(self, points): ...
    def project(self, points): ...

def detect_crossings(trajid, time, pos, plane, clock=None, source_type=None):
    """Return one pandas DataFrame row per directed crossing event."""
```

- The plane normal points into the domain. Negative-to-positive is entry;
  positive-to-negative is exit.
- Input rows must be grouped by trajectory and strictly increasing in time
  within each trajectory; duplicates and non-finite positions are rejected.
- Crossing time and position are linearly interpolated.
- In-plane coordinates are `u=(p-center)·e1`, `v=(p-center)·e2`.
- Event variables: `trajid`, `boundary_id`, `direction`, `time`, `x`, `y`, `z`,
  `u`, `v`, `cycle`, `phase`, `source_type`, and `track_last_time`.
- Exact-plane hits are counted once. A touch that returns to the same side is
  not a crossing. Zero-length runs are flagged `exact_plane=True`.

## Project structure

- `aorta_pipeline/washout.py`
- `tests/test_washout.py`

## Commands

```bash
PYTHONPATH=../postptv PYTHONDONTWRITEBYTECODE=1 \
uv run --no-project --with pytest --with numpy --with pandas --with scipy \
--with matplotlib --with pyarrow --with pyvista --with zarr --with h5py \
--with xarray --with tables --with pyyaml \
python -m pytest tests/test_washout.py -q -p no:cacheprovider
ruff check aorta_pipeline/washout.py tests/test_washout.py
```

## Testing strategy

Test forward/reverse crossings, fractional interpolation, in-plane projection,
multiple crossings, exact endpoint hits, tangency, trajectory boundaries,
invalid ordering, and source provenance.

## Boundaries

- Never connect a segment across different trajectory IDs.
- Never silently bridge non-finite or duplicate samples.
- Ask before adding mesh/surface intersection support; planes are the first
  supported boundary type.

## Success criteria

Known straight-line paths produce exact event times and positions, and no
false events are created at tangencies or track boundaries.

## Open questions

Moving valves and deformable meshes are out of scope.
