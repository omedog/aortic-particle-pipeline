# Spec: washout-integration

## Objective

Add an opt-in `washout` stage that reads measured trajectories, detects entry
and exit through a projected ROI boundary, computes first-exit `RT/T` and
global `age/T`, and writes reproducible tables/maps plus a QC manifest.

All new logic is implemented in `aortic-particle-pipeline`. Existing
`postptv` helpers are reused for standalone trajectory I/O, whole-frame phase
cross-checks, read-only provenance, and age-grid VTK export; `postptv` is not
modified in this phase.

## Public contract

```python
def run_washout(trajectory_path: Path, run_dir: Path, config: dict) -> dict[str, Path]:
    ...
```

CLI:

```bash
aorta-pipeline washout --input TRAJECTORIES --run-dir RUN_DIR --config CONFIG
```

- `washout` is opt-in and is not added to `all`.
- Zarr input is read through `flowtracks.io.read_zarr_trajectories`, including
  Flowtracks RunStore subgroups (`trajectories` or `filtered_trajectories`).
  Parquet/CSV use the existing aortic reader.
- ROI events use outside→inside entry and inside→outside exit with vectorized
  bisection. Gaps larger than `maximum_crossing_gap_frames` are flagged and not
  silently treated as ordinary one-frame links.
- Configuration adds a `washout` block: frame rate, period, phase zero, maximum
  crossing gap, phase bins, age-grid cell size, and trajectory table name.
- The stage requires only `geometry.roi`; legacy chamber/line geometry is not
  required.
- Outputs:
  - `boundary_events.parquet`
  - `residence_episodes.parquet`
  - `residence_by_phase.csv`
  - `particle_age.zarr`
  - `regional_age_summary.csv`
  - `age_grid.zarr`
  - `washout_manifest.json`
- Manifest records input/ROI hashes, clock settings, counts, censoring,
  reconstruction provenance, and pilot limitations.

## Project structure

- `aorta_pipeline/washout.py` — clock, plane/event logic, RT/age metrics, and ROI adapter.
- `aorta_pipeline/washout_integration.py` — stage orchestration, outputs, age grid, and manifest.
- `aorta_pipeline/cli.py` — new stage.
- `settings/default.json` — disabled-by-default washout settings.
- `tests/test_washout.py` — synthetic ROI/CLI tests.
- `README.md` — usage and interpretation.

## Code style

Follow existing pandas/NumPy pipeline style. Import reusable `flowtracks`
helpers lazily and raise actionable errors when an optional format or writer is
unavailable.

## Commands

```bash
PYTHONPATH=../postptv PYTHONDONTWRITEBYTECODE=1 \
uv run --no-project --with pytest --with numpy --with pandas --with scipy \
--with matplotlib --with pyarrow --with pyvista --with zarr --with h5py \
--with xarray --with tables --with pyyaml \
python -m pytest tests/test_washout.py -q -p no:cacheprovider
```

Full-suite and lint commands are the same pattern without the focused test
path, plus `ruff check aorta_pipeline/washout.py aorta_pipeline/washout_integration.py aorta_pipeline/cli.py tests/test_washout.py`.

## Testing strategy

Test ROI entry/exit interpolation, gap policy, left/right censoring, RunStore
reader, phase-only summary, age-grid counts, manifest provenance, and CLI
stage selection. Real data are never used in unit tests.

## Boundaries

- Never modify source data.
- Never use the inconsistent `run.zarr/traj` summary.
- Never reuse existing Eulerian `PRT` or `normalized_residence_time`.
- Ask before changing filtration defaults, adding dependencies, or modifying
  CI.
- The pilot must state that `wp1` has only ~1.17 periods and no 2-D inlet
  plane.

## Success criteria

A synthetic ROI dataset produces exact RT/age outputs and QC counts. The
`wp1` pilot runs without altering raw data and emits a manifest that makes all
limitations explicit.

## Open questions

Future work needs a validated 2-D inlet plane, named regions, and a 3–5-cycle
consecutive acquisition.
