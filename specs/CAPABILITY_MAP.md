# Capability Map: Lagrangian Washout Analysis

## Objective

Add first-exit residence time and global particle-age analysis to the
`postptv`/`aortic-particle-pipeline` stack, normalized by cardiac period and
stratified by entry phase. The first real-data pilot uses the measured aortic
ROI boundary in `CompleteTest/wp1`; a future inlet-plane definition will add
2-D inlet-position stratification.

## Approved decisions

- Primary multi-cycle strategy: consecutive measured cycles. Never synthesize
  a repeated cycle for the primary result.
- Residence time: first exit after each observed domain entry.
- Regional age: global time since the most recent domain entry, not time since
  entering the current subregion.
- Particles already inside at recording start: retain for QC, flag as
  left-censored, and exclude from exact RT/age estimates.
- Pilot phase zero: acquisition frame 1, explicitly labeled as
  acquisition-referenced rather than physiological.
- Pilot boundary: measured ROI boundary. Inlet-plane coordinates are
  unavailable until a 2-D inlet plane is supplied.

## Modules

| Module id | Responsibility | Repository | Depends on |
|---|---|---|---|
| `cycle-clock` | Validate frame rate/period/phase origin; compute fractional phase and cycle index | `aortic-particle-pipeline` | — |
| `boundary-events` | Detect directed 3D plane crossings with interpolated time/position and provenance | `aortic-particle-pipeline` | `cycle-clock` |
| `inlet-residence` | Pair entries with first subsequent exits; compute `RT/T`, follow-up, and censoring | `aortic-particle-pipeline` | `cycle-clock`, `boundary-events` |
| `regional-age` | Assign global `age/T`, handle re-entry/left censoring, summarize by region/cycle/phase | `aortic-particle-pipeline` | `cycle-clock`, `boundary-events` |
| `washout-integration` | Adapt projected ROI boundaries and trajectory stores; configure/run/export the pilot | `aortic-particle-pipeline` | all washout modules |

## Build order

`cycle-clock → boundary-events → inlet-residence` and `regional-age` in
parallel → `washout-integration`.

## Existing postptv code to reuse

- `flowtracks.io.trajectories` / `read_zarr_trajectories` for supported
  standalone trajectory formats, and `read_zarr_arrays` for lightweight
  structured-array input.
- `flowtracks.phasing.phase_of_frame` as a whole-frame phase cross-check; the
  new aortic clock handles fractional event times without integer truncation.
- `flowtracks.provenance.read_runs` for read-only source provenance.
- `flowtracks.writers.write_eulerian_series(..., keep_nan=True)` for age-grid
  VTI/PVD export.
- `flowtracks.flux.Section` when a future inlet/outlet plane file is supplied.

The new washout logic remains in `aortic-particle-pipeline` until it has been
validated on real results and shown to be generic.

## Explicit non-goals for the first implementation

- No periodic wrapping or repetition of one measured cycle.
- No backward extension or virtual inlet seeding.
- No automatic physiological phase detection.
- No reuse of existing Eulerian `PRT` or the aortic pipeline's
  `normalized_residence_time` as `RT/T` or `age/T`.
- No claims of 3–5-cycle experimental coverage from `wp1`, which contains only
  one full 4,286-frame period plus a 719-frame partial period.
