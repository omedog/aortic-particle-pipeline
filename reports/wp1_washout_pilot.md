# CompleteTest/wp1 washout pilot QC

## Run definition

- Input: `/Volumes/Untitled/Users/alex/Downloads/HiDImaging/CompleteTest/wp1/test/res/run.zarr`
- Trajectory group: `trajectories`
- Reader: `flowtracks.io.read_zarr_arrays` (lightweight structured-array reader)
- ROI: `/Volumes/Untitled/Users/alex/Downloads/HiDImaging/CompleteTest/openptv-analysis/params/roi.json`
- Boundary definition: outside-to-inside entry and inside-to-outside exit through the projected measured ROI
- Frame rate: 5,000 fps
- Cardiac period: 4,286 frames (70 bpm; 0.8572 s)
- Phase zero: acquisition frame 1
- Phase bins: 24
- Age-grid cell size: 2 mm
- Raw data access: read-only; source hash remained
  `0d7eed801f3ab0e0d4f04b8a3c2ff053d0027c1205ce2b9cf3d386649ec4dbdc`
- Consumed `trajid/time/pos` content hash:
  `9fc33b863bf1b45696857cfbee73089839402761a1552f9e592528fdb32992d6`
- Runtime: 28.16 s; peak RSS: 2,075,983,872 bytes (about 1.93 GiB)

Outputs were written to:

`/private/var/folders/km/nn9gxpqn66x2h2lb33b2ctx40000gn/T/opencode/wp1_washout_pilot_v6/results/washout/`

## Output verification

All planned products were created:

- `boundary_events.parquet`
- `residence_episodes.parquet`
- `residence_by_phase.csv`
- `particle_age.zarr`
- `regional_age_summary.csv`
- `age_grid.zarr`
- `age_grid_vtk/age_series.pvd` with 24 VTI files
- `washout_manifest.json`

Independent checks confirmed:

- event counts match the manifest;
- every completed episode has `exit_time > entry_time`;
- censored episodes have missing RT and finite non-negative follow-up;
- all event phases are in `[0, 1)`;
- exact ages are finite and non-negative;
- left-censored and outside samples have missing age;
- age-grid and regional-summary counts match per-particle output;
- all 24 phase bins contain observed entries;
- whole-frame phase cross-check against `flowtracks.phasing.phase_of_frame`
  checked 5,005 frames with zero mismatches;
- consumed Zarr content hash and resolved subgroup are recorded in the manifest.

## QC summary

| Quantity | Result |
|---|---:|
| Trajectory samples | 5,491,039 |
| Tracking IDs | 91,926 |
| Samples inside measured ROI | 5,390,284 (98.17%) |
| Observed ROI entries | 682 |
| Observed ROI exits | 717 |
| Completed first-exit episodes | 303 |
| Right-censored episodes | 379 |
| Episode completion fraction | 44.4% |
| Median completed `RT/T` | 0.000850 |
| Completed `RT/T` Q25–Q75 | 0.000376–0.001740 |
| Maximum completed `RT/T` | 0.0165 |
| Left-censored tracks | 88,032 |
| Exact-age samples | 25,482 |
| Exact-age fraction of inside samples | 0.473% |
| Median exact `age/T` | 0.0222 |
| Exact `age/T` Q25–Q75 | 0.00493–0.0782 |
| Maximum exact `age/T` | 0.599 |
| Cycles represented | 0 and partial 1 |
| Periods covered | 1.168 |
| Age-grid shape | 41 × 42 × 23 × 24 |

The median completed `RT/T` corresponds to roughly 3.7 acquisition frames.
These are therefore short measured-volume boundary crossings, not demonstrated
long-term ventricular washout.

## Interpretation

The pilot validates the software path from lightweight Flowtracks Zarr array
input through exact concave-ROI event clipping, first-exit episodes, cardiac
normalization, per-particle age, chunked regional/grid aggregation, VTK export,
and content-level provenance.

It does **not** validate the proposed physiological metrics because:

1. The ROI encloses the whole measured volume rather than a validated
   ventricular inlet/outlet domain.
2. There is no 2-D inlet plane, so inlet-position stratification is absent.
3. Most tracks begin inside the ROI and have unknown entry time; 99.5% of inside
   samples are left-censored for exact age.
4. The recording spans about 1.17 periods, not 3–5 consecutive cycles.
5. Track IDs are tracking identities and the tracker permits shared particles
   and short gaps.
6. No flow-map-extended paths were used in this pilot.

## Required next steps for scientific use

- Supply a validated ventricular/aortic ROI with explicit inlet and outlet
  planes.
- Acquire at least 3–5 consecutive measured cycles with a physiological phase
  trigger.
- Connect validated flow-map-extended trajectories to the washout stage.
- Decide whether initial particles should remain left-censored, be backward
  extended, or be replaced by controlled virtual inlet seeding.
- Add named anatomical regions and evaluate density/volume weighting.
- Re-run QC and only then interpret `RT/T(x0, t0/T)` and regional `age/T`
  physiologically.
