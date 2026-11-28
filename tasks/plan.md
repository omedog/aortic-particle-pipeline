# Implementation Plan: Lagrangian Washout Analysis

## Overview

Implement and validate the washout core inside `aortic-particle-pipeline`,
reusing existing `postptv` helpers without modifying that repository. If the
result proves generic later, it can be extracted to `postptv`. The pilot uses
`CompleteTest/wp1` at
5,000 fps and 70 bpm, with phase zero at frame 1 and the measured ROI boundary.
It is explicitly a one-cycle pilot, not a 3–5-cycle validation.

## Architecture decisions

- Clock/event/RT/age logic and projected-ROI adaptation initially live in
  `aorta_pipeline/washout.py`.
- Existing `postptv` I/O, phasing, provenance, and writer helpers are reused
  where applicable; `postptv` is not modified in this phase.
- Consecutive measured cycles only; no periodic wrapping.
- First-exit RT; global age since most recent domain entry.
- Left-censored initial particles remain NaN for exact age and are counted in
  QC.
- Existing `PRT` and `normalized_residence_time` are not reused.

## Task list

### Phase 1: Specifications and branches
- [x] Task 1: Approve capability map and scientific definitions.
- [x] Task 2: Create the aortic feature branch and write module specs/plan.

### Phase 2: Aortic washout core
- [x] Task 3: Implement `CycleClock` and `Plane` with focused tests.
- [x] Task 4: Implement directed crossing-event extraction with focused tests.
- [x] Task 5: Implement first-exit episodes and censor-aware summaries.
- [x] Task 6: Implement global age assignment and regional summaries.

### Checkpoint: Aortic core
- [x] Aortic focused tests pass.
- [x] Ruff passes for changed files.
- [x] Existing `postptv` helpers are reused where appropriate.
- [ ] Review API before ROI/pipeline integration.

### Phase 3: Aortic integration
- [x] Task 7: Add RunStore/ROI input adapter and vectorized ROI events.
- [x] Task 8: Add outputs, manifest, and opt-in CLI/config wiring.
- [x] Task 9: Add synthetic integration tests and documentation.

### Checkpoint: Integration
- [x] Aortic focused and full tests pass.
- [x] Cross-repo integration test passes with local `postptv`.
- [x] Ruff passes for changed files.

### Phase 4: wp1 pilot
- [x] Task 10: Run the one-cycle pilot in a separate output directory.
- [x] Task 11: Verify counts, censoring, phase coverage, and age-grid support.
- [x] Task 12: Write a short pilot QC report with limitations.

## Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| `wp1` has only ~1.17 cycles | No 3–5-cycle inference | Label pilot; require longer future acquisition |
| No 2-D inlet plane | No inlet-position stratification | Export 3-D boundary position; leave `u/v` missing |
| ROI is whole measured volume | Not an anatomical ventricle/aorta mask | Label as measured-ROI pilot |
| Tracks allow shared particles/gaps | Identity and crossing uncertainty | Preserve IDs/gaps; report QC and provenance |
| Existing `traj` summary is inconsistent | Wrong counts/ages | Read main arrays directly |
| Existing Eulerian z-grid excludes many points | Bad regional maps | Build age grid from ROI/trajectory bounds |
| Large arrays | Memory pressure | Read only `trajid,time,pos`; stream outputs where practical |

## Open questions

- Validated anatomical inlet/outlet planes and named regions.
- Physiological phase trigger for future data.
- A consecutive acquisition spanning at least 3–5 cycles.
