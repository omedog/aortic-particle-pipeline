# Washout Analysis Tasks

## Phase 2: Aortic washout core

- [x] Task 3: Implement `CycleClock` and `Plane` with focused tests.
  - Acceptance: exact phase/cycle/normalization; validated plane basis.
  - Verify: `PYTHONPATH=../postptv uv run --no-project --with pytest --with numpy --with pandas --with scipy --with pyarrow --with pyvista --with zarr python -m pytest tests/test_washout.py -q -p no:cacheprovider`.
  - Files: `aortic-particle-pipeline/aorta_pipeline/washout.py`, `tests/test_washout.py`.
- [x] Task 4: Implement directed crossing-event extraction with focused tests.
  - Acceptance: interpolated 3D events, direction, provenance, no tangent false positives.
  - Verify: focused tests and Ruff.
  - Files: `aortic-particle-pipeline/aorta_pipeline/washout.py`, `tests/test_washout.py`.
- [x] Task 5: Implement first-exit episodes and censor-aware summaries.
  - Acceptance: exact RT/T, first subsequent exit, finite censored follow-up.
  - Verify: focused tests and Ruff.
  - Files: `aortic-particle-pipeline/aorta_pipeline/washout.py`, `tests/test_washout.py`.
- [x] Task 6: Implement global age assignment and regional summaries.
  - Acceptance: exact age/T, re-entry reset, left-censored NaN, region/cycle/phase counts.
  - Verify: focused tests and Ruff.
  - Files: `aortic-particle-pipeline/aorta_pipeline/washout.py`, `tests/test_washout.py`.

## Checkpoint: Aortic core

- [x] Aortic focused tests pass.
- [x] Changed files pass Ruff.
- [x] Existing `postptv` helpers are reused where appropriate.
- [ ] Human reviews the aortic washout API.

## Phase 3: Aortic integration

- [x] Task 7: Add RunStore/ROI input adapter and vectorized ROI events.
  - Acceptance: reads main RunStore arrays; detects interpolated ROI entry/exit; flags gaps.
  - Verify: synthetic integration tests.
  - Files: `aortic-particle-pipeline/aorta_pipeline/washout.py`, `tests/test_washout.py`.
- [x] Task 8: Add outputs, manifest, and opt-in CLI/config wiring.
  - Acceptance: `washout` stage writes all specified products and provenance.
  - Verify: CLI smoke test and focused tests.
  - Files: `aorta_pipeline/washout.py`, `cli.py`, `settings/default.json`, `README.md`.
- [x] Task 9: Add synthetic integration tests and documentation.
  - Acceptance: exact synthetic RT/age, censoring QC, documented limitations.
  - Verify: full aortic suite with local postptv and Ruff.

## Checkpoint: Integration

- [x] Full aortic suite passes with local `postptv`.
- [x] Cross-repo smoke test passes.
- [x] Changed files pass Ruff.

## Phase 4: wp1 pilot

- [x] Task 10: Run one-cycle pilot in a separate output directory.
  - Acceptance: raw data unchanged; all outputs and manifest created.
  - Verify: output existence and manifest checks.
- [x] Task 11: Verify counts, censoring, phase coverage, and age-grid support.
  - Acceptance: no impossible negative RT/age; phase bins and left censoring reported.
  - Verify: independent QC script.
- [x] Task 12: Write pilot QC report with limitations.
  - Acceptance: states ~1.17 cycles, ROI boundary, no inlet plane, identity/gap caveats.
  - Verify: report matches manifest and output counts.
