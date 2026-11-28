# Spec: inlet-residence

## Objective

Convert directed boundary events into first-exit residence-time episodes and
censor-aware summaries stratified by inlet position and entry phase.

## Public contract

```python
def build_residence_episodes(entries, exits, clock, observation_end=None):
    """Return one DataFrame row per observed entry, paired with its first later exit."""

def summarize_residence(episodes, u_bins, phase_bins, v_bins=None):
    """Return count and censor-aware RT summaries per spatial/phase bin."""
```

- Each entry is paired with the first exit for the same trajectory at a later
  time. Re-entry creates a new episode.
- Completed episode: `rt_frames = exit_time - entry_time`,
  `rt_over_t = rt_frames / T`, `censored=False`.
- Uncompleted episode: `rt_over_t=NaN`, `censored=True`, and
  `follow_up_over_t=(last_contiguous_observation-entry_time)/T`.
- Excessive trajectory gaps break continuity and censor open episodes with
  `censor_reason="observation_gap"`.
- Entries after an explicit observation end are excluded.
- Entries without observed domain entry are not manufactured.
- Summary output includes `n_entries`, `n_completed`, `n_censored`, completed-RT
  quantiles labeled conditional, and Kaplan–Meier median where estimable.
- If inlet-plane coordinates are unavailable, `u/v` remain missing and the
  summary is phase-only.
- Empty inputs return a typed zero-row summary with stable CSV columns.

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

Test first-exit pairing, repeated entries, no-exit right censoring,
observation-end censoring, phase wrap, bin assignment, and simple known RT
distributions.

## Boundaries

- Never treat track end or extension failure as an anatomical exit.
- Never report completed-only means without censoring counts and a clear label.
- Ask before adding competing-risk or recurrent-event models.

## Success criteria

Synthetic episodes recover exact `RT/T`; censored episodes retain finite
follow-up and are not assigned false exit times.

## Open questions

The pilot has no 2-D inlet plane, so inlet-position bins are deferred.
