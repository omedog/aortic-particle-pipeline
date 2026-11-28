# Spec: regional-age

## Objective

Assign global particle age normalized by cardiac period and summarize the ages
of particles currently inside each region.

## Public contract

```python
def assign_particle_age(trajid, time, entries, clock, inside=None):
    """Return a DataFrame of per-sample age/T, cycle, phase, and censoring flags."""

def summarize_regional_age(samples, region_id, n_phase_bins):
    """Return count/age statistics by region, cycle, and phase bin."""
```

- Age origin is the most recent observed domain entry.
- `age_over_t=(time-entry_time)/T`; re-entry resets age.
- Inside samples before the first observed entry are `NaN` and
  `left_censored=True`.
- Excessive gaps start a new continuity group; age remains unknown until a new
  observed entry in that group.
- Outside samples are excluded from regional statistics.
- `n_particles` counts all unique inside tracking IDs, including left-censored
  particles; only age statistics require exact age.
- Summary variables: `n_samples`, `n_particles`, `n_left_censored`,
  `age_mean`, `age_std`, `age_min`, `age_max`.
- Region identifiers are arbitrary hashable labels supplied by the caller.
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

Test exact age, phase/cycle wrap, re-entry reset, left censoring, outside
exclusion, multiple regions, and count-weighted summaries.

## Boundaries

- Never assign age zero merely because a track begins inside the domain.
- Never reset age on transitions between subregions.
- Ask before adding anatomical mask interpolation or volume weighting.

## Success criteria

Synthetic particles have exact `age/T`; initial particles remain explicitly
left-censored rather than contaminating exact age maps.

## Open questions

Named anatomical regions and volume-weighting require future geometry.
