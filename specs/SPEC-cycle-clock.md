# Spec: cycle-clock

## Objective

Provide a small, dependency-light cardiac clock for Lagrangian event and age
calculations. It must preserve fractional crossing times and explicit cycle
identity.

## Public contract

```python
@dataclass(frozen=True)
class CycleClock:
    period_frames: float
    phase_zero_frame: float = 0.0
    frame_rate: float | None = None

    def phase(self, time): ...
    def cycle_index(self, time): ...
    def normalize(self, duration): ...
```

- `period_frames` and `frame_rate` must be finite and positive.
- `phase_zero_frame` must be finite.
- `phase(t) = ((t - phase_zero_frame) % period_frames) / period_frames`.
- `cycle_index(t) = floor((t - phase_zero_frame) / period_frames)`.
- `normalize(duration) = duration / period_frames`.
- Scalar and array inputs are supported; output shape matches input.

## Project structure

- `aorta_pipeline/washout.py` — implementation with the other washout
  primitives.
- `tests/test_washout.py` — focused unit tests.

## Code style

Use `from __future__ import annotations`, frozen dataclasses, NumPy type hints,
and explicit `ValueError` messages. No pandas dependency.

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

Test scalar/vector phase, phase wrap, negative pre-origin times, cycle index,
normalization, invalid periods, and non-finite values.

## Boundaries

- Always preserve floating-point event time.
- Never infer a physiological phase origin.
- Ask before adding dependencies or changing existing `phasing.py` behavior.

## Success criteria

- Synthetic event times map to exact phase/cycle values.
- Existing `postptv` tests remain green.

## Open questions

None for the constant-period pilot. Beat-to-beat variable periods are out of
scope.
