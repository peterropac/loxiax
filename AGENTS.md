# AGENTS.md: working on loxiax

Short rules for contributors and AI coding assistants. Read this before editing or using
the package; it lists the things that are easy to get silently wrong.

## Units and conventions (most bugs start here)

- **Lengths in micrometres** (wavelength, thickness, pitch, grid spacing): 550 nm is `0.55`
  or `550 * lx.nm`. **Angles in radians** (`45 * lx.deg`). The `Propagator` warns about
  wavelengths that look like nanometres.
- Phase convention `exp(i(kz - wt))` (Wikipedia/Hecht). Right-circular is `(1, -i)/sqrt 2`
  and has `S3 = +1`. Full list: `CONVENTIONS.md`, pinned by `tests/test_conventions.py`.
- `Retarder`, `HalfWavePlate`, `QuarterWavePlate`: `angle` is the **fast** axis.
  `Waveplate` and LC layers: `angle`/twist is the **optic (slow, for dn > 0)** axis.
- `Structure` order = the order light meets the layers; total matrix `M_N ... M_1`.

## How evaluation works

- Layers take a **scalar** wavelength. Only the `Propagator` (or `lx.propagate`) maps over
  wavelengths. Output axes: `(*wl.shape, *batch, ...)`.
- Array parameters are **batch axes**, broadcast numpy-style from the right. LC profiles are
  `(n_slices, *spatial)`. To sweep over a texture, add axes: `angles[:, None, None]`.
  `structure.describe()` prints slices and batch shapes.
- Solvers: `"auto"` = `JonesScan` (field mode when `E_in` is given, so `Result.J is None`;
  pass `solver="scan"` for the matrix). Berreman/DTMM/BPM/RayTracer need material layers
  (`LCLayer`, `TwistedNematic`, `CLC`, `IsotropicLayer`); ideal elements only before/after.
- Dielectric solvers always slice `TwistedNematic`/`CLC` with `slices` (default 64): keep
  <= 22.5 deg of twist per slice (a warning tells you). Grid solvers are periodic in x, y.
- Equal `Propagator`s share compiled code; creating one inline is cheap.

## Pytree rules (objects are frozen dataclasses registered with JAX)

- `@lx.pytree_dataclass` fields are differentiable **leaves** unless declared with
  `lx.static_field(...)` (hashable settings: method names, slice counts, handedness).
- **Never transform field values in `__post_init__`**: JAX rebuilds objects with placeholder
  leaves. Validating *static* fields there is fine (`loxiax._pytree.check_choice`).
- Indices are numbers, arrays or `lx.Dispersion` subclasses, never plain functions.
- Solvers are frozen dataclasses but not pytrees; keep their settings hashable.

## Numerics

- Use `loxiax.core._numerics.safe_sqrt / safe_div / safe_norm` wherever an argument can be 0
  (default parameters are differentiable leaves; `sqrt(0)` gives nan gradients).
- Write 2x2 products with `core.matmul2` / `core.matvec2`, not `@` (2-12x faster).
- No module-level `jnp` arrays (they initialise the JAX backend at import): use NumPy.

## Adding things

- **A layer:** subclass `lx.Layer`, decorate with `@lx.pytree_dataclass`, implement either
  `matrix(wl)` or `slice_params()` + `slice_matrix(p, wl)`; for Berreman/DTMM also
  `has_dielectric = True`, `dielectric_slice(p, wl)` and a `thickness` field. Add it to
  `LAYERS` in `tests/test_robustness.py` (finite-gradient check).
- **A solver:** subclass `lx.Solver` (frozen dataclass), implement
  `solve(structure, wl, E_in, inside) -> SolverOutput`; grid solvers start with
  `solvers.base.grid_setup(...)`. Set `uses_dielectric`, `needs_field`, `supports_inside`.
- Record user-visible changes in `CHANGELOG.md` under "Unreleased".
- **New files must be added to git**: a module that is not committed breaks CI
  (`ModuleNotFoundError`) while everything passes locally. When you create files, list them
  at the end of your work.

## Checks before you finish

```bash
ruff check .
pytest -q -m "not slow"        # ~1 min; full suite: pytest -q (~4 min)
LOXIAX_X64=0 pytest -q         # float32
```

`docs/recipes.md` and the README's code blocks are executed by the tests: keep them working.
