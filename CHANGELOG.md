# Changelog

## 0.5.0

### New

- **Polarised optical microscope** (`lx.Microscope`, `lx.Micrograph`): Köhler illumination
  (condenser aperture sampled with plane waves, summed incoherently), polariser or
  unpolarised light, the sample through DTMM or BPM, an objective with finite NA and
  adjustable focus, an optional compensator (e.g. a first-order red plate) and the analyser.
  Spectral images, colour images and camera images; differentiable with respect to the
  sample, the polariser and analyser angles, the compensator and the focus. See
  `examples/08_microscope.py`.
- **Tilted illumination** in DTMM and BPM: `solve(..., k_parallel=(kx0, ky0))` propagates
  a plane wave at any angle on the periodic grid; `lx.diffraction.propagate` and `lowpass`
  take `k_parallel` too.
- **Accurate colour** (`lx.color`): tabulated CIE 1931 2° (default) and CIE 1964 10°
  observers, illuminants D65, A and E, `blackbody(wl, T)`, chromatic adaptation (Bradford,
  CAT02, CAT16, Von Kries), sRGB, Display P3 and Rec. 2020 output, and camera RGB from
  spectral sensitivities (`Micrograph.camera_rgb`).
- **colour-science interop** (optional extra `loxiax[colour]`): `lx.color.from_colour`
  imports its observers, illuminants, light sources and camera sensitivities;
  `lx.color.to_colour`, `to_colour_image` and `Micrograph.to_colour()` export spectra and
  spectral images.
- `Propagator(device=...)`: `"auto"` runs small Jones problems on the CPU when the default
  device is a GPU.
- `lx.enable_cache()`: keep compiled programs on disk between runs (opt-in).
- `BPM(krylov=..., cycles=...)` and `Result.residual` (worst GMRES residual).
- `JonesScan(unroll=...)`, `Propagator(chunk="auto")`, `Structure.describe()`,
  `lx.fields.gaussian_beam`, unit constants `lx.nm`, `lx.um`, `lx.mm`, `lx.deg`, `lx.rad`.
- `Berreman` accepts dispersion models for `n_in` / `n_out`.
- `benchmarks/gpu_report.py`: CPU vs GPU benchmarks and the test suite in both precisions.
- Acknowledgement of nemaktis and the references behind each method: README "Acknowledgements
  and citing", `docs/references.md`, and a References section in each solver module.

### Faster

- On GPUs, `solver="auto"` uses log-depth products (`JonesTree` / `JonesAssociative`) for
  long stacks with few columns, `Berreman(product="auto")` multiplies with a tree, and
  `JonesScan` does several slices per GPU step. Measured on an RTX 4080 SUPER: textures up
  to 290x faster than the CPU, Berreman 30x, the microscope with DTMM 60x.
- BPM solves each step with a fixed number of preconditioned GMRES steps: 2-4x faster on
  CPUs and GPUs (`krylov=None` keeps the adaptive solver).
- Explicit 2x2 products (about 2x faster for pixel batches), a ray tracer about 2x faster,
  and equal `Propagator`s share compiled code.

### Changed

- All matrix products run in full float32 precision, so GPU results match the CPU (JAX's
  default on recent NVIDIA GPUs is TF32).
- Colour images use the tabulated CIE observer and Bradford white balance by default, so
  colours shift slightly.
- `Tabulated` dispersion returns nan outside its data range by default.
- BPM reports unconverged solves with a `RuntimeWarning` at the call, from `Result.residual`.

### Fixed

- Importing colour-science through loxiax no longer leaves its placeholder modules (a
  mock `matplotlib` when matplotlib is missing) in `sys.modules`.
- nan/inf gradients for `Polarizer` with `extinction=0` and for directors at zero length or
  homeotropic alignment.
- BPM's reference index is computed per sample, so batch members no longer affect each other.
- Ray-tracer amplitudes are capped at caustics instead of becoming inf.
- Twisted layers sliced too coarsely for the dielectric solvers lost the CLC Bragg band; the
  Propagator now warns above 22.5° of twist per slice.
- `inside=True` gives the same result layout on every backend.
- A hang with older JAX in BPM's convergence warning.
- Clearer errors and validation for misshapen inputs and invalid settings.

## 0.4.0

- **BPM solver** (`lx.BPM`): vectorial beam propagation with *local* anisotropic diffraction
  and walk-off (paraxial operator with Ez eliminated; spectral derivatives; Crank-Nicolson
  solved by FFT-preconditioned GMRES; unitary, so power is conserved). Validated against
  crystal-optics walk-off and Gaussian beam theory.
- **Ray tracer** (`lx.RayTracer`): Hamiltonian o/e rays with `z` as the evolution variable
  (RK4, `jax.grad` of the dispersion function), smooth Catmull-Rom interpolation of the
  dielectric tensor, ray-tube amplitudes from forward-mode Jacobians, adiabatic polarisation
  transport with a carried director, and a phase-aware coherent deposit to the grid. Agrees
  with BPM to ~1-2 % on smooth textures and conserves power.
- Kernels `core.bpm` and `core.raytrace` (including a general `integrate(H, ...)` for any
  Hamiltonian).
- **Fix:** DTMM now keeps the absolute propagation phase, as documented (it was relative to
  the layer's mean index).
- Example 07 compares Jones, DTMM, BPM and the ray tracer.

## 0.3.0

- **Berreman 4x4 solver** (`lx.Berreman`): exact plane-wave solution of stratified anisotropic
  media with reflection, interference, oblique incidence (angle sweeps as a batch axis) and
  cholesteric Bragg bands. `Result.J_r`, `E_r`, `reflectance`, `reflectance_for`.
- **DTMM solver** (`lx.DTMM`): 2x2 diffractive transfer-matrix method for laterally varying
  samples on a grid (local transfer matrices + exact angular-spectrum diffraction).
- **Dielectric layer protocol**: `has_dielectric`, `dielectric_params`, `dielectric_slice`,
  `slice_thickness`; implemented by `LCLayer`, `TwistedNematic`, `CLC`, `Rotated` and the
  new `IsotropicLayer`.
- **Kernels**: `core.berreman`, `core.dielectric` (closed-form forward matrix from any
  dielectric tensor), `core.diffraction` (`propagate`, `lowpass`).
- **Basis helpers** in `lx.fields`: `from_circular`, `to_circular`, `matrix_to_circular`,
  `matrix_from_circular`, general `to_basis`/`from_basis`/`matrix_to_basis`,
  `coherency_to_basis`, and `reflected_frame`.
- Examples 05 (cholesteric Bragg band) and 06 (DTMM vs Jones).

## 0.2.0

Restructured before adding new solvers. Breaking changes:

- **Solvers.** Product methods are now `Solver` classes (`JonesScan`, `JonesTree`,
  `JonesAssociative`) in `loxiax.solvers`. `Propagator(method=...)` became
  `Propagator(solver=...)`, which takes a name or an instance; `remat`/`lazy` moved onto
  `JonesScan`. The products work for any matrix size `k`.
- **Materials.** LC layers take a `material=lx.Uniaxial(no, ne)` instead of loose `no`/`ne`.
  `Waveplate.from_material`, `Uniaxial.dn` (birefringence as a dispersion model) and
  `Uniaxial.epsilon` (dielectric tensor) added. Plain Python functions are rejected as
  indices with a clear error; subclass `lx.Dispersion` for custom models.
- **Slice protocol.** Layers implement either `matrix(wl)` or
  `slice_params()` + `slice_matrix(p, wl)`; `n_slices` is inferred from array shapes.
  `LCLayer` no longer takes `n_slices`. `Stacked(layer, n=...)` became
  `Stacked(layer, per_slice=("field", ...))`.
- **Rotation.** `Rotated(layer, angle)`, `layer.rotated(angle)` and
  `structure.rotated(angle)` rotate anything, including multi-slice layers.
- **Fields inside.** `return_partials`/`partial_fields` became `inside=True` /
  `Result.inside_fields()`. Scan solvers record the state after every slice directly
  (O(N), no prefix matrices).
- **Smaller.** `Structure.layers` is a tuple; layers require a scalar wavelength;
  `Result` keeps `E_in` so `.intensity` works with matrix solvers; `ArrayLike` type hints
  and a `py.typed` marker; `scaled_retardance` moved to `loxiax.core`.

## 0.1.0

First version: functional core, layers, structures, propagator, LC layers, dispersion,
colour, tests and examples.
