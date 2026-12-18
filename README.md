# loxiax

**Differentiable, GPU-accelerated Jones calculus in JAX.**

*Loxia* is the crossbill genus, birds with crossed bill tips, like crossed polarisers.
The *x* is for JAX.

loxiax computes polarised light propagation through stacks of optical elements:
retarders, polarisers, rotators, twisted nematic and cholesteric liquid-crystal layers,
and arbitrary director profiles. Everything is a pure JAX function or a JAX pytree, so you
can `jit`, `grad` and `vmap` through whole optical systems, on CPU or GPU. The only
dependency is `jax`.

```bash
pip install -e .            # from a checkout
pip install -e ".[dev]"     # + matplotlib, optax, pytest, ruff
```

## Quick start

```python
import jax, jax.numpy as jnp
import loxiax as lx
lx.enable_x64()                      # optional, recommended for long stacks

wl = jnp.linspace(0.40, 0.70, 301)   # wavelengths in micrometres

# Polariser -> three half-wave plates (designed for 550 nm) -> crossed analyser
structure = (lx.Polarizer(0.0)
             >> lx.RetarderStack(angles=jnp.deg2rad(jnp.array([10., 40., 70.])),
                                 retardance=jnp.pi, wl0=0.55)
             >> lx.Polarizer(jnp.pi / 2))

result = lx.Propagator()(structure, wl, E_in=lx.fields.horizontal())
result.intensity          # (301,) transmission spectrum
# with E_in the default solver carries only the field (result.J is None);
# use lx.Propagator(solver="scan") to also get the full Jones matrix
print(structure.describe())  # layers, slice counts, batch shapes
```

### Gradients with respect to anything

Layers and structures are pytrees, so gradients come back with the same shape as the
object:

```python
prop = lx.Propagator()

def loss(structure):
    return -jnp.mean(prop(structure, wl, E_in=lx.fields.horizontal()).intensity)

grads = jax.grad(loss)(structure)      # a Structure holding d(loss)/d(parameter)
grads[1].angles                         # gradient w.r.t. the three plate angles
```

Or differentiate a function of plain arrays (see `examples/02_optimize_achromatic_rotator.py`).

### Materials and liquid crystals

Optical properties live in material objects, separate from geometry:

```python
e7 = lx.Uniaxial(no=lx.Cauchy(1.50, 0.004), ne=lx.Cauchy(1.69, 0.010))

tn  = lx.TwistedNematic(thickness=5.0, material=e7, twist_angle=jnp.pi / 2)  # exact
clc = lx.CLC(thickness=10.0, pitch=0.35, material=e7, handedness=+1,
             slices=600)  # Berreman/DTMM slice the helix: keep <= 22.5 deg per slice
cell = lx.LCLayer.from_profile(5.0, e7,
                               tilt_fn=lambda z: 0.3 * jnp.sin(jnp.pi * z / 5.0),
                               twist_fn=lambda z: jnp.pi / 2 * z / 5.0, n_slices=200)
# director fields with the component axis first: (3, nx, ny, nz)
x = jnp.linspace(0, 2 * jnp.pi, 32, endpoint=False)
X, Y, Z = jnp.meshgrid(x, x, jnp.linspace(0, 1, 20), indexing="ij")
director = jnp.stack([jnp.cos(X), jnp.sin(X), 0.3 * jnp.sin(jnp.pi * Z)])
layer = lx.LCLayer.from_director(director, thickness=5.0, material=e7)
plate = lx.Waveplate.from_material(thickness=2.0, material=e7, angle=0.3)
```

Indices are numbers or dispersion models (`lx.Cauchy`, `lx.Sellmeier`, `lx.Tabulated`, or
your own `lx.Dispersion` subclass), and their coefficients are differentiable.

### Reflection and diffraction

```python
# Bragg reflection of a cholesteric (Jones calculus cannot do this)
r = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6))(clc, wl, lx.fields.right_circular())
r.reflectance, r.intensity                   # R and T, R + T = 1 for lossless media

# polarised microscopy of a texture on a grid (last two batch axes = x, y), with diffraction
E = lx.Propagator(lx.DTMM(dx=0.1))(lx.crossed_polarizers(layer), 0.55,
                                   lx.fields.horizontal()).E_out          # (32, 32, 2)
image = lx.analysis.intensity(lx.diffraction.lowpass(E, na=0.4, dx=0.1, dy=0.1, wl=0.55))
```

### Polarised optical microscopy

`lx.Microscope` models a polarising microscope in the spirit of nemaktis: Köhler
illumination over the condenser aperture (incoherent plane waves at any angle), the sample
(DTMM or BPM), an objective with finite aperture and adjustable focus, an optional
compensator and the analyser, and colour images from the spectrum:

```python
mic = lx.Microscope(lx.DTMM(dx=0.2), polarizer=0.0, analyzer=jnp.pi / 2,
                    condenser_na=0.2, condenser_rings=1,  # 7 illumination directions
                    objective_na=0.4, focus=-2.5)          # focus 2.5 um into the sample
wl = jnp.linspace(0.40, 0.70, 7)
img = mic(layer, wl)                     # img.intensity: (7, 32, 32), 1 = all the light
rgb = img.rgb(illuminant=lx.color.blackbody(wl, 3200.0))  # (32, 32, 3), white-balanced
red_plate = lx.replace(mic, compensator=lx.Waveplate(55.0, 0.01, 45 * lx.deg))  # 550 nm
```

Colour uses the tabulated CIE observers (1931 2° by default, or `observer="CIE 1964 10"`),
Bradford white balance to the lamp, and sRGB, Display P3 or Rec. 2020 output. To compare
with a real camera, simulate it from its spectral sensitivities, and hand spectra to
[colour-science](https://www.colour-science.org) when you need anything else:

```python
p3 = img.rgb(space="Display P3", illuminant="A")          # wider gamut, CIE illuminant A
sensitivities = jnp.ones((wl.size, 3))                   # your camera's (n_wl, 3) curves
cam = img.camera_rgb(sensitivities)                      # linear camera RGB, white = 1
# with colour-science installed (pip install loxiax[colour]):
#   cam = img.camera_rgb("Nikon 5100 (NPL)")             # its measured sensitivities
#   lamp = lx.color.from_colour("FL2", wl)                # any of its lamps or observers
#   spectra, shape = img.to_colour()                      # spectral image, wavelength last
#   XYZ = colour.msds_to_XYZ(spectra, method="Integration", shape=shape)
#   sd = img.to_colour(pixel=(16, 16))                    # one pixel's SpectralDistribution
```

`polarizer=None` is unpolarised light and `analyzer=None` removes the analyser. The image
is differentiable with respect to the sample, the polariser and analyser angles, the
compensator and the focus, so textures can be fitted to measured micrographs.
`examples/08_microscope.py` renders disclinations with and without a red plate.

### Circular (or any) polarisation basis

```python
E_in = lx.fields.from_circular(0.8, 0.6j)           # convert at the edges...
a = lx.fields.to_circular(result.E_out)              # ...loxiax works in (x, y) inside
full = lx.Propagator(solver="scan")(structure, wl)   # keep the full matrix (no E_in)
J_rl = lx.fields.matrix_to_circular(full.J)          # Jones matrix in the (R, L) basis
```

### Rotation, sweeps and fields inside

```python
plate.rotated(0.4)                          # rotate any layer...
stage_angles = jnp.deg2rad(jnp.array([0.0, 22.5, 45.0]))
structure.rotated(stage_angles)             # ...or a whole structure (array = sweep)
layer.rotated(stage_angles[:, None, None])  # sweeps over a texture need axes for (nx, ny)
res = lx.Propagator(inside=True)(cell, 0.55, lx.fields.horizontal())
res.inside_fields()                         # field after every slice
```

## Design

| tier | what | where |
|---|---|---|
| functional | pure jitted functions: matrices, products, Stokes/Mueller, LC, colour | `loxiax.core` |
| objects | materials, `Layer`s, `Structure` (pytrees), solvers, `Propagator`, `Result` | `loxiax` |

* **Materials** (`Uniaxial`, `Isotropic`) hold indices and the dielectric tensor.
* **Layers** produce Jones matrices at a *scalar* wavelength. Array parameters are batch
  axes (sweeps, pixels). Single elements implement `matrix(wl)`; multi-slice layers
  implement `slice_params()` and `slice_matrix(p, wl)`, and the slice count is read from
  the arrays. `Stacked(layer, per_slice=("angle",))` makes any layer a stack.
* **Structure** orders layers (the first entry is met first; `a >> b >> c` works).
* **Solvers** evaluate a structure at one wavelength; the **Propagator** maps a solver over
  wavelengths (`vmap`, or `lax.map` with `chunk`), compiles it and packages a `Result`.

| solver | how | best for |
|---|---|---|
| `JonesScan(mode="field")` / `"scan_vector"` | `lax.scan` carrying the field | one input polarisation (auto default with `E_in`) |
| `JonesScan()` / `"scan"` | `lax.scan` carrying the matrix | full matrix; lowest memory (slices built on the fly) |
| `JonesTree()` / `"tree"` | pairwise products, log2 N rounds | many slices on GPU |
| `JonesAssociative()` / `"associative"` | `lax.associative_scan` | all prefix matrices on GPU |
| `Berreman(n_in, n_out, angle)` / `"berreman"` | 4x4 transfer matrices | reflection, interference, oblique incidence, CLC Bragg bands |
| `DTMM(dx)` | split-step: local transfer + angular-spectrum diffraction (isotropic mean medium) | textures where diffraction matters, wide angles; fastest field solver |
| `BPM(dx)` | split-step: local transfer + paraxial *anisotropic* diffraction (Crank-Nicolson) | tilted directors: walk-off and anisotropic diffraction |
| `RayTracer(dx)` | Hamiltonian o/e rays, ray-tube amplitudes, coherent deposit | large, thick, slowly varying samples (geometric optics) |

`JonesScan(remat=True)` recomputes slice matrices in the backward pass to save memory.
Any scan solver records the state after every slice with `Propagator(inside=True)`.
Berreman, DTMM, BPM and the ray tracer need layers made of materials (`LCLayer`, `TwistedNematic`, `CLC`,
`IsotropicLayer`); ideal elements such as polarisers may sit before or after that stack.
Further physics plugs in as new `Solver` classes.

### Batch axes (sweeps, pixels)

Every array parameter adds batch axes, combined numpy-style (aligned from the right):

| result | axes |
|---|---|
| `Result.J` | `(*wl.shape, *batch, 2, 2)` |
| `Result.E_out` | `(*wl.shape, *batch, 2)` |
| `Result.inside` | `(*wl.shape, n_slices, *batch, ...)` |

* A layer's batch shape is the broadcast of its array parameters. LC profiles
  `(n_slices, nx, ny)` give batch `(nx, ny)`; grid solvers (DTMM, BPM, RayTracer) treat the
  last two batch axes as the `(nx, ny)` grid.
* To sweep a parameter over a texture, give the sweep its own leading axis and leave room for
  the grid: `angles[:, None, None]` gives batch `(n_angles, nx, ny)`.
* `structure.describe()` prints the batch shape of every layer.

Output axes: wavelength first (shape of `wl`), then the structure's batch axes.

## Performance on GPUs

Measured with `benchmarks/gpu_report.py` on two machines, one with an RTX 4080 SUPER and
one with an RTX 5060 Laptop GPU; times in ms, float32, each GPU against the CPU of the same
machine.

| case | CPU | RTX 4080 SUPER | CPU | RTX 5060 Laptop GPU |
|---|---|---|---|---|
| Jones, texture 128x128 px x 100 slices x 8 wl | 420 | **1.5** (288x) | 595 | **5.2** (115x) |
| gradient of the same | 1340 | **16** (84x) | 1558 | **22** (70x) |
| Jones, 1 column x 8192 slices x 64 wl, tree | 7.5 | **0.97** (8x) | 11.6 | 12.4 |
| Berreman, CLC 400 slices x 201 wl | 281 | **9.4** (30x) | 379 | **116** (3x) |
| DTMM, 64x64x40 | 35 | **1.8** (19x) | 49 | **8.8** (6x) |
| BPM, 64x64x40 | 287 | **89** (3x) | | |
| RayTracer, 64x64x40 | 1190 | **33** (36x) | 1588 | **81** (20x) |
| Microscope (DTMM), 128x128x8, 7 directions x 16 wl | 490 | **7.9** (62x) | | |
| Microscope (BPM), 32x32x20, 7 directions x 2 wl | 431 | **85** (5x) | | |

* GPUs pay off when there are many independent columns (pixels x wavelengths). Small
  problems that take ~1 ms on a CPU stay faster there (each GPU call has a fixed cost of
  ~1 ms or more).
* A sequential scan over a long single column is slow on a GPU (one kernel per slice).
  `solver="auto"` therefore picks the log-depth `JonesTree`/`JonesAssociative` on GPUs for
  long stacks with few columns, and `Berreman` multiplies with a tree on GPUs.
* Use float32 on consumer GPUs (they run float64 at 1/64 rate): results agree with the CPU
  to ~1e-5, and textures and rays are 5-9x faster than in float64.
* loxiax always multiplies matrices in full float32 precision (no TF32), so GPU float32
  results match CPU float32.
* `lx.Propagator(device="auto")` runs small Jones problems on the CPU and the rest on the
  GPU, so one script is fast for both.
* `lx.enable_cache()` keeps compiled programs on disk: the second run of a script or
  notebook skips most of the compile time (2.9 s -> 0.7 s for a small BPM case).
* BPM solves each step with a fixed number of GMRES steps (`krylov`, 8 in float32, 12 in
  float64), so the GPU never waits for convergence checks; `Result.residual` reports the
  accuracy and a warning is raised if it is poor. That made BPM 3x faster on the RTX 4080
  SUPER (89 vs 260 ms) and 2-3x faster on CPUs than the adaptive solver (`krylov=None`). BPM
  is still the least GPU-friendly solver (many small FFTs per step); it gains most when a
  call carries more work, e.g. the microscope's illumination directions.
* `JonesScan` does 8 slices per GPU step (`unroll="auto"`): 9x faster than one slice per
  step for an 8192-slice column on the RTX 4080 SUPER, 17x on the RTX 5060 Laptop GPU.

## Conventions and units

* Lengths in **micrometres**, angles in **radians** (from +x toward +y). Unit constants
  help: `550 * lx.nm == 0.55`, `45 * lx.deg == pi / 4`. The `Propagator` warns when
  wavelengths look like nanometres.
* Wikipedia "Jones calculus" conventions: `exp(i(kz - wt))`, retarder angle = fast axis
  with global phase `exp(-i eta/2)`, right-circular = `(1, -i)/sqrt 2`. Details and the
  full list in [CONVENTIONS.md](CONVENTIONS.md); every convention is pinned by tests.

## Scope

* **Jones solvers:** fully polarised, coherent light at normal incidence, no multiple
  reflections, no diffraction. Cholesterics show waveguiding and optical rotation but not
  Bragg reflection.
* **Berreman:** exact for stratified media and plane waves (any angle), including all
  reflections; no lateral variation.
* **DTMM (2x2):** lateral variation and diffraction at normal incidence through an
  isotropic mean medium (no walk-off); reflections neglected.
* **BPM:** lateral variation with local anisotropic diffraction and walk-off; paraxial
  (beams within about +/-20 degrees); reflections neglected.
* **RayTracer:** geometric optics (texture scale much larger than the wavelength),
  adiabatic polarisation following (Mauguin regime), no diffraction.

`examples/07_solver_comparison.py` runs all four field solvers on one texture. Grid solvers
use periodic boundaries in x and y: keep localised beams away from the edges
(`lx.fields.gaussian_beam` makes one).
* Partially polarised light via coherency matrices and Mueller matrices.

* **Microscope:** tilted illumination enters through the solvers' diffraction step (exact
  Bloch offsets); the local birefringence of each slice is evaluated at normal incidence
  (DTMM) or paraxially (BPM), so retardation errors grow as NA^2: fine for condenser
  apertures up to about 0.3.

Roadmap: 4x4 DTMM (reflection microscopy), exact oblique local matrices for wide
condenser apertures (conoscopy), RCWA for periodic textures, Gaussian-beamlet tracing.

## Acknowledgements and citing

loxiax is inspired by [nemaktis](https://nemaktis.readthedocs.io) by Guilhem Poy and
Slobodan Žumer (diffractive transfer-matrix backend by Andrej Petelin and Alex Vasile): the
idea of several propagation methods side by side and the microscope model follow it. loxiax
is an independent JAX implementation and contains no nemaktis code.

If you publish results computed with loxiax, please cite loxiax itself ([CITATION.cff](CITATION.cff),
or "Cite this repository" on GitHub) and the papers of the methods you used:

* Jones calculus: R. C. Jones, *J. Opt. Soc. Am.* **31**, 488 (1941)
* `Berreman`: D. W. Berreman, *J. Opt. Soc. Am.* **62**, 502 (1972)
* `DTMM`: A. Petelin, *dtmm* (software), [doi:10.5281/zenodo.4266242](https://doi.org/10.5281/zenodo.4266242)
* `BPM`: G. Poy and S. Žumer, *Opt. Express* **28**, 24327 (2020),
  [doi:10.1364/OE.400984](https://doi.org/10.1364/OE.400984)
* `RayTracer`: G. Poy and S. Žumer, *Soft Matter* **15**, 3659 (2019),
  [doi:10.1039/C8SM02448K](https://doi.org/10.1039/C8SM02448K)
* `Microscope`: both nemaktis papers above

[docs/references.md](docs/references.md) has the full list (analytic twisted nematics,
numerical methods, colour standards, software) and which part of loxiax uses each.

## License

loxiax is free software: you can redistribute it and/or modify it under the terms of the
GNU Lesser General Public License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE)
(LGPLv3) and [COPYING](COPYING) (GPLv3, which the LGPL builds on).

## Development

```bash
pytest -q                          # full suite, float64
pytest -q -m "not slow"            # quick run
LOXIAX_X64=0 pytest -q             # float32 (the GPU default)
ruff check .
python benchmarks/bench_propagate.py
python benchmarks/gpu_report.py    # CPU vs GPU report (needs JAX with GPU support)
```

More: [docs/recipes.md](docs/recipes.md) (copy-paste tasks, tested),
[AGENTS.md](AGENTS.md) (rules and pitfalls for contributors and AI assistants).
