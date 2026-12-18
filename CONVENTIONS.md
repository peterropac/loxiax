# Conventions

loxiax follows the conventions of Wikipedia's
[Jones calculus](https://en.wikipedia.org/wiki/Jones_calculus) article, which follows
E. Hecht, *Optics*, 5th ed. (Pearson, 2017); the calculus itself is R. C. Jones, *J. Opt.
Soc. Am.* **31**, 488 (1941). Each item below is checked by `tests/test_conventions.py`.

## Units

* All lengths in **micrometres (um)**: wavelength, thickness, pitch, grid spacing.
  550 nm is `0.55`.
* Dispersion models take wavelength in um (Cauchy `B` in um^2, Sellmeier `C` in um^2).
* Angles in **radians**.

## Phase and handedness

* A plane wave travelling along +z is `E = (Ex, Ey) exp(i(kz - wt))`. An increase in
  phase is a retardation (delay).
* Normalised Jones vectors (first component real):

  | state | vector |
  |---|---|
  | horizontal H | `(1, 0)` |
  | vertical V | `(0, 1)` |
  | diagonal D | `(1, 1)/sqrt 2` |
  | anti-diagonal A | `(1, -1)/sqrt 2` |
  | right circular R | `(1, -i)/sqrt 2` |
  | left circular L | `(1, i)/sqrt 2` |

  With `exp(i(kz - wt))`, R rotates clockwise as seen by a receiver looking back toward the
  source (Jones's viewpoint).
* Stokes: `S0 = |Ex|^2 + |Ey|^2`, `S1 = |Ex|^2 - |Ey|^2`, `S2 = 2 Re(Ex* Ey)`,
  `S3 = 2 Im(Ex Ey*)`. R has `S3 = +1` (positive S3 is right-handed).

## Elements

* Angles are measured from +x toward +y.
* Rotation: `J(theta) = R(-theta) J0 R(theta)`, `R(theta) = [[cos, sin], [-sin, cos]]`.
* Linear retarder, **fast** axis at `theta`, relative retardation `eta`:

  ```
  exp(-i eta/2) [[cos^2 + e^{i eta} sin^2,  (1 - e^{i eta}) cos sin],
                 [(1 - e^{i eta}) cos sin,  sin^2 + e^{i eta} cos^2]]
  ```

  The global phase `exp(-i eta/2)` is kept. A negative `eta` makes `theta` the slow axis.
* `Retarder`, `HalfWavePlate`, `QuarterWavePlate`: `angle` is the fast axis.
* `Waveplate(thickness, dn, angle)` and LC layers: `angle`/twist is the optic
  (extraordinary) axis, which is the slow axis for `dn = ne - no > 0`.
* Linear polariser at `theta`: `[[cos^2, cos sin], [cos sin, sin^2]]`.
* Homogeneous circular polariser (`CircularPolarizer(+1)`): `1/2 [[1, i], [-i, 1]]`,
  which passes R.
* Rotator by `rho`: turns linear polarisation from +x toward +y, `R(-rho)`.

## Liquid crystals

* `tilt`: director angle out of the xy-plane (0 planar, pi/2 homeotropic).
* `twist`: in-plane azimuth of the director from +x toward +y.
* `n_eff = no ne / sqrt(ne^2 sin^2(tilt) + no^2 cos^2(tilt))`.
* `CLC(handedness=+1)` is a right-handed helix: twist increases with z.
* The common propagation phase `exp(i k no d)` is omitted.

## Order and shapes

* A `Structure` lists layers in the order light meets them; the total matrix is
  `M_N ... M_2 M_1`.
* Jones vectors `(..., 2)`, matrices `(..., 2, 2)`. Propagator outputs put the wavelength
  axes first, then the structure's batch axes.
* Layers and solvers receive a **scalar** wavelength (built-in layers raise otherwise); the
  Propagator maps over wavelengths.
* Multi-slice parameters (LC tilt/twist profiles, `Stacked` per-slice fields) have the slice
  axis first, then spatial axes.

## Bases

* loxiax works in the Cartesian (x, y) basis internally. `lx.fields.from_circular`,
  `to_circular` and `matrix_to_circular` convert at the edges, with
  `U = [R L] = 1/sqrt 2 [[1, 1], [-i, i]]`; `to_basis`/`from_basis` take any basis matrix.
* Berreman uses the (p, s) basis of the plane of incidence (xz); at normal incidence p = x and
  s = y. Its transmission matrix is flux-normalised (`|J E|^2` is the transmittance).
* Reflected fields (`Result.E_r`, `J_r`) are in lab (x, y) components. A reflected beam
  travels the other way, so its handedness, seen from its own direction, is opposite to what
  the lab components suggest. `lx.fields.reflected_frame(E_r)` flips y so that labels and S3
  refer to the reflected beam itself.

## Phases

* Jones layers omit common propagation phases (`exp(i k n d)` shared by both
  polarisations).
* Berreman, DTMM, BPM and the ray tracer keep absolute phases (needed for interference and
  diffraction).
* Field solvers on a grid (DTMM, BPM, RayTracer) use periodic boundaries; pixel ``j`` sits at
  ``x = j dx``.

## Other conventions

Some references (e.g. Collett) use `exp(i(wt - kz))`. Converting complex-conjugates
vectors and matrices: `loxiax.core.conventions.to_opposite_phase_convention` and
`from_opposite_phase_convention`.
