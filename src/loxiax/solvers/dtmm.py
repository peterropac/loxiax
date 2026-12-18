"""Diffractive transfer-matrix solver (2x2, transmission) for spatially varying samples.

References
----------
The diffractive transfer matrix method of A. Petelin's dtmm (nemaktis's DTMM backend),
doi:10.5281/zenodo.4266242; here the 2x2 transmission variant, written independently in
JAX. Angular-spectrum propagation: J. W. Goodman, Introduction to Fourier Optics.
Full list: ``docs/references.md``.
"""

import dataclasses

import jax
import jax.numpy as jnp

from ..core import diffraction as Dif
from ..core.dielectric import forward_jones, mean_index
from .base import Solver, SolverOutput, apply_jones, grid_setup, jones_product

__all__ = ["DTMM"]


@dataclasses.dataclass(frozen=True)
class DTMM(Solver):
    """Diffractive transfer-matrix method, 2x2 (transmission-only) variant.

    The sample is a stack of slices sampled on an ``(nx, ny)`` grid with spacings
    ``dx``, ``dy`` (um); the structure's last two batch axes are that grid. Each slice is
    applied with a symmetric split step

        E -> D(dz/2) . V(x, y) . D(dz/2) E,

    where ``V`` is the local forward transfer matrix of the slice's dielectric tensor
    (exact for a homogeneous column, including absolute phase, relative to a mean index
    ``n_bar``) and ``D`` is exact angular-spectrum propagation through the homogeneous
    medium ``n_bar`` (diffraction, not paraxial). With no transverse variation it reduces
    to the Jones/forward-matrix result; fine textures diffract.

    Boundaries are periodic in x and y (FFT): light leaving one edge re-enters at the other,
    so leave a margin around localised beams (see :func:`loxiax.fields.gaussian_beam`).
    Reflections are neglected (a 4x4 variant would add them). The error per slice is
    second order in ``dz``, so slice thick or strongly varying layers finely. Needs an input
    field: a Jones vector (plane wave at normal incidence) or a full field
    ``(..., nx, ny, 2)``. Idealised elements before/after the material stack are applied
    pointwise. Use :mod:`loxiax.core.diffraction` (``propagate``, ``lowpass``) on the output
    to model focusing and an objective aperture.
    """

    dx: float
    dy: float | None = None

    needs_field = True
    uses_dielectric = True
    supports_inside = False
    supports_k_parallel = True
    inside_kind = "field"

    def solve(self, structure, wl, E_in=None, inside=False, k_parallel=None):
        """``k_parallel=(kx0, ky0)`` (rad/um): Bloch offset for a tilted plane wave; the
        returned field is then the periodic part ``A`` of ``A exp(i k_parallel . r)``."""
        front, stack, back, dx, dy, batch, E = grid_setup(self, structure, wl, E_in, inside)
        nx, ny = batch[-2], batch[-1]
        k0 = 2 * jnp.pi / wl

        def diffract(E, kernel):
            return jnp.fft.ifft2(jnp.fft.fft2(E, axes=(-3, -2)) * kernel[..., None],
                                 axes=(-3, -2))

        for layer in stack:
            dz = layer.slice_thickness()
            params = layer.dielectric_params()

            def eps_of(p, layer=layer):
                return layer.dielectric_slice(p, wl)

            # mean index of the layer (over slices and the grid), computed slice by slice
            def grid_mean(eps):
                n = jnp.broadcast_to(jnp.real(mean_index(eps)), batch)
                return n.mean(axis=(-2, -1))

            if params is None:
                nbar = grid_mean(eps_of(None))
            else:
                total = jax.lax.scan(lambda acc, p: (acc + grid_mean(eps_of(p)), None),
                                     jnp.zeros(batch[:-2]), params)[0]
                nbar = total / layer.n_dielectric_slices

            K_half = Dif.angular_spectrum_kernel(nx, ny, dx, dy, wl, nbar, dz / 2,
                                                 k_parallel=k_parallel)
            K_full = K_half * K_half
            propagating = Dif.transverse_k2(nx, ny, dx, dy, k_parallel) < \
                (k0 * nbar)[..., None, None] ** 2
            K_back = jnp.where(propagating, jnp.conj(K_half), 1.0)  # undo the extra half step

            def step(E, p, dz=dz, nbar=nbar, eps_of=eps_of, K_full=K_full):
                V = forward_jones(eps_of(p), dz, wl) * jnp.exp(-1j * k0 * nbar * dz)[
                    ..., None, None, None, None]
                return diffract(apply_jones(V, E), K_full), None

            E = diffract(E, K_half)
            if params is None:
                E, _ = step(E, None)
            else:
                E, _ = jax.lax.scan(step, E, params)
            E = diffract(E, K_back)
            # restore the absolute phase (the steps above are relative to exp(i k0 n_bar z))
            phase = jnp.exp(1j * k0 * nbar * layer.n_dielectric_slices * dz)
            E = E * phase[..., None, None, None]

        Jb = jones_product(back, wl)
        if Jb is not None:
            E = apply_jones(Jb, E)
        return SolverOutput(None, E)
