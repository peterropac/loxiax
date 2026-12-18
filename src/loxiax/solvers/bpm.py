"""Vectorial beam-propagation solver for inhomogeneous anisotropic samples."""

import dataclasses

import jax
import jax.numpy as jnp

from ..core import bpm as K
from ..core.dielectric import forward_jones, mean_index
from .base import Solver, SolverOutput, apply_jones, grid_setup, jones_product

__all__ = ["BPM"]


@dataclasses.dataclass(frozen=True)
class BPM(Solver):
    """Beam-propagation method with local anisotropic diffraction.

    Like :class:`~loxiax.DTMM`, the sample lives on an ``(nx, ny)`` grid (the structure's
    last two batch axes, spacings ``dx``, ``dy`` in um) and is evolved slice by slice with a
    symmetric split step. The difference is the diffraction step: DTMM diffracts through a
    homogeneous *isotropic* reference medium (exact angles, but no walk-off), while BPM uses
    the *local* dielectric tensor in a paraxial vectorial operator, so extraordinary waves
    walk off in tilted regions and diffract anisotropically. See :mod:`loxiax.core.bpm`.

    Boundaries are periodic in x and y (spectral derivatives): a beam that reaches the edge
    re-enters on the other side, so leave a margin around localised fields.

    Each Crank-Nicolson step is solved with preconditioned GMRES. By default it runs a fixed
    number of steps (``krylov``, ``"auto"``: 8 in float32, 12 in float64, times ``cycles``
    restarts), which keeps a GPU busy without convergence checks; 8-12 steps reach the
    working precision on typical textures. ``krylov=None`` uses JAX's adaptive GMRES
    instead (``tol``, ``maxiter``). Either way, the worst relative residual is returned in
    ``Result.residual`` and a ``RuntimeWarning`` is raised when it exceeds ``warn_residual``
    (``None`` disables the check); if that happens, raise ``krylov`` or ``cycles``.

    Use BPM for samples with tilted directors and features of a few um or more (beams within
    about +/-20 degrees of the axis); use DTMM when wide angles matter more than walk-off.
    Reflections are neglected. Needs an input field (Jones vector or ``(..., nx, ny, 2)``).
    Each slice costs two Crank-Nicolson solves (preconditioned GMRES, a few FFTs per
    step), so BPM is several times slower than DTMM.
    """

    dx: float
    dy: float | None = None
    tol: float | None = None
    maxiter: int = 60
    warn_residual: float | None = 1e-4
    krylov: int | str | None = "auto"
    cycles: int = 1

    needs_field = True
    supports_k_parallel = True
    uses_dielectric = True
    supports_inside = False
    inside_kind = "field"

    def __post_init__(self):
        k = self.krylov
        if not (k is None or k == "auto" or (isinstance(k, int) and not isinstance(k, bool)
                                              and k >= 1)):
            raise ValueError(f"krylov must be 'auto', a positive int or None, got {k!r}")
        if not isinstance(self.cycles, int) or isinstance(self.cycles, bool) or self.cycles < 1:
            raise ValueError(f"cycles must be a positive int, got {self.cycles!r}")

    def solve(self, structure, wl, E_in=None, inside=False, k_parallel=None):
        """``k_parallel=(kx0, ky0)`` (rad/um): Bloch offset for a tilted plane wave; the
        returned field is then the periodic part ``A`` of ``A exp(i k_parallel . r)``."""
        front, stack, back, dx, dy, batch, E = grid_setup(self, structure, wl, E_in, inside)
        k0 = 2 * jnp.pi / wl
        A = jnp.moveaxis(E, -1, 0)  # (2, *batch)
        krylov = self.krylov
        if krylov == "auto":
            krylov = 12 if jnp.real(A).dtype == jnp.float64 else 8
        check = self.warn_residual is not None
        worst = jnp.zeros((), jnp.real(A).dtype)  # largest GMRES residual seen

        for layer in stack:
            dz = layer.slice_thickness()
            params = layer.dielectric_params()

            def eps_of(p, layer=layer):
                return jnp.broadcast_to(layer.dielectric_slice(p, wl), batch + (3, 3))

            # mean index per sample (grid axes only), so batch members stay independent
            def grid_mean(eps):
                return jnp.real(mean_index(eps)).mean(axis=(-2, -1))

            if params is None:
                nbar = grid_mean(eps_of(None))
            else:
                total = jax.lax.scan(lambda acc, p: (acc + grid_mean(eps_of(p)), None),
                                     jnp.zeros(batch[:-2]), params)[0]
                nbar = total / layer.n_dielectric_slices
            nbar_g = nbar[..., None, None]  # broadcast against the (nx, ny) grid

            def step(carry, p, dz=dz, nbar_g=nbar_g, eps_of=eps_of):
                A, worst = carry
                eps = eps_of(p)
                coeffs = K.bpm_coefficients(eps, nbar_g)

                def half(X, worst):
                    out = K.crank_nicolson(X, coeffs, k0, nbar_g, dz / 2, dx, dy, self.tol,
                                           self.maxiter, return_residual=check,
                                           krylov=krylov, cycles=self.cycles,
                                           k_parallel=k_parallel)
                    if check:  # track the worst residual; checked after the run
                        out, r = out
                        worst = jnp.maximum(worst, r.astype(worst.dtype))
                    return out, worst

                V = forward_jones(eps, dz, wl) * jnp.exp(-1j * k0 * nbar_g * dz)[
                    ..., None, None]
                A, worst = half(A, worst)
                A = jnp.moveaxis(apply_jones(V, jnp.moveaxis(A, 0, -1)), -1, 0)
                A, worst = half(A, worst)
                return (A, worst), None

            if params is None:
                (A, worst), _ = step((A, worst), None)
            else:
                (A, worst), _ = jax.lax.scan(step, (A, worst), params)
            # restore the absolute phase of the layer (A is relative to exp(i k0 n_bar z))
            A = A * jnp.exp(1j * k0 * nbar_g * layer.n_dielectric_slices * dz)

        E = jnp.moveaxis(A, 0, -1)
        Jb = jones_product(back, wl)
        if Jb is not None:
            E = apply_jones(Jb, E)
        # the Propagator checks the residual on the host after the run (see warn_residual)
        return SolverOutput(None, E, residual=jax.lax.stop_gradient(worst) if check else None)
