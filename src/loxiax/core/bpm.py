"""Vectorial beam-propagation kernels for inhomogeneous anisotropic media.

The transverse field ``E = (Ex, Ey)`` on an ``(nx, ny)`` grid is written as
``E = A exp(i k0 n_bar z)`` and evolved with a symmetric split step per slice:

1. a *local* step, exact per pixel: ``A <- exp(i k0 dz (sqrt(eps_eff) - n_bar)) A``
   (birefringence and phase, see :mod:`loxiax.core.dielectric`);
2. a *diffraction* step, ``dA/dz = -(i / (2 k0 n_bar)) M A``, solved with Crank-Nicolson.

``M`` is the paraxial transverse operator of Maxwell's equations in a medium with dielectric
tensor ``eps(x, y)``, with ``Ez`` eliminated to first order in the transverse derivatives:

    (M A)_i = -(lap_perp A)_i + d_i(div A) - d_i(c div A)
              - i k0 n_bar [w_i div A + d_i(w . A)],     i in {x, y}

with ``c = n_bar^2 / eps_zz`` and ``w = (eps_xz, eps_yz) / eps_zz``. The ``w`` terms give the
walk-off of extraordinary waves in tilted regions; ``c`` the anisotropic diffraction. ``M``
is Hermitian for symmetric ``eps``, so the Crank-Nicolson step is unitary (power is
conserved). Derivatives are spectral (periodic boundaries); the linear system is solved
with GMRES preconditioned by the exact inverse of the constant-coefficient part. By default
GMRES runs a fixed number of steps (:func:`gmres_fixed`): with this preconditioner 8-12
steps reach float32/float64 accuracy, and a fixed count has no convergence checks, each of
which makes a GPU wait for the host. The residual is still computed and reported.

Lengths in um. The scheme is paraxial about ``n_bar``: accurate for beams within roughly
+/-20 degrees of the axis.

References
----------
The approach follows the physics-based paraxial beam propagation of G. Poy and S. Žumer,
Opt. Express 28, 24327 (2020), doi:10.1364/OE.400984 (as used in nemaktis); the
discretisation here (spectral derivatives, FFT-preconditioned GMRES) is loxiax's own.
Crank-Nicolson: J. Crank and P. Nicolson (1947). GMRES: Y. Saad and M. H. Schultz,
SIAM J. Sci. Stat. Comput. 7, 856 (1986).
Full list: ``docs/references.md``.
"""

import functools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import gmres

from ..config import x64_enabled
from ._numerics import full_precision, matmul, tensordot
from .diffraction import transverse_k

__all__ = ["bpm_coefficients", "apply_operator", "crank_nicolson", "gmres_fixed",
           "warn_if_unconverged"]


def _k(nx, ny, dx, dy, k_parallel=None):
    return transverse_k(nx, ny, dx, dy, k_parallel)


def _f(a):
    return jnp.fft.fft2(a, axes=(-2, -1))


def _fi(a):
    return jnp.fft.ifft2(a, axes=(-2, -1))


def bpm_coefficients(eps, n_bar):
    """``(c, wx, wy)`` per pixel from dielectric tensors ``(..., 3, 3)``."""
    ezz = eps[..., 2, 2]
    return n_bar**2 / ezz, eps[..., 0, 2] / ezz, eps[..., 1, 2] / ezz


def apply_operator(A, coeffs, k0, n_bar, dx, dy, k_parallel=None):
    """Apply ``M`` to a field stacked as ``A[0] = Ax``, ``A[1] = Ay``: ``(2, ..., nx, ny)``.
    With a Bloch offset ``k_parallel`` the derivatives act on ``A exp(i k_parallel . r)``."""
    c, wx, wy = coeffs
    nx, ny = A.shape[-2], A.shape[-1]
    kx, ky = _k(nx, ny, dx, dy, k_parallel)
    FAx, FAy = _f(A[0]), _f(A[1])
    div = _fi(1j * kx * FAx + 1j * ky * FAy)
    Fg = _f(c * div)
    Fh = _f(wx * A[0] + wy * A[1])
    walk = -1j * k0 * n_bar
    Mx = _fi(ky**2 * FAx - kx * ky * FAy - 1j * kx * Fg) + walk * (wx * div + _fi(1j * kx * Fh))
    My = _fi(kx**2 * FAy - kx * ky * FAx - 1j * ky * Fg) + walk * (wy * div + _fi(1j * ky * Fh))
    return jnp.stack([Mx, My])


def _vdot(a, b):
    """``<a, b>`` over all axes (``a`` conjugated)."""
    return jnp.sum(jnp.conj(a) * b)


def gmres_fixed(A, b, x0, M, krylov, cycles=1):
    """Left-preconditioned restarted GMRES with a fixed number of steps.

    ``cycles`` restarts of ``krylov`` Arnoldi steps each, written with ``lax.scan`` only: no
    data-dependent loop, so a GPU never waits for the host (JAX's ``gmres`` checks
    convergence in nested ``while`` loops, one host round trip per Arnoldi step). Classical
    Gram-Schmidt is applied twice; a breakdown (exact solution reached early) zeroes the
    remaining basis vectors, and the small least-squares problem is regularised, so early
    convergence is harmless. ``A`` and ``M`` act on arrays shaped like ``b``.
    """
    dt = b.dtype
    rdt = jnp.real(b).dtype
    eps = jnp.finfo(rdt).eps
    tiny = jnp.sqrt(jnp.finfo(rdt).tiny)
    idx = jnp.arange(krylov + 1)

    def cycle(x, _):
        r = M(b - A(x))
        beta = jnp.sqrt(jnp.real(_vdot(r, r)))
        V = jnp.zeros((krylov + 1,) + b.shape, dt).at[0].set(r / jnp.maximum(beta, tiny))
        H = jnp.zeros((krylov + 1, krylov), dt)

        def arnoldi(carry, j):
            V, H = carry
            w = M(A(V[j]))
            w_norm = jnp.sqrt(jnp.real(_vdot(w, w)))
            mask = (idx <= j).astype(rdt)
            h1 = tensordot(jnp.conj(V), w, w.ndim) * mask
            w = w - tensordot(h1, V, 1)
            h2 = tensordot(jnp.conj(V), w, w.ndim) * mask
            w = w - tensordot(h2, V, 1)
            hn = jnp.sqrt(jnp.real(_vdot(w, w)))
            ok = hn > 10 * eps * w_norm
            V = V.at[j + 1].set(jnp.where(ok, w / jnp.where(ok, hn, 1), 0))
            H = H.at[:, j].set((h1 + h2).at[j + 1].set(jnp.where(ok, hn, 0)))
            return (V, H), None

        (V, H), _ = jax.lax.scan(arnoldi, (V, H), jnp.arange(krylov))
        e1 = jnp.zeros(krylov + 1, dt).at[0].set(beta)
        Hh = jnp.conj(H.T)
        G = matmul(Hh, H)
        reg = eps * (jnp.real(jnp.trace(G)) / krylov + tiny)
        with full_precision():
            y = jnp.linalg.solve(G + reg * jnp.eye(krylov, dtype=dt), matmul(Hh, e1))
        return x + tensordot(y, V[:krylov], 1), None

    x, _ = jax.lax.scan(cycle, x0, None, length=cycles)
    return x


def _warn_residual(residual, *, threshold):
    # Host callback: use only NumPy and Python floats here. Any JAX operation inside a
    # callback (even comparing with a JAX scalar) dispatches device work from the callback
    # thread and deadlocks on older JAX (seen with 0.4.36 on CPU).
    worst = float(np.max(np.asarray(residual)))
    if worst > threshold:
        warnings.warn(f"BPM: GMRES did not converge (relative residual {worst:.2e} > "
                      f"{threshold:.0e}); increase maxiter, refine dz or dx, or loosen tol",
                      RuntimeWarning, stacklevel=2)


def crank_nicolson(A, coeffs, k0, n_bar, dz, dx, dy, tol=None, maxiter=60,
                   warn_residual=None, return_residual=False, krylov=None, cycles=1,
                   k_parallel=None):
    """One Crank-Nicolson step of ``dA/dz = -(i / (2 k0 n_bar)) M A`` over ``dz``.

    With ``krylov`` set (an int), the system is solved by :func:`gmres_fixed` with that many
    steps per cycle; with ``krylov=None``, by JAX's adaptive ``gmres`` (``tol``,
    ``maxiter``). Neither reports convergence. With ``warn_residual`` set, the relative
    residual of the solution is computed (one extra operator application) and a
    ``RuntimeWarning`` is raised when it exceeds that value. That check is a host callback,
    which makes a GPU wait at every step; inside loops prefer ``return_residual=True``,
    which returns ``(A, residual)`` so the caller can check once at the end. ``k_parallel``
    is a Bloch offset for tilted illumination (see :mod:`loxiax.core.diffraction`).
    """
    beta = 1j * dz / (4 * k0 * n_bar)
    nx, ny = A.shape[-2], A.shape[-1]
    kx, ky = _k(nx, ny, dx, dy, k_parallel)
    cbar = jnp.mean(coeffs[0], axis=(-2, -1), keepdims=True)
    # exact inverse of (I + beta M0), M0 = constant-coefficient part (no walk-off), per k
    s11 = 1 + beta * (ky**2 + cbar * kx**2)
    s22 = 1 + beta * (kx**2 + cbar * ky**2)
    s12 = beta * (cbar - 1) * kx * ky
    det = s11 * s22 - s12 * s12

    def precond(R):
        F0, F1 = _f(R[0]), _f(R[1])
        return jnp.stack([_fi((s22 * F0 - s12 * F1) / det), _fi((s11 * F1 - s12 * F0) / det)])

    def lhs(X):
        return X + beta * apply_operator(X, coeffs, k0, n_bar, dx, dy, k_parallel)

    rhs = A - beta * apply_operator(A, coeffs, k0, n_bar, dx, dy, k_parallel)
    if krylov is not None:
        def solve(matvec, b):
            return gmres_fixed(matvec, b, precond(b), precond, krylov, cycles)

        if k_parallel is None:
            # M0 has a real, even symbol, so precond is its own transpose: the same
            # preconditioner serves the transposed solve used for gradients.
            transpose_solve = solve
        else:  # a Bloch offset breaks that symmetry: precondition with the transpose

            def precond_t(R):
                return jax.linear_transpose(precond, R)(R)[0]

            def transpose_solve(vecmat, b):
                return gmres_fixed(vecmat, b, precond_t(b), precond_t, krylov, cycles)

        with full_precision():
            out = jax.lax.custom_linear_solve(lhs, rhs, solve,
                                              transpose_solve=transpose_solve)
    else:
        if tol is None:
            tol = 1e-11 if x64_enabled() else 1e-6
        with full_precision():
            out, _ = gmres(lhs, rhs, x0=precond(rhs), tol=tol, atol=0.0, restart=20,
                           maxiter=maxiter, M=precond, solve_method="batched")
    if warn_residual is None and not return_residual:
        return out
    r = jnp.linalg.norm(lhs(out) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-300)
    r = jax.lax.stop_gradient(r)
    if return_residual:
        return out, r
    warn_if_unconverged(r, warn_residual)
    return out


def warn_if_unconverged(residual, threshold):
    """Warn (one host callback) if the relative GMRES ``residual`` exceeds ``threshold``."""
    if threshold is not None:
        jax.debug.callback(functools.partial(_warn_residual, threshold=float(threshold)),
                           jax.lax.stop_gradient(residual))
