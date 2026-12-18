"""Berreman 4x4 transfer-matrix kernels.

Fields vary as ``exp(i(k0 xi x - w t))`` with the conserved in-plane wavevector
``xi = n_in sin(theta)`` (plane of incidence = xz). With ``H~ = Z0 H``, Maxwell's equations
for a stratified medium reduce to

    dPsi/dz = i k0 Delta(eps, xi) Psi,       Psi = (Ex, H~y, Ey, -H~x),

and a homogeneous slice of thickness ``dz`` has the transfer matrix
``P = expm(i k0 dz Delta)``. A stack's matrix is the ordered product of its slices.

Mode vectors in an isotropic medium (index ``n``, ``kz = sqrt(n^2 - xi^2)``), with unit field
amplitude: p-forward ``(kz/n, n, 0, 0)``, p-backward ``(kz/n, -n, 0, 0)``, s-forward
``(0, 0, 1, kz)``, s-backward ``(0, 0, 1, -kz)``. At normal incidence p is x and s is y, so
the (p, s) amplitude basis coincides with loxiax's Jones (x, y) basis.

Lengths in um.

References
----------
D. W. Berreman, J. Opt. Soc. Am. 62, 502 (1972), doi:10.1364/JOSA.62.000502.
Full list: ``docs/references.md``.
"""

import jax.numpy as jnp
from jax.scipy.linalg import expm

from ..config import complex_dtype
from ._numerics import full_precision, matmul

__all__ = ["delta_matrix", "slice_transfer", "isotropic_modes", "solve_stack"]


def delta_matrix(eps, xi=0.0):
    """Berreman matrix ``Delta`` ``(..., 4, 4)`` for dielectric tensors ``(..., 3, 3)``."""
    e = jnp.asarray(eps).astype(complex_dtype())
    xi = jnp.asarray(xi)
    e11, e12, e13 = e[..., 0, 0], e[..., 0, 1], e[..., 0, 2]
    e21, e22, e23 = e[..., 1, 0], e[..., 1, 1], e[..., 1, 2]
    e31, e32, e33 = e[..., 2, 0], e[..., 2, 1], e[..., 2, 2]
    z = jnp.zeros_like(e11)
    one = jnp.ones_like(e11)
    rows = [
        [-xi * e31 / e33, 1 - xi**2 / e33, -xi * e32 / e33, z],
        [e11 - e13 * e31 / e33, -xi * e13 / e33, e12 - e13 * e32 / e33, z],
        [z, z, z, one],
        [e21 - e23 * e31 / e33, -xi * e23 / e33, e22 - xi**2 - e23 * e32 / e33, z],
    ]
    rows = [jnp.stack(jnp.broadcast_arrays(*r), -1) for r in rows]
    return jnp.stack(jnp.broadcast_arrays(*rows), -2)


def slice_transfer(eps, dz, wl, xi=0.0):
    """Transfer matrix ``expm(i k0 dz Delta)`` of a homogeneous slice."""
    k0 = 2 * jnp.pi / jnp.asarray(wl)
    with full_precision():
        return expm(1j * k0 * jnp.asarray(dz) * delta_matrix(eps, xi))


def isotropic_modes(n, xi=0.0):
    """Forward and backward mode matrices ``(..., 4, 2)`` (columns p, s) and ``kz``."""
    n = jnp.asarray(n).astype(complex_dtype())
    kz = jnp.sqrt(n**2 - jnp.asarray(xi) ** 2)
    z, one = jnp.zeros_like(kz), jnp.ones_like(kz)
    p_f = jnp.stack([kz / n, n * one, z, z], -1)
    p_b = jnp.stack([kz / n, -n * one, z, z], -1)
    s_f = jnp.stack([z, z, one, kz], -1)
    s_b = jnp.stack([z, z, one, -kz], -1)
    return jnp.stack([p_f, s_f], -1), jnp.stack([p_b, s_b], -1), kz


def solve_stack(M, n_in, n_out, xi=0.0):
    """Transmission and reflection amplitude matrices of a stack with transfer matrix ``M``.

    Returns ``(t, r, flux)``: ``t``/``r`` map incident (p, s) amplitudes to transmitted /
    reflected (p, s) amplitudes, and ``flux = Re(kz_out) / Re(kz_in)`` converts ``|t E|^2``
    into transmittance. Reflected amplitudes use the backward mode vectors above, i.e. the
    lab (x, y) components of the reflected field at normal incidence.
    """
    fi, bi, kz_in = isotropic_modes(n_in, xi)
    fo, _, kz_out = isotropic_modes(n_out, xi)
    fo = jnp.broadcast_to(fo, M.shape[:-2] + (4, 2))
    A = jnp.concatenate([fo, -matmul(M, bi)], axis=-1)
    with full_precision():
        x = jnp.linalg.solve(A, matmul(M, fi))
    flux = jnp.real(kz_out) / jnp.real(kz_in)
    return x[..., :2, :], x[..., 2:, :], flux
