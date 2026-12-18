"""Forward (transmission-only) Jones matrices from dielectric tensors.

At normal incidence a homogeneous slab with dielectric tensor ``eps`` couples only
through the *effective transverse tensor*

    eps_eff = eps_tt - eps_tz eps_zt / eps_zz       (2x2, t = x, y)

and forward-propagating fields obey ``E(z + d) = exp(i k0 d sqrt(eps_eff)) E(z)``. Both the
square root and the exponential of a 2x2 matrix have closed forms, so everything here is
differentiable and GPU friendly, and works for biaxial or absorbing (complex) media.

Unlike the Jones layers, these matrices keep the absolute propagation phase.

References
----------
P. Yeh and C. Gu, Optics of Liquid Crystal Displays, 2nd ed. (Wiley, 2010).
Full list: ``docs/references.md``.
"""

import jax.numpy as jnp

from ..config import complex_dtype
from .matrices import mat2

__all__ = ["effective_transverse_epsilon", "sqrtm2", "forward_jones", "mean_index"]


def effective_transverse_epsilon(eps):
    """``eps_tt - eps_tz eps_zt / eps_zz`` -> ``(..., 2, 2)`` from ``eps`` ``(..., 3, 3)``."""
    eps = jnp.asarray(eps).astype(complex_dtype())
    return eps[..., :2, :2] - eps[..., :2, 2:3] * eps[..., 2:3, :2] / eps[..., 2:3, 2:3]


def sqrtm2(A):
    """Principal square root of 2x2 matrices.

    ``(A + s I) / sqrt(tr A + 2 s)`` with ``s = sqrt(det A)``.
    """
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    s = jnp.sqrt(det)
    t = jnp.sqrt(A[..., 0, 0] + A[..., 1, 1] + 2 * s)
    eye = jnp.eye(2, dtype=A.dtype)
    return (A + s[..., None, None] * eye) / t[..., None, None]


def mean_index(eps):
    """Mean of the two forward eigen-indices, ``tr(sqrt(eps_eff)) / 2``."""
    S = sqrtm2(effective_transverse_epsilon(eps))
    return 0.5 * (S[..., 0, 0] + S[..., 1, 1])


def forward_jones(eps, dz, wl):
    """Forward transfer matrix ``exp(i k0 dz sqrt(eps_eff))`` of a slab (lengths in um).

    For a uniaxial slab this equals the Jones slice of :mod:`loxiax.core.lc` times the
    common phase ``exp(i k0 dz (n_o + n_eff) / 2)``.
    """
    S = sqrtm2(effective_transverse_epsilon(eps))
    x = 2 * jnp.pi / jnp.asarray(wl) * jnp.asarray(dz)
    m = 0.5 * (S[..., 0, 0] + S[..., 1, 1])
    a = S[..., 0, 0] - m
    b, c = S[..., 0, 1], S[..., 1, 0]
    q2 = a * a + b * c  # eigenvalues are m +/- q
    nz = q2 != 0
    qs = jnp.sqrt(jnp.where(nz, q2, 1.0))
    cos_ = jnp.where(nz, jnp.cos(x * qs), 1.0 - (x * x * q2) / 2)
    sin_q = jnp.where(nz, jnp.sin(x * qs) / qs, x * (1.0 - x * x * q2 / 6))
    phase = jnp.exp(1j * x * m)
    return phase[..., None, None] * mat2(cos_ + 1j * sin_q * a, 1j * sin_q * b,
                                         1j * sin_q * c, cos_ - 1j * sin_q * a)
