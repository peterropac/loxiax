"""Intensity, Stokes, Mueller and polarisation-ellipse analysis.

Stokes convention: ``S0 = |Ex|^2 + |Ey|^2``, ``S1 = |Ex|^2 - |Ey|^2``,
``S2 = 2 Re(Ex* Ey)``, ``S3 = 2 Im(Ex Ey*)``, so Wikipedia's right-circular state
``(1, -i)/sqrt 2`` has ``S3 = +1`` (positive S3 is right-handed, as on Wikipedia).
"""

import jax.numpy as jnp
import numpy as np

from ._numerics import einsum, matmul, safe_div, safe_sqrt

__all__ = [
    "intensity",
    "stokes",
    "stokes_from_coherency",
    "mueller_from_jones",
    "azimuth",
    "ellipticity",
    "degree_of_polarization",
    "poincare",
    "spectral_average",
    "transmission",
]

# Maps E (x) E* = [ExEx*, ExEy*, EyEx*, EyEy*] to Stokes vectors.
# NumPy constants: module-level jnp arrays would initialise the JAX backend at import.
_A = np.array(
    [[1, 0, 0, 1],
     [1, 0, 0, -1],
     [0, 1, 1, 0],
     [0, -1j, 1j, 0]],
)
_A_INV = np.linalg.inv(_A)


def intensity(E):
    """Intensity ``|Ex|^2 + |Ey|^2`` of Jones vectors ``(..., 2)``."""
    return jnp.sum(jnp.abs(E) ** 2, axis=-1)


def stokes(E):
    """Stokes vectors ``(..., 4)`` of Jones vectors ``(..., 2)``."""
    ex, ey = E[..., 0], E[..., 1]
    s0 = jnp.abs(ex) ** 2 + jnp.abs(ey) ** 2
    s1 = jnp.abs(ex) ** 2 - jnp.abs(ey) ** 2
    s2 = 2 * jnp.real(jnp.conj(ex) * ey)
    s3 = 2 * jnp.imag(ex * jnp.conj(ey))
    return jnp.stack([s0, s1, s2, s3], -1)


def stokes_from_coherency(rho):
    """Stokes vectors of coherency matrices ``(..., 2, 2)`` (handles partial polarisation)."""
    vec = jnp.stack([rho[..., 0, 0], rho[..., 0, 1], rho[..., 1, 0], rho[..., 1, 1]], -1)
    return jnp.real(einsum("ij,...j->...i", jnp.asarray(_A, vec.dtype), vec))


def mueller_from_jones(J):
    """Mueller matrices ``(..., 4, 4)`` of Jones matrices ``(..., 2, 2)``.

    Satisfies ``stokes(J @ E) == mueller_from_jones(J) @ stokes(E)``.
    """
    kron = einsum("...ij,...kl->...ikjl", J, jnp.conj(J)).reshape(J.shape[:-2] + (4, 4))
    A = jnp.asarray(_A, kron.dtype)
    return jnp.real(matmul(matmul(A, kron), jnp.asarray(_A_INV, kron.dtype)))


def azimuth(S):
    """Azimuth ``psi`` of the polarisation ellipse from Stokes vectors."""
    return 0.5 * jnp.arctan2(S[..., 2], S[..., 1])


def ellipticity(S):
    """Ellipticity angle ``chi`` (positive = right-handed) from Stokes vectors.

    Uses ``arctan2(S3, sqrt(S1^2 + S2^2))``; 0 for unpolarised or dark light (no nan).
    """
    lin = safe_sqrt(S[..., 1] ** 2 + S[..., 2] ** 2)
    dark = (lin == 0) & (S[..., 3] == 0)
    return 0.5 * jnp.arctan2(S[..., 3], jnp.where(dark, 1.0, lin))


def degree_of_polarization(S):
    """Degree of polarisation from Stokes vectors (0 where ``S0 = 0``)."""
    return safe_div(safe_sqrt(S[..., 1] ** 2 + S[..., 2] ** 2 + S[..., 3] ** 2), S[..., 0])


def poincare(S):
    """Normalised Poincare-sphere coordinates ``(s1, s2, s3)`` (0 where ``S0 = 0``)."""
    return safe_div(S[..., 1:], S[..., :1])


def spectral_average(x, weights=None, axis=0):
    """Incoherent spectral average of an intensity-like quantity along ``axis``."""
    if weights is None:
        return jnp.mean(x, axis=axis)
    shape = [1] * x.ndim
    shape[axis] = -1
    w = jnp.reshape(jnp.asarray(weights), shape)
    return jnp.sum(x * w, axis=axis) / jnp.sum(w, axis=axis)


def transmission(J, E_in):
    """Intensity transmission ``|J E|^2 / |E|^2`` for input Jones vector(s) ``E_in``
    (0 for a zero input)."""
    E_out = einsum("...ij,...j->...i", J, E_in)
    return safe_div(intensity(E_out), intensity(E_in))
