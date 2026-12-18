"""Elementary Jones matrices.

All functions are pure, jit-able and broadcast over their parameters: scalar inputs give
a ``(2, 2)`` matrix, array inputs give ``(..., 2, 2)``.

Conventions follow Wikipedia's "Jones calculus" article (Hecht): plane wave
``exp(i(kz - wt))``, angles from +x toward +y, a retarder's angle is its *fast* axis and
the matrix carries the global phase ``exp(-i eta / 2)``. See ``CONVENTIONS.md``.
"""

import jax.numpy as jnp

from ..config import complex_dtype
from ._numerics import einsum, matmul, safe_sqrt

__all__ = [
    "mat2",
    "identity",
    "rotation",
    "rotate",
    "linear_retarder",
    "elliptical_retarder",
    "quarter_wave_plate",
    "half_wave_plate",
    "linear_polarizer",
    "diattenuator",
    "rotator",
    "circular_polarizer",
    "circular_retarder",
    "scaled_retardance",
    "matmul2",
    "matvec2",
]


def _c(x):
    """Cast to the default complex dtype (respects jax_enable_x64)."""
    return jnp.asarray(x).astype(complex_dtype())


def mat2(a, b, c, d):
    """Assemble ``[[a, b], [c, d]]`` from broadcastable entries -> ``(..., 2, 2)``."""
    a, b, c, d = jnp.broadcast_arrays(_c(a), _c(b), _c(c), _c(d))
    return jnp.stack([jnp.stack([a, b], -1), jnp.stack([c, d], -1)], -2)


def matmul2(A, B):
    """Batched matrix product ``A @ B``, written out for 2x2 matrices.

    XLA lowers batched tiny ``dot_general`` calls poorly; the explicit form is several times
    faster for large pixel batches. Falls back to ``@`` for other sizes.
    """
    if A.shape[-2:] != (2, 2) or B.shape[-2:] != (2, 2):
        return matmul(A, B)
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    e, f, g, h = B[..., 0, 0], B[..., 0, 1], B[..., 1, 0], B[..., 1, 1]
    return jnp.stack([jnp.stack([a * e + b * g, a * f + b * h], -1),
                      jnp.stack([c * e + d * g, c * f + d * h], -1)], -2)


def matvec2(A, v):
    """Batched ``A @ v`` for ``A`` ``(..., k, k)`` and ``v`` ``(..., k)``; explicit for k = 2."""
    if A.shape[-2:] != (2, 2) or v.shape[-1] != 2:
        return einsum("...ij,...j->...i", A, v)
    return jnp.stack([A[..., 0, 0] * v[..., 0] + A[..., 0, 1] * v[..., 1],
                      A[..., 1, 0] * v[..., 0] + A[..., 1, 1] * v[..., 1]], -1)


def scaled_retardance(retardance, wl0, wl):
    """Retardation at ``wl`` of a non-dispersive retarder specified at ``wl0`` (um).

    ``retardance * wl0 / wl``; returns ``retardance`` unchanged when ``wl0`` is ``None``.
    """
    if wl0 is None:
        return jnp.asarray(retardance)
    return jnp.asarray(retardance) * wl0 / jnp.asarray(wl)


def identity(shape=()):
    """Identity Jones matrix with optional leading batch shape."""
    return jnp.broadcast_to(jnp.eye(2, dtype=complex_dtype()), tuple(shape) + (2, 2))


def rotation(theta):
    """Coordinate rotation ``R(theta) = [[cos, sin], [-sin, cos]]``."""
    theta = jnp.asarray(theta)
    c, s = jnp.cos(theta), jnp.sin(theta)
    return mat2(c, s, -s, c)


def rotate(J, theta):
    """Rotate an element by ``theta``: ``R(-theta) @ J @ R(theta)``."""
    return matmul2(matmul2(rotation(-theta), J), rotation(theta))


def linear_retarder(eta, theta=0.0):
    """Linear retarder, fast axis at ``theta``, relative retardation ``eta`` (radians).

    ``exp(-i eta/2) [[cos^2 + e^{i eta} sin^2, (1 - e^{i eta}) cos sin],
    [(1 - e^{i eta}) cos sin, sin^2 + e^{i eta} cos^2]]``

    A negative ``eta`` makes ``theta`` the slow axis (used for positive uniaxial media,
    whose extraordinary axis is slow).
    """
    eta, theta = jnp.broadcast_arrays(jnp.asarray(eta), jnp.asarray(theta))
    c, s = jnp.cos(theta), jnp.sin(theta)
    e = jnp.exp(1j * eta)
    g = jnp.exp(-0.5j * eta)
    return mat2(g * (c * c + e * s * s), g * (1 - e) * c * s,
                g * (1 - e) * c * s, g * (s * s + e * c * c))


def elliptical_retarder(eta, theta=0.0, phi=0.0):
    """Elliptical retarder (Wikipedia's "arbitrary birefringent material").

    Reduces to :func:`linear_retarder` for ``phi = 0``; ``phi`` is the relative phase
    between the x and y components of the fast eigenpolarisation.
    """
    eta, theta, phi = jnp.broadcast_arrays(jnp.asarray(eta), jnp.asarray(theta), jnp.asarray(phi))
    c, s = jnp.cos(theta), jnp.sin(theta)
    e = jnp.exp(1j * eta)
    g = jnp.exp(-0.5j * eta)
    return mat2(g * (c * c + e * s * s), g * (1 - e) * jnp.exp(-1j * phi) * c * s,
                g * (1 - e) * jnp.exp(1j * phi) * c * s, g * (s * s + e * c * c))


def quarter_wave_plate(theta=0.0):
    """Quarter-wave plate with fast axis at ``theta``."""
    return linear_retarder(jnp.pi / 2, theta)


def half_wave_plate(theta=0.0):
    """Half-wave plate with fast axis at ``theta``."""
    return linear_retarder(jnp.pi, theta)


def diattenuator(tx, ty, theta=0.0):
    """Linear diattenuator with *amplitude* transmissions ``tx`` (along ``theta``) and ``ty``."""
    tx, ty, theta = jnp.broadcast_arrays(jnp.asarray(tx), jnp.asarray(ty), jnp.asarray(theta))
    z = jnp.zeros_like(tx)
    return rotate(mat2(tx, z, z, ty), theta)


def linear_polarizer(theta=0.0, extinction=0.0, transmission=1.0):
    """Linear polariser with transmission axis at ``theta``.

    ``extinction`` and ``transmission`` are *intensity* transmissions of the blocked and
    passed axes. The ideal case equals Wikipedia's ``[[c^2, cs], [cs, s^2]]``.
    """
    # safe_sqrt: the default extinction 0 is a differentiable leaf of Polarizer, and the
    # derivative of sqrt is infinite there (it used to give nan gradients).
    return diattenuator(safe_sqrt(transmission), safe_sqrt(extinction), theta)


def rotator(rho):
    """Optical rotator: turns linear polarisation by ``rho`` from +x toward +y."""
    return rotation(-jnp.asarray(rho))


def circular_retarder(eta):
    """Circular retarder with retardation ``eta``; equivalent to a rotator by ``eta / 2``."""
    return rotator(jnp.asarray(eta) / 2)


def circular_polarizer(handedness=1):
    """Homogeneous (projector) circular polariser.

    ``handedness = +1`` passes Wikipedia's right-circular state ``(1, -i)/sqrt 2``
    (matrix ``1/2 [[1, i], [-i, 1]]``); ``-1`` passes left-circular ``(1, i)/sqrt 2``.
    """
    h = jnp.asarray(handedness)
    return mat2(0.5 + 0 * h, 0.5j * h, -0.5j * h, 0.5 + 0 * h)
