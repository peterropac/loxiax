"""Liquid-crystal helpers: effective index, director conversion, slice and twist matrices.

Angles: ``tilt`` is the director's angle *out of* the xy-plane (0 = planar,
pi/2 = homeotropic) and ``twist`` its in-plane azimuth from +x toward +y. The director
(extraordinary axis) of a positive uniaxial material is the slow axis, so a slice is a
linear retarder with retardation ``-delta`` about the twist angle (see
:func:`loxiax.core.matrices.linear_retarder`). The common propagation phase
``exp(i k n_o d)`` is omitted.

References
----------
Analytic uniform twist: C. H. Gooch and H. A. Tarry, J. Phys. D 8, 1575 (1975),
doi:10.1088/0022-3727/8/13/020.
Full list: ``docs/references.md``.
"""

import jax.numpy as jnp

from ._numerics import safe_div, safe_norm, safe_sqrt
from .matrices import linear_retarder, mat2, matmul2, rotation

__all__ = [
    "effective_index",
    "slice_retardation",
    "slice_matrices",
    "director_to_angles",
    "angles_to_director",
    "uniform_twist_matrix",
    "twist_profile",
]


def effective_index(no, ne, tilt):
    """Extraordinary index seen at normal incidence for a director tilted by ``tilt``."""
    s, c = jnp.sin(tilt), jnp.cos(tilt)
    return no * ne / jnp.sqrt(ne**2 * s**2 + no**2 * c**2)


def slice_retardation(no, ne, tilt, dz, wl):
    """Relative retardation ``2 pi (n_eff - n_o) dz / wl`` of a slice (lengths in um)."""
    return 2 * jnp.pi * (effective_index(no, ne, tilt) - no) * dz / wl


def slice_matrices(tilt, twist, dz, no, ne, wl):
    """Jones matrices of LC slices; broadcasts over all arguments."""
    delta = slice_retardation(no, ne, tilt, dz, wl)
    return linear_retarder(-delta, twist)


def director_to_angles(director, z_axis=-1):
    """Convert a director field to ``(tilt, twist)`` with the z axis moved to the front.

    ``director`` has the component axis first, ``(3, *spatial)``. ``z_axis`` indexes the
    *spatial* axes (default: last). The result has shape ``(nz, *other_spatial)``. ``n``
    and ``-n`` give identical optics.
    """
    n = jnp.asarray(director)
    # zero vectors (defect cores, padding) map to a planar director along x instead of nan
    norm = safe_norm(n, axis=0, keepdims=True)
    n = safe_div(n, norm)
    nx, ny, nz = n[0], n[1], n[2]
    rho = safe_sqrt(nx**2 + ny**2)
    # arctan2 instead of arcsin(nz): finite gradients at homeotropic alignment (nz = +-1)
    tilt = jnp.arctan2(nz, jnp.where((rho == 0) & (nz == 0), 1.0, rho))
    planar = rho > 0
    twist = jnp.arctan2(jnp.where(planar, ny, 0.0), jnp.where(planar, nx, 1.0))
    return jnp.moveaxis(tilt, z_axis, 0), jnp.moveaxis(twist, z_axis, 0)


def angles_to_director(tilt, twist):
    """Director ``(3, ...)`` from tilt (out of plane) and twist (in-plane azimuth)."""
    tilt, twist = jnp.broadcast_arrays(jnp.asarray(tilt), jnp.asarray(twist))
    c = jnp.cos(tilt)
    return jnp.stack([c * jnp.cos(twist), c * jnp.sin(twist), jnp.sin(tilt)])


def twist_profile(twist_in, total_twist, n_slices):
    """Twist angles at slice centres for a linear twist from ``twist_in``."""
    z = (jnp.arange(n_slices) + 0.5) / n_slices
    z = z.reshape((n_slices,) + (1,) * jnp.ndim(total_twist))
    return twist_in + total_twist * z


def uniform_twist_matrix(retardation, total_twist, twist_in=0.0):
    """Exact Jones matrix of a uniformly twisted uniaxial layer (Gooch-Tarry).

    ``retardation`` is the total relative retardation ``2 pi (n_eff - n_o) d / wl``,
    ``total_twist`` the twist angle across the layer, ``twist_in`` the director azimuth at
    the entrance. Equals the N -> infinity limit of :func:`slice_matrices`:
    ``R(-twist_out) expm(A) R(twist_in)`` with ``A = [[i G/2, P], [-P, -i G/2]]``.
    Gradient-safe at zero twist and retardation.
    """
    G = jnp.asarray(retardation)
    P = jnp.asarray(total_twist)
    x2 = P**2 + (G / 2) ** 2
    pos = x2 > 0
    xs = jnp.sqrt(jnp.where(pos, x2, 1.0))
    cos_x = jnp.where(pos, jnp.cos(xs), 1.0 - x2 / 2)
    sinc_x = jnp.where(pos, jnp.sin(xs) / xs, 1.0 - x2 / 6)
    E = mat2(cos_x + 0.5j * G * sinc_x, P * sinc_x, -P * sinc_x, cos_x - 0.5j * G * sinc_x)
    twist_in = jnp.asarray(twist_in)
    return matmul2(matmul2(rotation(-(twist_in + P)), E), rotation(twist_in))
