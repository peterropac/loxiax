"""Jones vectors and coherency matrices (Wikipedia conventions)."""

import jax.numpy as jnp

from ..config import complex_dtype
from ._numerics import einsum, full_precision, matmul, safe_div, safe_norm

__all__ = [
    "jones_vector",
    "linear",
    "horizontal",
    "vertical",
    "diagonal",
    "antidiagonal",
    "right_circular",
    "left_circular",
    "circular",
    "elliptical",
    "normalize",
    "coherency",
    "propagate_coherency",
    "unpolarized",
    "circular_basis",
    "to_basis",
    "from_basis",
    "matrix_to_basis",
    "matrix_from_basis",
    "coherency_to_basis",
    "to_circular",
    "from_circular",
    "matrix_to_circular",
    "matrix_from_circular",
    "reflected_frame",
    "gaussian_beam",
]


def jones_vector(ex, ey):
    """Assemble a Jones vector ``(..., 2)`` from components."""
    ex, ey = jnp.broadcast_arrays(jnp.asarray(ex).astype(complex_dtype()),
                                  jnp.asarray(ey).astype(complex_dtype()))
    return jnp.stack([ex, ey], -1)


def linear(theta):
    """Linear polarisation at angle ``theta`` from +x toward +y."""
    theta = jnp.asarray(theta)
    return jones_vector(jnp.cos(theta), jnp.sin(theta))


def horizontal():
    return jones_vector(1.0, 0.0)


def vertical():
    return jones_vector(0.0, 1.0)


def diagonal():
    return linear(jnp.pi / 4)


def antidiagonal():
    return linear(-jnp.pi / 4)


def right_circular():
    """``(1, -i)/sqrt 2``: clockwise as seen by the receiver (Wikipedia/Jones)."""
    return jones_vector(1.0, -1j) / jnp.sqrt(2.0)


def left_circular():
    """``(1, i)/sqrt 2``."""
    return jones_vector(1.0, 1j) / jnp.sqrt(2.0)


def circular(handedness=1):
    """Right (``+1``) or left (``-1``) circular polarisation."""
    h = jnp.asarray(handedness)
    return jones_vector(jnp.ones_like(h), -1j * h) / jnp.sqrt(2.0)


def elliptical(azimuth, ellipticity):
    """Elliptical state from azimuth ``psi`` and ellipticity angle ``chi``.

    ``chi > 0`` is right-handed in the Wikipedia convention (S3 > 0), ``chi = +pi/4``
    gives :func:`right_circular` up to a global phase.
    """
    psi, chi = jnp.broadcast_arrays(jnp.asarray(azimuth), jnp.asarray(ellipticity))
    c, s = jnp.cos(psi), jnp.sin(psi)
    a, b = jnp.cos(chi), -1j * jnp.sin(chi)
    return jones_vector(c * a - s * b, s * a + c * b)


def normalize(E):
    """Scale Jones vectors to unit intensity (zero vectors stay zero)."""
    return safe_div(E, safe_norm(E, axis=-1, keepdims=True))


def coherency(E):
    """Coherency (polarisation) matrix ``E E^dagger`` -> ``(..., 2, 2)``."""
    return E[..., :, None] * jnp.conj(E[..., None, :])


def propagate_coherency(J, rho):
    """Propagate a coherency matrix: ``J rho J^dagger`` (partially polarised light)."""
    return matmul(matmul(J, rho), jnp.conj(jnp.swapaxes(J, -1, -2)))


def unpolarized(intensity=1.0):
    """Coherency matrix of unpolarised light with the given intensity."""
    return 0.5 * jnp.asarray(intensity)[..., None, None] * jnp.eye(2, dtype=complex_dtype())


# ----- basis conversion ----------------------------------------------------------------
# loxiax works in the Cartesian (x, y) basis internally; convert only at the edges.
# A basis is given by a matrix U whose columns are the basis states written in (x, y):
# E = U @ c, where c are the coefficients in that basis.


def circular_basis():
    """``U = [R L]``: columns are Wikipedia's ``R = (1, -i)/sqrt 2`` and ``L = (1, i)/sqrt 2``.

    Handedness follows CONVENTIONS.md (receiver's viewpoint, positive S3 = right). Some
    communities (e.g. IEEE antenna engineering) define "RHCP" from the source's viewpoint,
    which swaps the labels; see :mod:`loxiax.core.conventions`.
    """
    s = 1 / jnp.sqrt(2.0)
    return jnp.array([[s, s], [-1j * s, 1j * s]], dtype=complex_dtype())


def to_basis(E, U):
    """Coefficients ``(..., 2)`` of Jones vectors ``E`` in the basis ``U``."""
    with full_precision():
        Ui = jnp.linalg.inv(U)
    return einsum("ij,...j->...i", Ui, E)


def from_basis(c, U):
    """Jones vectors ``(..., 2)`` from coefficients ``c`` in the basis ``U``."""
    return einsum("ij,...j->...i", U, jnp.asarray(c).astype(complex_dtype()))


def matrix_to_basis(J, U):
    """Jones matrices expressed in the basis ``U``: ``U^-1 J U``."""
    with full_precision():
        Ui = jnp.linalg.inv(U)
    return matmul(matmul(Ui, J), U)


def matrix_from_basis(Jb, U):
    """Jones matrices given in the basis ``U`` back in (x, y): ``U Jb U^-1``."""
    with full_precision():
        Ui = jnp.linalg.inv(U)
    return matmul(matmul(U, Jb), Ui)


def coherency_to_basis(rho, U):
    """Coherency matrices in the basis ``U`` (``U^-1 rho U^-dagger``)."""
    with full_precision():
        Ui = jnp.linalg.inv(U)
    return matmul(matmul(Ui, rho), jnp.conj(jnp.swapaxes(Ui, -1, -2)))


def from_circular(a_right, a_left=None):
    """Jones vector from right/left circular amplitudes.

    ``from_circular(a_R, a_L)`` or ``from_circular(c)`` with ``c[..., 0] = a_R``,
    ``c[..., 1] = a_L``. ``from_circular(1, 0)`` equals :func:`right_circular`.
    """
    c = jnp.asarray(a_right) if a_left is None else jnp.stack(
        jnp.broadcast_arrays(jnp.asarray(a_right), jnp.asarray(a_left)), -1)
    return from_basis(c, circular_basis())


def to_circular(E):
    """Right/left circular amplitudes ``(..., 2)`` (index 0 = R, 1 = L) of Jones vectors."""
    return to_basis(E, circular_basis())


def matrix_to_circular(J):
    """Jones matrices in the circular (R, L) basis."""
    return matrix_to_basis(J, circular_basis())


def matrix_from_circular(Jc):
    """Jones matrices given in the circular (R, L) basis, back in (x, y)."""
    return matrix_from_basis(Jc, circular_basis())


def reflected_frame(E):
    """Express a reflected (backward-travelling) field in its own right-handed frame.

    Reflected fields from :class:`~loxiax.Berreman` are given in lab (x, y) components.
    Flipping y gives the frame of the reversed beam, in which handedness labels and the
    sign of S3 refer to the reflected beam's own direction (e.g. a cholesteric's Bragg
    reflection keeps its handedness in this frame).
    """
    return E * jnp.array([1.0, -1.0])


def gaussian_beam(nx, ny, dx, w0, polarization=None, dy=None, center=None):
    """Gaussian beam waist ``exp(-r^2 / w0^2)`` on an ``(nx, ny)`` grid -> ``(nx, ny, 2)``.

    ``polarization`` is a Jones vector (default horizontal); ``center`` defaults to the grid
    centre. Grid solvers (DTMM, BPM, RayTracer) are periodic, so keep ``w0`` (and the
    beam's spread through the sample) well inside the grid.
    """
    dy = dx if dy is None else dy
    x = jnp.arange(nx) * dx
    y = jnp.arange(ny) * dy
    cx, cy = ((nx - 1) * dx / 2, (ny - 1) * dy / 2) if center is None else center
    r2 = (x[:, None] - cx) ** 2 + (y[None, :] - cy) ** 2
    pol = horizontal() if polarization is None else jnp.asarray(polarization)
    return jnp.exp(-r2 / w0**2)[..., None].astype(complex_dtype()) * pol
