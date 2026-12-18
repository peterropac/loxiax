"""Higher-order helpers that build new Jones functions from existing ones.

A *Jones function* has the signature ``fn(wl, *params) -> (..., 2, 2)``. Modifiers take
one or more Jones functions and return a new one, so elements can be composed before any
light is propagated. All returned functions are pure and jit-able.
"""

from collections.abc import Callable

import jax.numpy as jnp

from ._numerics import matmul
from .matrices import rotate

__all__ = ["rotated", "reversed_direction", "reverse_matrix", "sequence", "scaled_wavelength"]

JonesFn = Callable[..., jnp.ndarray]


def rotated(fn: JonesFn, theta) -> JonesFn:
    """Rotate an element by ``theta``: ``R(-theta) fn R(theta)``."""

    def new_fn(wl, *params):
        return rotate(fn(wl, *params), theta)

    return new_fn


def reverse_matrix(J):
    """Jones matrix for light travelling backwards through a reciprocal element.

    Uses a right-handed frame for the reversed beam obtained by flipping y:
    ``J_back = P J^T P`` with ``P = diag(1, -1)``.
    """
    P = jnp.array([1.0, -1.0])
    return jnp.swapaxes(J, -1, -2) * P[:, None] * P[None, :]


def reversed_direction(fn: JonesFn) -> JonesFn:
    """Element seen by light propagating in the opposite direction (see :func:`reverse_matrix`)."""

    def new_fn(wl, *params):
        return reverse_matrix(fn(wl, *params))

    return new_fn


def sequence(*fns: JonesFn) -> JonesFn:
    """Compose elements in the order light meets them; each receives only ``wl``."""

    def new_fn(wl):
        M = fns[0](wl)
        for f in fns[1:]:
            M = matmul(f(wl), M)
        return M

    return new_fn


def scaled_wavelength(fn: JonesFn, factor) -> JonesFn:
    """Evaluate ``fn`` at ``wl / factor``; e.g. scale a thickness-proportional retarder."""

    def new_fn(wl, *params):
        return fn(jnp.asarray(wl) / factor, *params)

    return new_fn
