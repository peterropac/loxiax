"""Conversion between loxiax's (Wikipedia/Hecht) convention and the opposite phase sign.

Some references (e.g. Collett) write the plane wave as ``exp(i(wt - kz))``. Converting
between the two conventions complex-conjugates Jones vectors and matrices; handedness
labels of circular states swap accordingly.
"""

import jax.numpy as jnp

__all__ = ["to_opposite_phase_convention", "from_opposite_phase_convention"]


def to_opposite_phase_convention(x):
    """Express a Jones vector/matrix in the ``exp(i(wt - kz))`` convention."""
    return jnp.conj(x)


def from_opposite_phase_convention(x):
    """Bring a Jones vector/matrix from the ``exp(i(wt - kz))`` convention into loxiax's."""
    return jnp.conj(x)
