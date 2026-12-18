"""Vectorised layers: many elements of the same kind evaluated in one call."""

import dataclasses

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .._pytree import pytree_dataclass, static_field
from ..core import matrices as m
from .base import Layer, check_scalar_wavelength

__all__ = ["Stacked", "RetarderStack"]


@pytree_dataclass
class Stacked(Layer):
    """Slices that are copies of ``layer`` with some fields varying per slice.

    ``per_slice`` names the fields of ``layer`` whose leading axis is the slice axis
    (like ``in_axes=0`` in ``jax.vmap``); all other fields are shared by every slice.
    ``per_slice=None`` means every field is per-slice.

    Example::

        Stacked(Retarder(retardance=jnp.pi, angle=angles), per_slice=("angle",))
    """

    layer: Layer
    per_slice: tuple | None = static_field(None)

    def _fields(self):
        if self.per_slice is not None:
            return tuple(self.per_slice)
        return tuple(f.name for f in dataclasses.fields(self.layer)
                     if not f.metadata.get("static", False))

    def slice_params(self):
        params = {name: getattr(self.layer, name) for name in self._fields()}
        lengths = {jnp.shape(leaf)[0] if jnp.ndim(leaf) else None
                   for leaf in jax.tree_util.tree_leaves(params)}
        if None in lengths or len(lengths) != 1:
            raise ValueError(
                f"per-slice fields {self._fields()} must all have the same leading slice axis"
            )
        return params

    def slice_matrix(self, p, wl):
        return dataclasses.replace(self.layer, **p).matrix(wl)


@pytree_dataclass
class RetarderStack(Layer):
    """Stack of linear retarders, one per entry of ``angles`` (fast axes).

    ``retardance`` is shared (scalar) or per plate (same length as ``angles``); with
    ``wl0`` it scales as ``wl0 / wl``.
    """

    angles: ArrayLike
    retardance: ArrayLike = jnp.pi
    wl0: float | None = static_field(None)

    def slice_params(self):
        angles = jnp.asarray(self.angles)
        ret = jnp.broadcast_to(jnp.asarray(self.retardance), angles.shape[:1])
        return angles, ret

    def slice_matrix(self, p, wl):
        wl = check_scalar_wavelength(wl)
        angle, ret = p
        return m.linear_retarder(m.scaled_retardance(ret, self.wl0, wl), angle)
