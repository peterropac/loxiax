"""Isotropic layers (glass, substrates, spacers)."""

import jax.numpy as jnp
from jax.typing import ArrayLike

from .._pytree import pytree_dataclass
from ..core.dispersion import evaluate
from ..core.matrices import identity
from .base import Layer, check_scalar_wavelength

__all__ = ["IsotropicLayer"]


@pytree_dataclass
class IsotropicLayer(Layer):
    """Isotropic slab of index ``n`` (number or dispersion model) and ``thickness`` (um).

    In Jones solvers it is the identity (common phases are omitted). Berreman and DTMM use
    its dielectric tensor ``n^2 I``, so it adds interference and Fresnel reflections there.
    """

    thickness: ArrayLike
    n: ArrayLike

    def matrix(self, wl):
        check_scalar_wavelength(wl)
        return identity()

    has_dielectric = True

    def dielectric_params(self):
        return None

    def dielectric_slice(self, p, wl):
        n = evaluate(self.n, check_scalar_wavelength(wl))
        return (n**2)[..., None, None] * jnp.eye(3)
