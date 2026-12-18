"""Optical materials, kept separate from geometry (thickness, director, angles).

Indices are numbers/arrays or :class:`~loxiax.dispersion.Dispersion` models, so material
parameters stay differentiable. Materials will also carry the dielectric tensor needed by
future solvers (Berreman 4x4, BPM, DTMM).
"""

import jax.numpy as jnp
from jax.typing import ArrayLike

from ._pytree import pytree_dataclass
from .core.dispersion import Dispersion, evaluate

__all__ = ["Isotropic", "Uniaxial", "Birefringence"]


@pytree_dataclass
class Isotropic:
    """Isotropic material with index ``n``."""

    n: ArrayLike

    def index(self, wl):
        return evaluate(self.n, wl)

    def epsilon(self, wl):
        """Relative permittivity ``n^2``."""
        return self.index(wl) ** 2


@pytree_dataclass
class Uniaxial:
    """Uniaxial material with ordinary index ``no`` and extraordinary index ``ne``."""

    no: ArrayLike
    ne: ArrayLike

    def indices(self, wl):
        """``(no, ne)`` at wavelength ``wl`` (um)."""
        return evaluate(self.no, wl), evaluate(self.ne, wl)

    def birefringence(self, wl):
        no, ne = self.indices(wl)
        return ne - no

    @property
    def dn(self):
        """Birefringence ``ne - no`` as a dispersion model (usable wherever an index is)."""
        return Birefringence(self)

    def epsilon(self, wl, director):
        """Dielectric tensor ``eps_o I + (eps_e - eps_o) n n^T`` for a director ``(3, ...)``
        -> ``(..., 3, 3)``."""
        no, ne = self.indices(wl)
        n = jnp.moveaxis(jnp.asarray(director), 0, -1)
        eo, ee = no**2, ne**2
        eo, ee = jnp.asarray(eo)[..., None, None], jnp.asarray(ee)[..., None, None]
        return eo * jnp.eye(3) + (ee - eo) * n[..., :, None] * n[..., None, :]


@pytree_dataclass
class Birefringence(Dispersion):
    """``ne(wl) - no(wl)`` of a uniaxial material, as a dispersion model."""

    material: Uniaxial

    def __call__(self, wl):
        return self.material.birefringence(wl)
