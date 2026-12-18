"""Standard polarisation elements. Lengths in um, angles in radians (from +x toward +y)."""

import jax.numpy as jnp
from jax.typing import ArrayLike

from .._pytree import pytree_dataclass, static_field
from ..core import matrices as m
from ..core.dispersion import evaluate
from .base import Layer, check_scalar_wavelength

__all__ = [
    "Retarder",
    "HalfWavePlate",
    "QuarterWavePlate",
    "Waveplate",
    "EllipticalRetarder",
    "Polarizer",
    "Diattenuator",
    "Rotator",
    "CircularRetarder",
    "CircularPolarizer",
]


@pytree_dataclass
class Retarder(Layer):
    """Linear retarder with *fast* axis at ``angle``.

    ``retardance`` (radians) applies at all wavelengths when ``wl0`` is ``None``;
    otherwise it is the value at ``wl0`` (um) and scales as ``wl0 / wl`` (constant
    birefringence).
    """

    retardance: ArrayLike
    angle: ArrayLike = 0.0
    wl0: float | None = static_field(None)

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.linear_retarder(m.scaled_retardance(self.retardance, self.wl0, wl), self.angle)


@pytree_dataclass
class HalfWavePlate(Layer):
    """Half-wave plate (fast axis at ``angle``); achromatic if ``wl0`` is ``None``."""

    angle: ArrayLike = 0.0
    wl0: float | None = static_field(None)

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.linear_retarder(m.scaled_retardance(jnp.pi, self.wl0, wl), self.angle)


@pytree_dataclass
class QuarterWavePlate(Layer):
    """Quarter-wave plate (fast axis at ``angle``); achromatic if ``wl0`` is ``None``."""

    angle: ArrayLike = 0.0
    wl0: float | None = static_field(None)

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.linear_retarder(m.scaled_retardance(jnp.pi / 2, self.wl0, wl), self.angle)


@pytree_dataclass
class Waveplate(Layer):
    """Birefringent plate defined physically: ``thickness`` (um) and ``dn = n_e - n_o``.

    ``dn`` may be a number, an array or a dispersion model (e.g. ``Cauchy``). ``angle`` is
    the optic (extraordinary) axis, which is the slow axis for ``dn > 0``. Use
    :meth:`from_material` to take ``dn`` from a :class:`~loxiax.Uniaxial` material.
    """

    thickness: ArrayLike
    dn: ArrayLike
    angle: ArrayLike = 0.0

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        eta = 2 * jnp.pi * evaluate(self.dn, wl) * self.thickness / wl
        return m.linear_retarder(-eta, self.angle)

    @classmethod
    def from_material(cls, thickness, material, angle=0.0):
        """Plate of a :class:`~loxiax.Uniaxial` ``material`` with its optic axis at ``angle``."""
        return cls(thickness, material.dn, angle)


@pytree_dataclass
class EllipticalRetarder(Layer):
    """Elliptical retarder (Wikipedia's arbitrary birefringent material)."""

    retardance: ArrayLike
    angle: ArrayLike = 0.0
    phi: ArrayLike = 0.0
    wl0: float | None = static_field(None)

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        eta = m.scaled_retardance(self.retardance, self.wl0, wl)
        return m.elliptical_retarder(eta, self.angle, self.phi)


@pytree_dataclass
class Polarizer(Layer):
    """Linear polariser; ``extinction``/``transmission`` are intensity transmissions."""

    angle: ArrayLike = 0.0
    extinction: ArrayLike = 0.0
    transmission: ArrayLike = 1.0

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.linear_polarizer(self.angle, self.extinction, self.transmission)


@pytree_dataclass
class Diattenuator(Layer):
    """Linear diattenuator with amplitude transmissions ``tx`` (along ``angle``) and ``ty``."""

    tx: ArrayLike
    ty: ArrayLike
    angle: ArrayLike = 0.0

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.diattenuator(self.tx, self.ty, self.angle)


@pytree_dataclass
class Rotator(Layer):
    """Optical rotator: rotates linear polarisation by ``rotation`` (from +x toward +y)."""

    rotation: ArrayLike

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.rotator(self.rotation)


@pytree_dataclass
class CircularRetarder(Layer):
    """Circular retarder; ``retardance`` at ``wl0`` scales as ``wl0 / wl`` if given."""

    retardance: ArrayLike
    wl0: float | None = static_field(None)

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.circular_retarder(m.scaled_retardance(self.retardance, self.wl0, wl))


@pytree_dataclass
class CircularPolarizer(Layer):
    """Homogeneous circular polariser: ``+1`` passes right-, ``-1`` left-circular light."""

    handedness: int = static_field(1)

    def matrix(self, wl):
        wl = check_scalar_wavelength(wl)
        return m.circular_polarizer(self.handedness)

