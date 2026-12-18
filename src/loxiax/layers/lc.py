"""Liquid-crystal layers. Lengths in um; optical properties come from a
:class:`~loxiax.Uniaxial` material.

Tilt is measured out of the xy-plane, twist is the in-plane azimuth (see
:mod:`loxiax.core.lc`).

Jones calculus assumes normal incidence and no reflections: it captures waveguiding and
optical rotation in twisted and chiral layers, but *not* the Bragg selective reflection
of cholesteric (CLC) layers, which needs a 4x4 (Berreman) treatment.
"""

from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .._pytree import check_choice, pytree_dataclass, static_field
from ..core import lc
from ..materials import Uniaxial
from .base import Layer, check_scalar_wavelength

__all__ = ["LCLayer", "TwistedNematic", "CLC"]


def _profile(tilt, twist):
    """Broadcast tilt/twist profiles: slice axis first, scalars allowed."""
    tilt, twist = jnp.atleast_1d(jnp.asarray(tilt)), jnp.atleast_1d(jnp.asarray(twist))
    if tilt.ndim != twist.ndim and min(tilt.size, twist.size) != 1:
        raise ValueError(
            f"tilt {tilt.shape} and twist {twist.shape} must have the same number of axes "
            "(slice axis first, then spatial axes)"
        )
    if tilt.size == 1:
        tilt = tilt.reshape((1,) * twist.ndim)
    if twist.size == 1:
        twist = twist.reshape((1,) * tilt.ndim)
    return jnp.broadcast_arrays(tilt, twist)


@pytree_dataclass
class LCLayer(Layer):
    """Uniaxial LC layer with an arbitrary director profile along z, cut into slices.

    ``tilt`` and ``twist`` are sampled at slice centres with the slice axis first:
    ``(n_slices, *spatial)``. Scalars mean a uniform director (one slice, which is exact
    for a uniform layer). The slice count is read from the arrays' leading axis.
    """

    thickness: ArrayLike
    material: Uniaxial
    tilt: ArrayLike = 0.0
    twist: ArrayLike = 0.0

    def slice_params(self):
        return _profile(self.tilt, self.twist)

    def slice_matrix(self, p, wl):
        wl = check_scalar_wavelength(wl)
        tilt, twist = p
        no, ne = self.material.indices(wl)
        return lc.slice_matrices(tilt, twist, self.thickness / self.n_slices, no, ne, wl)

    has_dielectric = True

    def dielectric_slice(self, p, wl):
        tilt, twist = p
        director = lc.angles_to_director(tilt, twist)
        return self.material.epsilon(check_scalar_wavelength(wl), director)

    @classmethod
    def from_profile(cls, thickness, material, tilt_fn=None, twist_fn=None, n_slices=64):
        """Sample ``tilt_fn(z)`` and ``twist_fn(z)`` at slice centres; z in um."""
        z = (jnp.arange(n_slices) + 0.5) * thickness / n_slices
        tilt = tilt_fn(z) if tilt_fn is not None else jnp.zeros(n_slices)
        twist = twist_fn(z) if twist_fn is not None else jnp.zeros(n_slices)
        return cls(thickness, material, tilt, twist)

    @classmethod
    def from_director(cls, director, thickness, material, z_axis=-1):
        """Build from a director field ``(3, *spatial)`` (component axis first).

        ``z_axis`` selects the propagation axis among the spatial axes (default: last);
        it becomes the slice axis and the remaining spatial axes become batch axes.
        """
        tilt, twist = lc.director_to_angles(director, z_axis=z_axis)
        return cls(thickness, material, tilt, twist)


class _UniformTwist(Layer):
    """Shared implementation of uniformly twisted layers (analytic or sliced)."""

    def _total_twist(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def __post_init__(self):
        # validation of static fields only (see loxiax._pytree)
        name = type(self).__name__
        check_choice(name, "method", self.method, ("analytic", "slices"))
        if not (isinstance(self.slices, int) and self.slices >= 1):
            raise ValueError(f"{name}: slices must be a positive int, got {self.slices!r}")
        if hasattr(self, "handedness"):
            check_choice(name, "handedness", self.handedness, (1, -1))

    def matrix(self, wl):
        if self.method == "slices":
            return super().matrix(wl)
        wl = check_scalar_wavelength(wl)
        no, ne = self.material.indices(wl)
        gamma = lc.slice_retardation(no, ne, self.pretilt, self.thickness, wl)
        return lc.uniform_twist_matrix(gamma, self._total_twist(), self.twist_in)

    def slice_params(self):
        if self.method == "analytic":
            return None
        return (lc.twist_profile(self.twist_in, self._total_twist(), self.slices),)

    def slice_matrix(self, p, wl):
        wl = check_scalar_wavelength(wl)
        (twist,) = p
        no, ne = self.material.indices(wl)
        return lc.slice_matrices(self.pretilt, twist, self.thickness / self.slices, no, ne, wl)

    def sampling_warnings(self, dielectric):
        if self.method == "analytic" and not dielectric:
            return []
        try:
            twist = float(np.max(np.abs(np.asarray(self._total_twist()))))
        except Exception:  # noqa: BLE001 - traced values: nothing to check
            return []
        per_slice = twist / self.slices
        if per_slice <= np.pi / 8:
            return []
        needed = int(np.ceil(twist / (np.pi / 8)))
        where = "dielectric solvers always slice it" if dielectric else "method='slices'"
        return [f"{type(self).__name__}: {self.slices} slices for {np.degrees(twist):.0f} deg "
                f"of twist is {np.degrees(per_slice):.0f} deg per slice ({where}); results "
                f"will be wrong. Use slices >= {needed} (<= 22.5 deg per slice)."]

    # Dielectric solvers always slice the helix (``slices`` per layer), whatever ``method``.
    has_dielectric = True

    def dielectric_params(self):
        return (lc.twist_profile(self.twist_in, self._total_twist(), self.slices),)

    def dielectric_slice(self, p, wl):
        (twist,) = p
        director = lc.angles_to_director(self.pretilt, twist)
        return self.material.epsilon(check_scalar_wavelength(wl), director)


@pytree_dataclass
class TwistedNematic(_UniformTwist):
    """Uniformly twisted nematic with constant (pre)tilt.

    ``method="analytic"`` (default) uses the exact Gooch-Tarry matrix; ``"slices"`` cuts the
    layer into ``slices`` retarders (for checks and fields inside the layer).
    """

    thickness: ArrayLike
    material: Uniaxial
    twist_angle: ArrayLike = jnp.pi / 2
    twist_in: ArrayLike = 0.0
    pretilt: ArrayLike = 0.0
    method: Literal["analytic", "slices"] = static_field("analytic")
    slices: int = static_field(64)

    def _total_twist(self):
        return jnp.asarray(self.twist_angle)


@pytree_dataclass
class CLC(_UniformTwist):
    """Cholesteric (chiral nematic) layer with helical pitch ``pitch`` (um).

    ``handedness=+1`` is a right-handed helix (twist increases from +x toward +y with z).
    Bragg reflection is not modelled in Jones calculus (see module docstring).
    """

    thickness: ArrayLike
    pitch: ArrayLike
    material: Uniaxial
    twist_in: ArrayLike = 0.0
    pretilt: ArrayLike = 0.0
    handedness: Literal[1, -1] = static_field(1)
    method: Literal["analytic", "slices"] = static_field("analytic")
    slices: int = static_field(64)

    def _total_twist(self):
        return self.handedness * 2 * jnp.pi * jnp.asarray(self.thickness) / jnp.asarray(self.pitch)
