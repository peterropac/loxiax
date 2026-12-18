"""Layer base class, the slice protocol, and generic layers.

A layer turns a *scalar* wavelength (um) into Jones matrices. Every concrete layer is a
frozen dataclass registered as a JAX pytree (``@lx.pytree_dataclass``), so layers pass
through ``jax.jit``, ``jax.grad`` and ``jax.vmap``. For spectra, use a
:class:`~loxiax.Propagator`, which maps layers over wavelengths.

Protocol
--------
Single-element layers implement

``matrix(wl) -> (*batch, 2, 2)``
    Parameter arrays are batch axes (sweeps, pixels), broadcast numpy-style.

Multi-slice layers instead implement

``slice_params() -> pytree``
    Per-slice inputs, every leaf with the same leading slice axis.
``slice_matrix(p, wl) -> (*batch, 2, 2)``
    The matrix of one slice from one entry of ``slice_params()``.

Everything else is derived: ``n_slices`` (from the leading axis of ``slice_params()``),
``matrices(wl)`` (all slices, ``(n_slices, *batch, 2, 2)``) and, for multi-slice layers,
``matrix(wl)`` (their ordered product).

Dielectric description (optional; needed by the Berreman and DTMM solvers)
--------------------------------------------------------------------------
Layers made of real material set ``has_dielectric = True`` and implement

``dielectric_slice(p, wl) -> (*batch, 3, 3)``
    The dielectric tensor of one slice, from one entry of ``dielectric_params()`` (which
    defaults to ``slice_params()``; ``None`` means a single homogeneous slice).

The slice thickness defaults to ``thickness / number of dielectric slices``. Idealised
elements (polarisers, abstract retarders) have no dielectric description; solvers that
need one treat them as thin elements before or after the dielectric stack.
"""

from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .._pytree import pytree_dataclass, static_field
from ..core._numerics import matmul
from ..core.matrices import rotate

__all__ = ["Layer", "GenericLayer", "MatrixLayer", "Rotated", "check_scalar_wavelength"]


def check_scalar_wavelength(wl):
    """Return ``wl`` as an array, raising if it is not a scalar."""
    wl = jnp.asarray(wl)
    if wl.ndim != 0:
        raise ValueError(
            "layers take a scalar wavelength; use lx.Propagator (which maps over "
            f"wavelengths) for spectra. Got shape {wl.shape}."
        )
    return wl


class Layer:
    """Abstract base class for all layers (see the module docstring for the protocol)."""

    # --- protocol: override one of the two groups ----------------------------------------
    def matrix(self, wl):
        """Total Jones matrix of the layer at a scalar wavelength."""
        if self.slice_params() is None:
            raise NotImplementedError(f"{type(self).__name__} must implement matrix(wl)")
        from ..core.propagate import product_scan

        return product_scan(self.matrices(wl))

    def slice_params(self):
        """Per-slice inputs (leading slice axis on every leaf), or ``None``."""
        return None

    def slice_matrix(self, p, wl):
        """Matrix of one slice built from one entry of :meth:`slice_params`."""
        raise NotImplementedError(f"{type(self).__name__} has no slices")

    # --- derived ------------------------------------------------------------------------
    @property
    def n_slices(self) -> int:
        params = self.slice_params()
        if params is None:
            return 1
        return int(jnp.shape(jax.tree_util.tree_leaves(params)[0])[0])

    def matrices(self, wl):
        """All slices as a stack ``(n_slices, *batch, 2, 2)``."""
        params = self.slice_params()
        if params is None:
            return self.matrix(wl)[None]
        return jax.vmap(lambda p: self.slice_matrix(p, wl))(params)

    def rotated(self, angle):
        """This layer rotated by ``angle`` about the beam axis (``R(-a) J R(a)``)."""
        return Rotated(self, angle)

    # --- dielectric description -----------------------------------------------------
    #: whether the layer has a dielectric description (Berreman, DTMM, BPM, RayTracer)
    has_dielectric: ClassVar[bool] = False

    def dielectric_params(self):
        """Per-slice inputs of :meth:`dielectric_slice` (leading slice axis), or ``None``."""
        return self.slice_params()

    def dielectric_slice(self, p, wl):
        """Dielectric tensor ``(*batch, 3, 3)`` of one slice."""
        raise NotImplementedError(
            f"{type(self).__name__} has no dielectric description; Berreman/DTMM need layers "
            "made of materials (LCLayer, TwistedNematic, CLC, IsotropicLayer)"
        )

    @property
    def n_dielectric_slices(self) -> int:
        params = self.dielectric_params()
        if params is None:
            return 1
        return int(jnp.shape(jax.tree_util.tree_leaves(params)[0])[0])

    def slice_thickness(self):
        """Thickness of one dielectric slice (um)."""
        if not hasattr(self, "thickness"):
            raise NotImplementedError(f"{type(self).__name__} has a dielectric description but "
                                      "no thickness; define a thickness field or override "
                                      "slice_thickness()")
        return jnp.asarray(self.thickness) / self.n_dielectric_slices

    def dielectric_slices(self, wl):
        """All dielectric tensors as a stack ``(n, *batch, 3, 3)``."""
        params = self.dielectric_params()
        if params is None:
            return self.dielectric_slice(None, wl)[None]
        return jax.vmap(lambda p: self.dielectric_slice(p, wl))(params)

    # --- checks (eager, outside jit) -------------------------------------------------
    def sampling_warnings(self, dielectric: bool) -> list:
        """Problems with how this layer will be sampled (concrete values only).

        ``dielectric`` says whether the solver slices material layers (Berreman, DTMM, BPM,
        RayTracer). The Propagator calls this before compiling and warns about each item.
        """
        return []

    # --- composition --------------------------------------------------------------------
    def __rshift__(self, other):
        from ..structures.base import Structure

        return Structure([self]) >> other


@pytree_dataclass
class Rotated(Layer):
    """Any layer rotated by ``angle`` about the beam axis. Works for multi-slice layers;
    an array ``angle`` sweeps the rotation (e.g. a microscope stage)."""

    layer: Layer
    angle: ArrayLike = 0.0

    def _rotate(self, J):
        angle = jnp.asarray(self.angle)
        try:
            jnp.broadcast_shapes(angle.shape, J.shape[:-2])
        except ValueError:
            raise ValueError(
                f"rotation angle shape {angle.shape} does not broadcast with the layer's batch "
                f"shape {J.shape[:-2]}. Batch axes broadcast numpy-style from the right: to sweep "
                f"angles over a layer with grid axes, add trailing axes, e.g. "
                f"angles[:, None, None] for a (nx, ny) grid."
            ) from None
        return rotate(J, angle)

    def matrix(self, wl):
        return self._rotate(self.layer.matrix(wl))

    def slice_params(self):
        return self.layer.slice_params()

    def slice_matrix(self, p, wl):
        return self._rotate(self.layer.slice_matrix(p, wl))

    @property
    def has_dielectric(self):
        return self.layer.has_dielectric

    def dielectric_params(self):
        return self.layer.dielectric_params()

    def dielectric_slice(self, p, wl):
        eps = self.layer.dielectric_slice(p, wl)
        c, s = jnp.cos(self.angle), jnp.sin(self.angle)
        z, o = jnp.zeros_like(c), jnp.ones_like(c)
        R = jnp.stack([jnp.stack([c, -s, z], -1), jnp.stack([s, c, z], -1),
                       jnp.stack([z, z, o], -1)], -2)
        return matmul(matmul(R, eps), jnp.swapaxes(R, -1, -2))

    def slice_thickness(self):
        return self.layer.slice_thickness()

    def sampling_warnings(self, dielectric):
        return self.layer.sampling_warnings(dielectric)


@pytree_dataclass
class GenericLayer(Layer):
    """Wrap any Jones function ``fn(wl, *params) -> (..., 2, 2)``.

    ``fn`` is static and ``params`` are differentiable leaves. Define ``fn`` once at module
    level: a new lambda is a new static value, so building ``GenericLayer(lambda ...)`` inside
    a loop recompiles every time.
    """

    fn: Callable = static_field()
    params: tuple = ()

    def matrix(self, wl):
        return self.fn(check_scalar_wavelength(wl), *self.params)


@pytree_dataclass
class MatrixLayer(Layer):
    """A fixed, user-supplied Jones matrix (or batch of matrices), independent of wavelength."""

    M: ArrayLike

    def matrix(self, wl):
        check_scalar_wavelength(wl)
        return jnp.asarray(self.M)
