"""Propagation results."""

from typing import Literal

import jax
import jax.numpy as jnp

from ._pytree import pytree_dataclass, static_field
from .core import analysis
from .core._numerics import einsum

__all__ = ["Result"]


def _apply(J, E):
    return einsum("...ij,...j->...i", J, jnp.asarray(E))


@pytree_dataclass
class Result:
    """Output of a :class:`~loxiax.Propagator`.

    Axes: wavelength axes first (the shape of ``wl``), then the structure's batch axes.

    Attributes
    ----------
    J : total Jones matrix ``(*wl.shape, *batch, 2, 2)``, or ``None`` for field-carrying
        solvers (``"scan_vector"``, DTMM, BPM, RayTracer, and ``"auto"`` with ``E_in``)
    E_out : output Jones vectors ``(*wl.shape, *batch, 2)``, or ``None`` without ``E_in``
    inside : state after every slice ``(W?, N, ...)`` (with ``inside=True``)
    wl : the wavelengths used
    E_in : the input field, if one was given
    inside_kind : ``"field"`` or ``"matrix"``: what ``inside`` holds
    J_r, E_r : reflection matrix and reflected field (solvers that model reflection)
    residual : largest relative GMRES residual per wavelength (BPM), else ``None``
    """

    J: jax.Array | None = None
    E_out: jax.Array | None = None
    inside: jax.Array | None = None
    wl: jax.Array | None = None
    E_in: jax.Array | None = None
    inside_kind: Literal["field", "matrix"] | None = static_field(None)
    J_r: jax.Array | None = None
    E_r: jax.Array | None = None
    residual: jax.Array | None = None

    def _need(self, name):
        value = getattr(self, name)
        if value is None:
            hint = ""
            if name == "J":
                hint = (" (field-carrying solvers return only E_out; solver='auto' with E_in "
                        "picks one: pass solver='scan' to keep the full matrix)")
            raise ValueError(f"Result has no {name!r}; change the propagation settings{hint}")
        return value

    def _output(self):
        if self.E_out is not None:
            return self.E_out
        if self.J is not None and self.E_in is not None:
            return _apply(self.J, self.E_in)
        raise ValueError("no output field: pass E_in to the Propagator, or use intensity_for(E)")

    @property
    def intensity(self):
        """Output intensity ``|E_out|^2``.

        >>> import loxiax as lx
        >>> r = lx.propagate(lx.Polarizer(0.0), 0.55, lx.fields.diagonal())
        >>> round(float(r.intensity), 3)
        0.5
        """
        return analysis.intensity(self._output())

    @property
    def stokes(self):
        """Stokes vectors of the output field."""
        return analysis.stokes(self._output())

    @property
    def mueller(self):
        """Mueller matrices of the total Jones matrix."""
        return analysis.mueller_from_jones(self._need("J"))

    @property
    def reflectance(self):
        """Reflected intensity ``|E_r|^2`` (reflection-capable solvers, with ``E_in``)."""
        if self.E_r is None:
            raise ValueError("no reflected field: use a reflection-capable solver "
                             "(lx.Berreman) and pass E_in")
        return analysis.intensity(self.E_r)

    def reflectance_for(self, E_in):
        """Reflected intensity for any input, from the reflection matrix."""
        return analysis.intensity(_apply(self._need("J_r"), E_in))

    def output_for(self, E_in):
        """Output field for any input Jones vector(s), using the total matrix."""
        return _apply(self._need("J"), E_in)

    def intensity_for(self, E_in):
        """Output intensity for any input Jones vector(s)."""
        return analysis.intensity(self.output_for(E_in))

    def transmission_for(self, E_in):
        """Intensity transmission ``|J E|^2 / |E|^2`` for any input."""
        return analysis.transmission(self._need("J"), jnp.asarray(E_in))

    def inside_fields(self, E_in=None):
        """Field after every slice ``(W?, N, ..., 2)``.

        Uses the recorded fields directly, or applies recorded matrices to ``E_in`` (default:
        the propagator's input field).
        """
        inside = self._need("inside")
        if self.inside_kind == "field":
            return inside
        E = self.E_in if E_in is None else E_in
        if E is None:
            raise ValueError("recorded matrices need an input field: inside_fields(E_in)")
        return _apply(inside, E)
