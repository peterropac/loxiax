"""Refractive-index dispersion models. Wavelengths are in micrometres.

Each model is a pytree dataclass whose coefficients are leaves, so they can be fitted or
optimised with ``jax.grad``. Call a model with a wavelength to get the index.

Wherever loxiax accepts an index, it takes either a number/array (wavelength-independent)
or a :class:`Dispersion` model. Plain Python functions are rejected: they would become
pytree leaves and break ``jax.jit``. Subclass :class:`Dispersion` for custom models.
"""

import jax.numpy as jnp
from jax.typing import ArrayLike

from .._pytree import check_choice, pytree_dataclass, static_field

__all__ = ["Dispersion", "Constant", "Cauchy", "Sellmeier", "Tabulated", "evaluate"]


class Dispersion:
    """Base class for dispersion models: decorate subclasses with ``@pytree_dataclass``
    and implement ``__call__(wl)``."""

    def __call__(self, wl):  # pragma: no cover - abstract
        raise NotImplementedError


@pytree_dataclass
class Constant(Dispersion):
    """Wavelength-independent index."""

    n: ArrayLike

    def __call__(self, wl):
        return jnp.asarray(self.n) + 0.0 * jnp.asarray(wl)


@pytree_dataclass
class Cauchy(Dispersion):
    """``n = A + B / wl^2 + C / wl^4`` (wl in um, B in um^2, C in um^4)."""

    A: ArrayLike
    B: ArrayLike = 0.0
    C: ArrayLike = 0.0

    def __call__(self, wl):
        wl2 = jnp.asarray(wl) ** 2
        return self.A + self.B / wl2 + self.C / wl2**2


@pytree_dataclass
class Sellmeier(Dispersion):
    """``n^2 = 1 + sum_i B_i wl^2 / (wl^2 - C_i)`` (wl in um, C_i in um^2).

    Valid away from the resonances ``wl^2 = C_i``, in the range the coefficients were fitted
    for. Where ``n^2 < 0`` (just above a resonance) the result is nan.
    """

    B: ArrayLike
    C: ArrayLike

    def __call__(self, wl):
        wl2 = jnp.asarray(wl)[..., None] ** 2
        B, C = jnp.atleast_1d(jnp.asarray(self.B)), jnp.atleast_1d(jnp.asarray(self.C))
        return jnp.sqrt(1.0 + jnp.sum(B * wl2 / (wl2 - C), axis=-1))


@pytree_dataclass
class Tabulated(Dispersion):
    """Linear interpolation of tabulated ``(wavelength, n)`` data (wavelength in um).

    ``extrapolate`` sets what happens outside the table: ``"nan"`` (default; makes
    out-of-range use visible), ``"clamp"`` (hold the end values) or ``"linear"``.
    """

    wavelengths: ArrayLike
    n: ArrayLike
    extrapolate: str = static_field("nan")

    def __post_init__(self):
        check_choice("Tabulated", "extrapolate", self.extrapolate, ("nan", "clamp", "linear"))

    def __call__(self, wl):
        wl = jnp.asarray(wl)
        xp, fp = jnp.asarray(self.wavelengths), jnp.asarray(self.n)
        if self.extrapolate == "clamp":
            return jnp.interp(wl, xp, fp)
        if self.extrapolate == "nan":
            return jnp.interp(wl, xp, fp, left=jnp.nan, right=jnp.nan)
        lo = fp[0] + (wl - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
        hi = fp[-1] + (wl - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
        return jnp.where(wl < xp[0], lo, jnp.where(wl > xp[-1], hi, jnp.interp(wl, xp, fp)))


def evaluate(n, wl):
    """Evaluate an index given as a number, an array, or a :class:`Dispersion` model."""
    if isinstance(n, Dispersion):
        return n(wl)
    if callable(n):
        raise TypeError(
            "indices must be numbers, arrays or loxiax Dispersion models (e.g. lx.Cauchy); "
            "plain functions cannot be traced as pytree leaves. Subclass lx.dispersion."
            "Dispersion with @lx.pytree_dataclass for a custom model."
        )
    return jnp.asarray(n)
