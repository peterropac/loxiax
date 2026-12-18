"""Ready-made structures. All return a :class:`Structure` (a pytree), so their parameters
remain differentiable. Lengths in um, angles in radians."""

import jax.numpy as jnp

from ..layers.linear import Polarizer, QuarterWavePlate, Waveplate
from ..layers.stacked import RetarderStack
from .base import Structure

__all__ = [
    "between_polarizers",
    "crossed_polarizers",
    "parallel_polarizers",
    "circular_polarizer_sheet",
    "solc_folded",
    "solc_fan",
    "lyot_filter",
]


def between_polarizers(inner, polarizer=0.0, analyzer=jnp.pi / 2):
    """Sandwich a layer or structure between a polariser and an analyser."""
    inner_layers = inner.layers if isinstance(inner, Structure) else [inner]
    return Structure([Polarizer(polarizer), *inner_layers, Polarizer(analyzer)])


def crossed_polarizers(inner, polarizer=0.0):
    """``inner`` between crossed polarisers."""
    return between_polarizers(inner, polarizer, polarizer + jnp.pi / 2)


def parallel_polarizers(inner, polarizer=0.0):
    """``inner`` between parallel polarisers."""
    return between_polarizers(inner, polarizer, polarizer)


def circular_polarizer_sheet(angle=0.0, handedness=1, wl0=None):
    """Practical circular polariser: linear polariser + quarter-wave plate at +/-45 deg.

    For unpolarised or arbitrary input it emits right- (``+1``) or left-circular (``-1``)
    light in the Wikipedia convention.
    """
    return Structure([Polarizer(angle), QuarterWavePlate(angle + handedness * jnp.pi / 4, wl0)])


def solc_folded(n_plates, retardance=jnp.pi, wl0=None, polarizer=0.0):
    """Folded Solc filter: plates at alternating azimuths +/-rho, rho = pi / (4 N), crossed
    polarisers. Full transmission where the plates are half-wave."""
    rho = jnp.pi / (4 * n_plates)
    angles = polarizer + rho * jnp.where(jnp.arange(n_plates) % 2 == 0, 1.0, -1.0)
    return crossed_polarizers(RetarderStack(angles, retardance, wl0), polarizer)


def solc_fan(n_plates, retardance=2 * jnp.pi, wl0=None, polarizer=0.0):
    """Fan Solc filter: plates at azimuths (2k - 1) rho, rho = pi / (4 N), parallel
    polarisers. Full transmission where the plates are full-wave."""
    rho = jnp.pi / (4 * n_plates)
    angles = polarizer + rho * (2 * jnp.arange(1, n_plates + 1) - 1)
    return parallel_polarizers(RetarderStack(angles, retardance, wl0), polarizer)


def lyot_filter(thicknesses, dn, polarizer=0.0):
    """Lyot filter: plates (optic axis at 45 deg to the polarisers) each followed by a
    parallel polariser. Ideal transmission ``prod_k cos^2(Gamma_k / 2)``."""
    layers = [Polarizer(polarizer)]
    for d in thicknesses:
        layers += [Waveplate(d, dn, polarizer + jnp.pi / 4), Polarizer(polarizer)]
    return Structure(layers)
