"""Pure, jit-able JAX kernels (the functional tier of loxiax)."""

from . import (
    analysis,
    berreman,
    bpm,
    color,
    conventions,
    dielectric,
    diffraction,
    dispersion,
    fields,
    lc,
    matrices,
    modifiers,
    propagate,
    raytrace,
)
from .analysis import (
    azimuth,
    degree_of_polarization,
    ellipticity,
    intensity,
    mueller_from_jones,
    poincare,
    spectral_average,
    stokes,
    stokes_from_coherency,
    transmission,
)
from .lc import (
    director_to_angles,
    effective_index,
    slice_matrices,
    slice_retardation,
    twist_profile,
    uniform_twist_matrix,
)
from .matrices import (
    circular_polarizer,
    circular_retarder,
    diattenuator,
    elliptical_retarder,
    half_wave_plate,
    identity,
    linear_polarizer,
    linear_retarder,
    mat2,
    quarter_wave_plate,
    rotate,
    rotation,
    rotator,
    scaled_retardance,
)
from .modifiers import reverse_matrix, reversed_direction, rotated, scaled_wavelength, sequence
from .propagate import field_scan, partial_products, product_scan, product_tree, scan_with

__all__ = [
    "analysis", "azimuth", "berreman", "bpm", "circular_polarizer", "circular_retarder",
    "color", "conventions", "degree_of_polarization", "diattenuator", "dielectric",
    "diffraction", "director_to_angles", "dispersion", "effective_index",
    "elliptical_retarder", "ellipticity", "field_scan", "fields", "half_wave_plate",
    "identity", "intensity", "lc", "linear_polarizer", "linear_retarder", "mat2", "matrices",
    "modifiers", "mueller_from_jones", "partial_products", "poincare", "product_scan",
    "product_tree", "propagate", "quarter_wave_plate", "raytrace", "reverse_matrix",
    "reversed_direction", "rotate", "rotated", "rotation", "rotator", "scaled_retardance",
    "scaled_wavelength", "scan_with", "sequence", "slice_matrices", "slice_retardation",
    "spectral_average", "stokes", "stokes_from_coherency", "transmission", "twist_profile",
    "uniform_twist_matrix",
]
