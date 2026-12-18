"""loxiax: differentiable, GPU-accelerated Jones calculus in JAX.

* ``loxiax.core`` - pure jit-able functions (matrices, propagation, analysis, LC, colour).
* objects - materials (:class:`Uniaxial`), :class:`Layer` subclasses, :class:`Structure`
  (JAX pytrees, so they work with ``jax.jit``, ``jax.grad`` and ``jax.vmap``), solvers
  (:class:`JonesScan`, ...) and the :class:`Propagator` that maps them over wavelengths.

Units: lengths in micrometres, angles in radians. Conventions follow Wikipedia's
"Jones calculus" article; see ``CONVENTIONS.md``.
"""

from . import core, layers, solvers, structures, units
from ._pytree import pytree_dataclass, replace, static_field
from .config import complex_dtype, enable_cache, enable_x64, real_dtype, x64_enabled
from .core import analysis, color, diffraction, dispersion, fields
from .core.dispersion import Cauchy, Constant, Dispersion, Sellmeier, Tabulated
from .layers import (
    CLC,
    CircularPolarizer,
    CircularRetarder,
    Diattenuator,
    EllipticalRetarder,
    GenericLayer,
    HalfWavePlate,
    IsotropicLayer,
    Layer,
    LCLayer,
    MatrixLayer,
    Polarizer,
    QuarterWavePlate,
    Retarder,
    RetarderStack,
    Rotated,
    Rotator,
    Stacked,
    TwistedNematic,
    Waveplate,
)
from .materials import Birefringence, Isotropic, Uniaxial
from .microscope import Micrograph, Microscope
from .propagator import Propagator, propagate
from .result import Result
from .solvers import (
    BPM,
    DTMM,
    Berreman,
    JonesAssociative,
    JonesScan,
    JonesTree,
    RayTracer,
    Solver,
)
from .structures import (
    Structure,
    between_polarizers,
    circular_polarizer_sheet,
    crossed_polarizers,
    lyot_filter,
    parallel_polarizers,
    solc_fan,
    solc_folded,
)
from .units import deg, mm, nm, rad, um
from .utils import combine, partition

try:
    from importlib.metadata import version as _version

    __version__ = _version("loxiax")  # single source: pyproject.toml
except Exception:  # noqa: BLE001 - not installed (e.g. run from a source tree)
    __version__ = "0+unknown"

__all__ = [
    "analysis", "Berreman", "between_polarizers", "Birefringence", "BPM", "Cauchy",
    "circular_polarizer_sheet", "CircularPolarizer", "CircularRetarder", "CLC", "color",
    "combine", "complex_dtype", "Constant", "core", "crossed_polarizers", "deg",
    "Diattenuator", "diffraction", "Dispersion", "dispersion", "DTMM", "EllipticalRetarder",
    "enable_cache", "enable_x64", "fields", "GenericLayer", "HalfWavePlate", "Isotropic",
    "IsotropicLayer",
    "JonesAssociative", "JonesScan", "JonesTree", "Layer", "layers", "LCLayer", "lyot_filter",
    "MatrixLayer", "Micrograph", "Microscope", "mm", "nm", "parallel_polarizers", "partition",
    "Polarizer", "propagate",
    "Propagator", "pytree_dataclass", "QuarterWavePlate", "rad", "RayTracer", "real_dtype",
    "replace", "Result", "Retarder", "RetarderStack", "Rotated", "Rotator", "Sellmeier",
    "solc_fan", "solc_folded", "Solver", "solvers", "Stacked", "static_field", "Structure",
    "structures", "Tabulated", "TwistedNematic", "um", "Uniaxial", "units", "Waveplate",
    "x64_enabled",
]
