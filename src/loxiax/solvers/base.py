"""Solver interface.

A solver evaluates a :class:`~loxiax.Structure` at one *scalar* wavelength. The
:class:`~loxiax.Propagator` handles everything around it (mapping over wavelengths,
chunking, compilation, result packaging), so adding a new physical model means writing a
new solver, not touching the Propagator.

Solvers are frozen (hashable) dataclasses holding their own settings. Planned solvers
(Berreman 4x4, BPM, DTMM) will implement the same ``solve`` signature, with the field
generalised from Jones vectors to their own representation.
"""

import abc
import dataclasses
from typing import ClassVar, NamedTuple

import jax
import jax.numpy as jnp

from ..core.matrices import matmul2, matvec2

__all__ = ["Solver", "SolverOutput", "split_dielectric", "jones_product", "apply_jones",
           "GridSetup", "grid_setup"]


class SolverOutput(NamedTuple):
    """What a solver returns for one wavelength.

    J : total transmission matrix ``(*batch, 2, 2)``, or ``None`` if only fields are carried
    E_out : transmitted field ``(*batch, 2)``, or ``None`` without an input field
    inside : state after every slice ``(N, *batch, ...)`` (fields or matrices), or ``None``
    J_r : reflection matrix (solvers that model reflection), else ``None``
    E_r : reflected field, else ``None``
    residual : largest relative residual of an iterative solve (BPM's GMRES), else ``None``
    """

    J: object
    E_out: object = None
    inside: object = None
    J_r: object = None
    E_r: object = None
    residual: object = None


def split_dielectric(structure):
    """Split layers into ``(front, stack, back)``: idealised Jones elements before the first
    and after the last layer with a dielectric description, and the dielectric stack between.

    Raises if the stack contains a layer without a dielectric description.
    """
    layers = structure.flat_layers()
    idx = [i for i, layer in enumerate(layers) if layer.has_dielectric]
    if not idx:
        raise ValueError("this solver needs layers made of materials (LCLayer, TwistedNematic, "
                         "CLC, IsotropicLayer); the structure has none")
    first, last = idx[0], idx[-1]
    stack = layers[first:last + 1]
    bad = [type(layer).__name__ for layer in stack if not layer.has_dielectric]
    if bad:
        raise ValueError(f"idealised elements {bad} sit inside the dielectric stack; they may "
                         "only come before or after it")
    return layers[:first], stack, layers[last + 1:]


def jones_product(layers, wl):
    """Ordered product of the Jones matrices of ``layers`` (``None`` if empty)."""
    J = None
    for layer in layers:
        M = layer.matrix(wl)
        J = M if J is None else matmul2(M, J)
    return J


def apply_jones(J, E):
    """``J @ E`` for Jones matrices ``(..., 2, 2)`` and vectors ``(..., 2)`` (``None`` if E is)."""
    return None if E is None else matvec2(J, E)


class GridSetup(NamedTuple):
    """What grid solvers (DTMM, BPM, RayTracer) need before propagating."""

    front: list
    stack: list
    back: list
    dx: float
    dy: float
    batch: tuple
    E: jax.Array  # input field after the front elements, broadcast to ``batch + (2,)``


def grid_setup(solver, structure, wl, E_in, inside, exact_2d=False) -> GridSetup:
    """Shared prologue of the grid solvers: checks, dielectric split, grid shape, front
    elements applied to the input field."""
    name = type(solver).__name__
    if inside:
        raise ValueError(f"{name} cannot record the state inside")
    if E_in is None:
        raise ValueError(f"{name} needs an input field E_in")
    front, stack, back = split_dielectric(structure)
    dx = solver.dx
    dy = solver.dx if solver.dy is None else solver.dy
    shapes = [jax.eval_shape(lambda layer=layer: layer.dielectric_slices(wl)).shape[1:-2]
              for layer in stack]
    batch = jnp.broadcast_shapes(*shapes, E_in.shape[:-1])
    if exact_2d and len(batch) != 2:
        raise ValueError(f"{name} needs exactly two grid axes (nx, ny); got batch shape {batch}")
    if len(batch) < 2:
        raise ValueError(f"{name} needs a sample (or input field) with two grid axes (nx, ny)")
    E = jnp.broadcast_to(E_in.astype(jnp.result_type(1j)), batch + (2,))
    Jf = jones_product(front, wl)
    if Jf is not None:
        E = matvec2(Jf, E)
    return GridSetup(front, stack, back, dx, dy, batch, E)


@dataclasses.dataclass(frozen=True)
class Solver(abc.ABC):
    """Base class for solvers: frozen (hashable) dataclasses holding their settings.

    Subclasses implement :meth:`solve`. Keep settings hashable (numbers, strings, tuples,
    dispersion models), so equal propagators share compiled code.
    """

    #: whether the solver can record the state after every slice
    supports_inside: ClassVar[bool] = True
    #: whether the solver needs an input field (otherwise it computes the full matrix)
    needs_field: ClassVar[bool] = False
    #: what ``inside`` holds: ``"field"`` or ``"matrix"``
    inside_kind: ClassVar[str] = "matrix"
    #: whether the solver works from dielectric tensors (slices every material layer)
    uses_dielectric: ClassVar[bool] = False
    #: whether ``solve`` accepts ``k_parallel`` (tilted illumination, e.g. in a microscope)
    supports_k_parallel: ClassVar[bool] = False

    @abc.abstractmethod
    def solve(self, structure, wl, E_in=None, inside: bool = False) -> SolverOutput:
        """Evaluate ``structure`` at one scalar wavelength ``wl`` (um)."""
