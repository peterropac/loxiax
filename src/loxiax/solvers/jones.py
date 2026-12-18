"""Jones-calculus solvers: ordered products of transfer matrices.

The products are written for any matrix size ``k`` (2 for Jones calculus), so the same
solvers can multiply other transfer matrices later.
"""

import dataclasses
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp

from .._pytree import check_choice
from ..core import propagate as P
from ..core._numerics import on_accelerator
from ..core.matrices import matmul2, matvec2
from .base import Solver, SolverOutput, apply_jones

__all__ = ["JonesScan", "JonesTree", "JonesAssociative"]

#: slices per scan step on GPUs/TPUs with ``JonesScan(unroll="auto")``
UNROLL_ACCELERATOR = 8


def _apply(M, carry, field):
    if field:
        return matvec2(M, carry).astype(carry.dtype)
    return matmul2(M, carry).astype(carry.dtype)


@dataclasses.dataclass(frozen=True)
class JonesScan(Solver):
    """Sequential product with ``lax.scan``.

    mode
        ``"matrix"`` carries the total matrix (works for any input afterwards);
        ``"field"`` carries the Jones vector (half the work; needs ``E_in``).
    remat
        Recompute per-slice matrices in the backward pass instead of storing them.
    lazy
        Build slice matrices inside the scan, so the full stack is never materialised.
    unroll
        Slices per loop step. ``"auto"``: 8 on GPUs/TPUs (fewer, fused kernels; a GPU pays a
        fixed cost per step), 1 on CPUs (shorter compiles, no speed difference).

    With ``inside=True`` the carry after every slice is recorded at no extra cost.
    """

    mode: Literal["matrix", "field"] = "matrix"
    remat: bool = False
    lazy: bool = True
    unroll: int | Literal["auto"] = "auto"

    def __post_init__(self):
        check_choice("JonesScan", "mode", self.mode, ("matrix", "field"))
        u = self.unroll
        if not (u == "auto" or (isinstance(u, int) and not isinstance(u, bool) and u >= 1)):
            raise ValueError(f"JonesScan: unroll must be 'auto' or a positive int, got {u!r}")

    @property
    def needs_field(self):
        return self.mode == "field"

    @property
    def inside_kind(self):
        return self.mode

    def solve(self, structure, wl, E_in=None, inside=False):
        field = self.mode == "field"
        if field and E_in is None:
            raise ValueError("JonesScan(mode='field') needs an input field E_in")
        spec = jax.eval_shape(lambda s, x: s.matrices(x), structure, wl)
        k, batch, dtype = spec.shape[-1], spec.shape[1:-2], spec.dtype
        if field:
            batch = jnp.broadcast_shapes(batch, E_in.shape[:-1])
            carry = jnp.broadcast_to(E_in.astype(dtype), batch + (k,))
        else:
            carry = jnp.broadcast_to(jnp.eye(k, dtype=dtype), batch + (k, k))

        unroll = (UNROLL_ACCELERATOR if on_accelerator() else 1) if self.unroll == "auto" \
            else self.unroll
        history = []
        for layer in structure.flat_layers():
            params = layer.slice_params() if self.lazy else None
            if params is not None:
                make = lambda p, layer=layer: layer.slice_matrix(p, wl)  # noqa: E731
                xs = params
            else:
                Ms = layer.matrices(wl)
                if Ms.shape[0] == 1:
                    carry = _apply(Ms[0], carry, field)
                    if inside:
                        history.append(carry[None])
                    continue
                make, xs = (lambda M: M), Ms
            out = P.scan_with(carry, xs, make, vector=field, remat=self.remat, record=inside,
                              unroll=unroll)
            if inside:
                carry, hist = out
                history.append(hist)
            else:
                carry = out

        recorded = jnp.concatenate(history, axis=0) if inside else None
        if field:
            return SolverOutput(None, carry, recorded)
        return SolverOutput(carry, apply_jones(carry, E_in), recorded)


@dataclasses.dataclass(frozen=True)
class JonesTree(Solver):
    """Pairwise products in ``ceil(log2 N)`` rounds. Short dependency chains suit GPUs.

    Each layer's slices are reduced by their own tree, and the per-layer totals are then
    multiplied in order, so thin elements (polarisers, plates) are never broadcast to a
    texture's full ``(N, nx, ny)`` stack. A multi-slice layer's stack is materialised.
    """

    supports_inside: ClassVar[bool] = False

    def solve(self, structure, wl, E_in=None, inside=False):
        if inside:
            raise ValueError("JonesTree cannot record the state inside the structure")
        J = None
        for layer in structure.flat_layers():
            M = layer.matrix(wl) if layer.n_slices == 1 else P.product_tree(layer.matrices(wl))
            J = M if J is None else matmul2(M, J)
        return SolverOutput(J, apply_jones(J, E_in), None)


@dataclasses.dataclass(frozen=True)
class JonesAssociative(Solver):
    """All prefix products with ``lax.associative_scan`` (log-depth). Use it when you need
    the matrix after every slice on an accelerator."""

    def solve(self, structure, wl, E_in=None, inside=False):
        partials = P.partial_products(structure.matrices(wl))
        J = partials[-1]
        return SolverOutput(J, apply_jones(J, E_in), partials if inside else None)
