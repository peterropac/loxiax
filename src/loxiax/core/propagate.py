"""Ordered products of Jones-matrix stacks.

A stack ``Ms`` has shape ``(N, *batch, k, k)`` (``k = 2`` for Jones calculus); light
meets ``Ms[0]`` first, so the total is ``Ms[N-1] @ ... @ Ms[0]``. All functions are
differentiable and jit-able.

* :func:`product_scan`   - sequential ``lax.scan`` carrying the matrix (low memory)
* :func:`field_scan`     - sequential ``lax.scan`` carrying a Jones vector (fewest FLOPs)
* :func:`product_tree`   - pairwise reduction in ``ceil(log2 N)`` rounds (GPU friendly)
* :func:`partial_products` - all prefix products with ``lax.associative_scan``
* :func:`scan_with`      - scan that builds each matrix on the fly from per-slice inputs,
  so the full stack is never materialised

References
----------
Parallel prefix products: G. E. Blelloch, CMU-CS-90-190 (1990).
Full list: ``docs/references.md``.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from .matrices import matmul2, matvec2

__all__ = [
    "product_scan",
    "field_scan",
    "product_tree",
    "partial_products",
    "scan_with",
]


def scan_with(init, xs, make_matrix: Callable, *, vector: bool = False, remat: bool = False,
              record: bool = False, unroll: int = 1):
    """Sequentially apply ``make_matrix(x_i)`` for every slice ``x_i`` of the pytree ``xs``.

    ``init`` is the carried matrix ``(*batch, k, k)`` or vector ``(*batch, k)`` and must
    already have the final batch shape. With ``remat=True`` the per-slice matrix
    construction is recomputed in the backward pass instead of being stored.

    ``unroll`` slices are done per loop step (``lax.scan``'s ``unroll``): on GPUs this fuses
    several slices into one kernel and cuts the per-step launch cost.

    Returns the final carry, or ``(carry, history)`` with ``record=True`` where
    ``history[i]`` is the carry after slice ``i``.
    """

    def step(carry, x):
        M = make_matrix(x)
        new = matvec2(M, carry) if vector else matmul2(M, carry)
        new = new.astype(carry.dtype)
        return new, (new if record else None)

    if remat:
        step = jax.checkpoint(step)
    carry, history = jax.lax.scan(step, init, xs, unroll=unroll)
    return (carry, history) if record else carry


def _eye_like(Ms):
    return jnp.broadcast_to(jnp.eye(Ms.shape[-1], dtype=Ms.dtype), Ms.shape[1:])


def product_scan(Ms, *, remat: bool = False):
    """Total matrix of a stack with a sequential scan."""
    return scan_with(_eye_like(Ms), Ms, lambda M: M, remat=remat)


def field_scan(Ms, E, *, remat: bool = False):
    """Propagate vector(s) ``E`` through a stack with a sequential scan."""
    k = Ms.shape[-1]
    batch = jnp.broadcast_shapes(Ms.shape[1:-2], E.shape[:-1])
    Ms = jnp.broadcast_to(Ms, Ms.shape[:1] + batch + (k, k))
    init = jnp.broadcast_to(E.astype(Ms.dtype), batch + (k,))
    return scan_with(init, Ms, lambda M: M, vector=True, remat=remat)


def product_tree(Ms):
    """Total matrix of a stack by pairwise multiplication (log-depth)."""
    n = Ms.shape[0]
    size = 1 << max(n - 1, 0).bit_length()
    if size > n:
        pad = jnp.broadcast_to(jnp.eye(Ms.shape[-1], dtype=Ms.dtype), (size - n,) + Ms.shape[1:])
        Ms = jnp.concatenate([Ms, pad], axis=0)
    while Ms.shape[0] > 1:
        Ms = matmul2(Ms[1::2], Ms[0::2])
    return Ms[0]


def partial_products(Ms):
    """All prefix products: ``out[k] = Ms[k] @ ... @ Ms[0]``."""
    return jax.lax.associative_scan(lambda a, b: matmul2(b, a), Ms)
