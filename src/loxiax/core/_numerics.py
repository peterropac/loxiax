"""Numerically careful elementary operations.

Gradient safety: ``jnp.where(cond, f(x), g)`` still differentiates ``f`` where ``cond`` is
false, so an infinite derivative there turns into ``nan`` (``inf * 0``). The "double where"
below feeds ``f`` a harmless value on the masked branch, which keeps gradients finite.

Full-precision products: on NVIDIA GPUs (Ampere and newer) JAX computes float32 matrix
products in TF32 by default, which keeps only ~3 significant digits. loxiax therefore does
every matrix product with ``precision=HIGHEST`` (:func:`matmul`, :func:`einsum`,
:func:`dot`, :func:`tensordot`) and runs library calls that multiply matrices internally
under :func:`full_precision`. ``tests/test_precision.py`` checks the lowered programs.
"""

import contextlib

import jax
import jax.numpy as jnp
from jax import lax

__all__ = ["safe_sqrt", "safe_div", "safe_norm", "HIGHEST", "matmul", "einsum", "dot",
           "tensordot", "full_precision", "on_accelerator"]

HIGHEST = lax.Precision.HIGHEST


def matmul(a, b):
    """``a @ b`` in full precision (no TF32 on GPUs)."""
    return jnp.matmul(a, b, precision=HIGHEST)


def einsum(spec, *operands):
    """``jnp.einsum`` in full precision (no TF32 on GPUs)."""
    return jnp.einsum(spec, *operands, precision=HIGHEST)


def dot(a, b):
    """``jnp.dot`` in full precision (no TF32 on GPUs)."""
    return jnp.dot(a, b, precision=HIGHEST)


def tensordot(a, b, axes):
    """``jnp.tensordot`` in full precision (no TF32 on GPUs)."""
    return jnp.tensordot(a, b, axes=axes, precision=HIGHEST)


def full_precision():
    """Context manager: every matrix product traced inside uses full precision.

    For library calls that multiply matrices internally (``expm``, ``solve``, GMRES) and as
    a catch-all around propagation (covers user-written layers too).
    """
    return jax.default_matmul_precision("highest") if hasattr(
        jax, "default_matmul_precision") else contextlib.nullcontext()


def safe_sqrt(x):
    """``sqrt(x)`` for real ``x >= 0`` with a finite (zero) gradient at ``x = 0``."""
    x = jnp.asarray(x)
    pos = x > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def safe_div(num, den, fill=0.0):
    """``num / den``, returning ``fill`` (with zero gradient) where ``den == 0``."""
    den = jnp.asarray(den)
    ok = den != 0
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), fill)


def safe_norm(x, axis=-1, keepdims=False):
    """Euclidean norm with a finite gradient at the zero vector."""
    return safe_sqrt(jnp.sum(jnp.abs(x) ** 2, axis=axis, keepdims=keepdims))


def on_accelerator() -> bool:
    """Whether computations traced now run on a GPU/TPU: the default device if one is set
    (``jax.default_device``), else the default backend. Used by the ``"auto"`` choices."""
    dev = jax.config.jax_default_device
    if dev is None:
        return jax.default_backend() != "cpu"
    if isinstance(dev, str):
        return dev != "cpu"
    return getattr(dev, "platform", "cpu") != "cpu"
