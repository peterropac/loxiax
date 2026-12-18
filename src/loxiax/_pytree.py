"""Small helpers for frozen dataclasses registered as JAX pytrees.

``@pytree_dataclass`` turns a class into a frozen dataclass and registers it with
``jax.tree_util.register_dataclass``. Fields are pytree *leaves* (traced, differentiable)
unless declared with :func:`static_field`, in which case they become part of the tree
structure (hashable metadata such as slice counts or method names; changing them
triggers recompilation).

Do not transform field values in ``__post_init__``: JAX rebuilds these objects during
tracing with placeholder leaves, so construction must accept whatever it is given.
"""

import dataclasses

import jax

__all__ = ["pytree_dataclass", "static_field", "replace", "check_choice"]


def static_field(default=dataclasses.MISSING, **kwargs):
    """Declare a static (non-differentiable, hashable) dataclass field."""
    metadata = dict(kwargs.pop("metadata", {}) or {})
    metadata["static"] = True
    return dataclasses.field(default=default, metadata=metadata, **kwargs)


def pytree_dataclass(cls=None, **dataclass_kwargs):
    """Decorator: frozen dataclass + JAX pytree registration."""

    def wrap(c):
        dataclass_kwargs.setdefault("frozen", True)
        dc = dataclasses.dataclass(c, **dataclass_kwargs)
        return jax.tree_util.register_dataclass(dc)

    return wrap if cls is None else wrap(cls)


def replace(obj, **changes):
    """Return a copy of a pytree dataclass with some fields replaced."""
    return dataclasses.replace(obj, **changes)


def check_choice(owner, name, value, choices):
    """Raise a clear ``ValueError`` if ``value`` is not one of ``choices``.

    Use it in ``__post_init__`` on *static* fields only (it never changes a value).
    """
    if value not in choices:
        raise ValueError(f"{owner}: {name}={value!r} is not valid; use one of "
                         f"{', '.join(repr(c) for c in choices)}")
