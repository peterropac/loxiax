"""Optimisation helpers: split a pytree into trainable and frozen parts and merge it back."""

import jax

__all__ = ["partition", "combine"]


def partition(tree, filter_spec):
    """Split ``tree`` into ``(trainable, frozen)`` with ``None`` placeholders.

    ``filter_spec`` is either a function ``leaf -> bool`` or a pytree of booleans with the
    same structure as ``tree``. Differentiate with respect to ``trainable`` only::

        trainable, frozen = partition(structure, mask)
        grads = jax.grad(lambda t: loss(combine(t, frozen)))(trainable)
    """
    if callable(filter_spec):
        mask = jax.tree_util.tree_map(filter_spec, tree)
    else:
        mask = filter_spec
    trainable = jax.tree_util.tree_map(lambda m, x: x if m else None, mask, tree)
    frozen = jax.tree_util.tree_map(lambda m, x: None if m else x, mask, tree)
    return trainable, frozen


def combine(*trees):
    """Merge trees produced by :func:`partition` (the first non-``None`` leaf wins)."""

    def pick(*xs):
        for x in xs:
            if x is not None:
                return x
        return None

    return jax.tree_util.tree_map(pick, *trees, is_leaf=lambda x: x is None)
