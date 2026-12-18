"""Structure: an ordered sequence of layers (and nested structures)."""

import dataclasses

import jax.numpy as jnp

from .._pytree import pytree_dataclass
from ..layers.base import Layer, Rotated

__all__ = ["Structure"]


@pytree_dataclass(init=False)
class Structure:
    """Layers in the order light meets them; the total matrix is ``M_N ... M_2 M_1``.

    ``Structure`` is a pytree, so ``jax.grad(loss)(structure)`` returns a ``Structure`` of
    gradients. Build from any sequence of layers, or chain them with ``>>``:
    ``pol >> plate >> analyser``. The layers are stored as a tuple (immutable).
    """

    layers: tuple

    def __init__(self, layers=()):
        object.__setattr__(self, "layers", tuple(layers))

    # ----- composition -------------------------------------------------------------
    def __rshift__(self, other):
        if isinstance(other, Structure):
            return Structure(self.layers + other.layers)
        if isinstance(other, Layer):
            return Structure(self.layers + (other,))
        return NotImplemented

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return Structure(self.layers[i])
        return self.layers[i]

    def __iter__(self):
        return iter(self.layers)

    def replace_layer(self, i, layer):
        """Copy with layer ``i`` replaced."""
        layers = list(self.layers)
        layers[i] = layer
        return Structure(layers)

    def rotated(self, angle):
        """The whole structure rotated by ``angle`` about the beam (e.g. a sample stage)."""
        return Structure([Rotated(layer, angle) for layer in self.flat_layers()])

    def flat_layers(self):
        """All layers with nested structures expanded, in propagation order."""
        out = []
        for layer in self.layers:
            if isinstance(layer, Structure):
                out.extend(layer.flat_layers())
            elif isinstance(layer, Layer):
                out.append(layer)
            else:
                raise TypeError(f"Structure item {type(layer).__name__} ({layer!r:.60}) is not a "
                                "Layer or Structure; wrap matrices in lx.MatrixLayer")
        return out

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    def describe(self, wl=0.55) -> str:
        """Human-readable table of the layers: type, slices, batch shape, dielectric.

        ``batch`` is the shape of the layer's Jones matrices at ``wl`` without the slice
        axis; layers with a dielectric description work with Berreman/DTMM/BPM/RayTracer.
        """
        import jax

        rows = [("#", "layer", "slices", "batch", "dielectric")]
        for i, layer in enumerate(self.flat_layers()):
            try:
                shape = jax.eval_shape(lambda l=layer: l.matrices(wl)).shape[1:-2]
            except Exception as e:  # noqa: BLE001 - show the problem instead of failing
                shape = f"error: {type(e).__name__}"
            rows.append((str(i), type(layer).__name__, str(layer.n_slices), str(shape),
                         "yes" if layer.has_dielectric else "no"))
        widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
        lines = ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)).rstrip()
                 for r in rows]
        lines.append(f"total slices: {self.n_slices}")
        return "\n".join(lines)

    # ----- evaluation --------------------------------------------------------------
    @property
    def n_slices(self) -> int:
        return sum(layer.n_slices for layer in self.flat_layers())

    def matrices(self, wl):
        """All slices as one stack ``(n_slices, *batch, k, k)`` at a scalar wavelength."""
        blocks = [layer.matrices(wl) for layer in self.flat_layers()]
        if not blocks:
            raise ValueError("empty Structure")
        batch = jnp.broadcast_shapes(*[b.shape[1:-2] for b in blocks])
        dtype = jnp.result_type(*blocks)
        out = []
        for b in blocks:
            pad = (1,) * (len(batch) - (b.ndim - 3))
            b = b.reshape(b.shape[:1] + pad + b.shape[1:])
            out.append(jnp.broadcast_to(b, b.shape[:1] + batch + b.shape[-2:]).astype(dtype))
        return jnp.concatenate(out, axis=0)

    def matrix(self, wl):
        """Total matrix at a scalar wavelength (sequential product)."""
        from ..core.propagate import product_scan

        return product_scan(self.matrices(wl))
