"""Berreman 4x4 solver: exact plane-wave solution of stratified anisotropic media."""

import dataclasses
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from .._pytree import check_choice
from ..core import berreman as B
from ..core import propagate as P
from ..core._numerics import matmul, on_accelerator, safe_sqrt
from ..core.dispersion import Dispersion, evaluate
from .base import Solver, SolverOutput, apply_jones, jones_product, split_dielectric

__all__ = ["Berreman"]


@dataclasses.dataclass(frozen=True)
class Berreman(Solver):
    """Berreman 4x4 transfer-matrix solver.

    Solves Maxwell's equations exactly for a plane wave in a stack of homogeneous slices
    (each slice may be any anisotropic, absorbing medium): multiple reflections, interference,
    Fresnel losses, oblique incidence and the Bragg band of cholesterics are all included.

    Parameters
    ----------
    n_in, n_out
        Indices of the incidence and exit media: numbers or dispersion models
        (e.g. ``lx.Sellmeier`` for a glass substrate).
    angle
        Angle of incidence in the incidence medium (radians); the plane of incidence is xz
        (rotate the structure for other planes). A tuple sweeps angles as a batch axis.
    product
        ``"auto"`` (default: ``"tree"`` on GPU/TPU, ``"scan"`` on CPU), ``"scan"``
        (sequential, slice matrices built on the fly) or ``"tree"`` (log-depth; far faster
        on GPUs, where a scan launches one small kernel per slice).

    Results: ``J`` is the flux-normalised transmission matrix (``|J E|^2`` is the
    transmittance) and ``J_r`` the reflection matrix, both in the (p, s) basis, which is (x, y)
    at normal incidence. Absolute propagation phases are kept. Idealised elements
    (polarisers, abstract retarders) may come before or after the material stack and are
    applied there as thin, non-reflecting elements; reflection is reported at the front face
    of the material stack.

    Thick slices under total internal reflection make ``expm`` numerically unstable
    (growing evanescent modes); slice such layers more finely.
    """

    n_in: float | Dispersion = 1.0
    n_out: float | Dispersion = 1.0
    angle: float | tuple = 0.0
    product: Literal["auto", "scan", "tree"] = "auto"

    supports_inside = False
    uses_dielectric = True

    def __post_init__(self):
        check_choice("Berreman", "product", self.product, ("auto", "scan", "tree"))
        # concrete numbers/arrays -> Python floats (tuples for sweeps), so the solver stays
        # hashable and Propagators that use it share compiled code
        for name in ("n_in", "n_out", "angle"):
            value = getattr(self, name)
            if isinstance(value, (int, float, tuple, Dispersion, jax.core.Tracer)):
                continue
            arr = np.asarray(value)
            if arr.dtype.kind not in "iuf" or (arr.ndim and name != "angle"):
                continue  # complex or array-valued index: leave as is
            new = float(arr) if arr.ndim == 0 else tuple(float(x) for x in arr.ravel())
            object.__setattr__(self, name, new)

    def solve(self, structure, wl, E_in=None, inside=False):
        if inside:
            raise ValueError("Berreman cannot record the state inside")
        front, stack, back = split_dielectric(structure)
        n_in, n_out = evaluate(self.n_in, wl), evaluate(self.n_out, wl)
        xi = n_in * jnp.sin(jnp.asarray(self.angle))

        def make(layer):
            dz = layer.slice_thickness()
            return lambda p: B.slice_transfer(layer.dielectric_slice(p, wl), dz, wl, xi)

        shapes = [jax.eval_shape(lambda layer=layer: layer.dielectric_slices(wl)).shape[1:-2]
                  for layer in stack]
        batch = jnp.broadcast_shapes(*shapes, jnp.shape(xi))

        product = self.product
        if product == "auto":  # log-depth products on accelerators, scans on CPU
            product = "tree" if on_accelerator() else "scan"
        if product == "scan":
            M = jnp.broadcast_to(jnp.eye(4, dtype=jnp.result_type(1j)), batch + (4, 4))
            for layer in stack:
                params = layer.dielectric_params()
                if params is None:
                    M = matmul(make(layer)(None), M)
                else:
                    M = P.scan_with(M, params, make(layer))
        else:
            blocks = []
            for layer in stack:
                params = layer.dielectric_params()
                Ps = make(layer)(None)[None] if params is None else jax.vmap(make(layer))(params)
                pad = (1,) * (len(batch) - (Ps.ndim - 3))
                Ps = Ps.reshape(Ps.shape[:1] + pad + Ps.shape[1:])
                blocks.append(jnp.broadcast_to(Ps, Ps.shape[:1] + batch + (4, 4)))
            M = P.product_tree(jnp.concatenate(blocks, axis=0))

        t, r, flux = B.solve_stack(M, n_in, n_out, xi)
        t = t * safe_sqrt(flux)[..., None, None]  # flux = 0 under TIR: finite gradient
        Jf, Jb = jones_product(front, wl), jones_product(back, wl)
        J = t if Jf is None else matmul(t, Jf)
        J = J if Jb is None else matmul(Jb, J)
        J_r = r if Jf is None else matmul(r, Jf)
        return SolverOutput(J, apply_jones(J, E_in), None, J_r, apply_jones(J_r, E_in))
