"""Geometric-optics ray-tracing solver for large, slowly varying uniaxial samples."""

import dataclasses
from typing import Literal

import jax
import jax.numpy as jnp

from .._pytree import check_choice
from ..core import raytrace as R
from ..core._numerics import full_precision
from ..layers.base import Rotated
from ..layers.isotropic import IsotropicLayer
from .base import Solver, SolverOutput, apply_jones, grid_setup, jones_product

__all__ = ["RayTracer"]


def _unit2(v):
    t = v[..., :2]
    return t / jnp.linalg.norm(t, axis=-1, keepdims=True)


def _indices(layer, wl):
    inner = layer
    while isinstance(inner, Rotated):
        inner = inner.layer
    if isinstance(inner, IsotropicLayer):
        return None
    material = getattr(inner, "material", None)
    if material is None or not hasattr(material, "indices"):
        raise ValueError(f"RayTracer needs uniaxial layers with a material; got "
                         f"{type(inner).__name__}")
    return material.indices(wl)


@dataclasses.dataclass(frozen=True)
class RayTracer(Solver):
    """Hamiltonian ray tracing (geometric optics) through uniaxial layers on a grid.

    Ordinary and extraordinary rays are launched at normal incidence from every pixel
    (``supersample**2`` rays per pixel), bent by the director field (extraordinary rays
    follow index gradients and walk off), and carry phase and a transported polarisation
    vector (adiabatic following: no o/e mode coupling, i.e. the Mauguin regime).
    Amplitudes follow from ray-tube compression (the Jacobian of exit vs. launch position,
    computed by forward-mode autodiff), and both ray families are deposited coherently back
    onto the pixel grid. See :mod:`loxiax.core.raytrace`.

    The pixel grid is periodic in x and y (rays leaving one edge re-enter at the other).
    Valid when the texture varies on scales much larger than the wavelength. Much cheaper
    than wave methods for thick, large samples; no diffraction, so fine features and
    caustics are not resolved (use DTMM/BPM there, or propagate the output field with
    :mod:`loxiax.core.diffraction`). Rays are re-launched at normal incidence in each
    layer; Fresnel losses and reflections are neglected. Isotropic layers add only phase.

    Parameters
    ----------
    dx, dy : pixel spacing (um)
    steps_per_slice : RK4 steps per dielectric slice
    supersample : rays per pixel along each axis
    amplitude : ``"jacobian"`` (energy-conserving ray-tube amplitudes) or ``"none"``
    min_tube_area : lower bound on the relative ray-tube area ``|det dx_exit/dx_0|``, which
        caps amplitudes at caustics (``1 / sqrt(min_tube_area)``) instead of returning inf
    """

    dx: float
    dy: float | None = None
    steps_per_slice: int = 2
    supersample: int = 1
    amplitude: Literal["jacobian", "none"] = "jacobian"
    min_tube_area: float = 1e-6

    needs_field = True
    uses_dielectric = True
    supports_inside = False
    inside_kind = "field"

    def __post_init__(self):
        check_choice("RayTracer", "amplitude", self.amplitude, ("jacobian", "none"))

    def solve(self, structure, wl, E_in=None, inside=False):
        front, stack, back, dx, dy, batch, E = grid_setup(self, structure, wl, E_in, inside,
                                                          exact_2d=True)
        nx, ny = batch
        k0 = 2 * jnp.pi / wl

        s = self.supersample
        off = ((jnp.arange(s) + 0.5) / s - 0.5)
        px, py = jnp.meshgrid(jnp.arange(nx), jnp.arange(ny), indexing="ij")
        x0 = (px[:, :, None, None] + off[None, None, :, None]) * dx
        y0 = (py[:, :, None, None] + off[None, None, None, :]) * dy
        x0 = jnp.broadcast_to(x0, (nx, ny, s, s)).reshape(-1)
        y0 = jnp.broadcast_to(y0, (nx, ny, s, s)).reshape(-1)
        pix = jnp.broadcast_to(jnp.arange(nx * ny).reshape(nx, ny, 1, 1), (nx, ny, s, s))
        pix = pix.reshape(-1)

        for layer in stack:
            idx = _indices(layer, wl)
            n_sl = layer.n_dielectric_slices
            L = layer.slice_thickness() * n_sl
            if idx is None:  # isotropic: straight rays, uniform phase
                n = jnp.sqrt(layer.dielectric_slice(None, wl)[..., 0, 0])
                E = E * jnp.exp(1j * k0 * n * L)[..., None]
                continue
            no, ne = idx
            eps_grid = jnp.broadcast_to(layer.dielectric_slices(wl), (n_sl, nx, ny, 3, 3))
            dz = layer.slice_thickness()

            def eps_fn(r, eps_grid=eps_grid, dz=dz):
                return R.interpolate(eps_grid, dz, dx, dy, r)

            E_rays = E.reshape(nx * ny, 2)[pix]
            refs = {"o": jnp.array([0.0, 1.0, 0.0]), "e": jnp.array([1.0, 0.0, 0.0])}

            def entrance(x, y, eps_fn=eps_fn, no=no, ne=ne, refs=refs):
                eps0 = eps_fn(jnp.array([x, y, 0.0]))
                n0 = R.principal_axis(eps0, no)
                vecs = []
                for mode in ("o", "e"):
                    k = jnp.array([0.0, 0.0, R.launch_kz(eps0, no, ne, k0, mode)])
                    vecs.append(R.mode_vector(k, n0, eps0, mode, refs[mode]))
                return n0, vecs[0], vecs[1]

            n0, e_o, e_e = jax.vmap(entrance)(x0, y0)
            # transverse polarisations, normalised so |E_perp|^2 carries the mode's power
            # (the extraordinary field's z component does not reach the exit medium)
            basis = jnp.stack([_unit2(e_o), _unit2(e_e)], axis=-1)  # (rays, 2, 2)
            with full_precision():
                amps = jnp.linalg.solve(basis, E_rays[..., None])[..., 0]  # (rays, 2): o, e

            new = jnp.zeros((nx, ny, 2), E.dtype)
            n_steps = n_sl * self.steps_per_slice
            for m, mode in enumerate(("o", "e")):
                e_start = (e_o, e_e)[m]

                def one(x, y, n_init, e0, mode=mode, eps_fn=eps_fn, no=no, ne=ne, L=L,
                        n_steps=n_steps):
                    def f(xy):
                        xe, ye, phi, ev, kv = R.trace(xy[0], xy[1], eps_fn, no, ne, k0, mode,
                                                      L, n_steps, n_init, e0)
                        return jnp.stack([xe, ye]), (phi, ev, kv)

                    xy = jnp.stack([x, y])
                    if self.amplitude == "jacobian":
                        # the exit position rides along as aux, so rays are traced once
                        def g(q):
                            exit_q, aux = f(q)
                            return exit_q, (exit_q, *aux)

                        jac, (exit_xy, phi, ev, kv) = jax.jacfwd(g, has_aux=True)(xy)
                        # clamp at caustics, where the ray-tube area -> 0 and 1/sqrt -> inf
                        det = jnp.maximum(jnp.abs(jnp.linalg.det(jac)), self.min_tube_area)
                        a = 1.0 / jnp.sqrt(det)
                    else:
                        exit_xy, (phi, ev, kv) = f(xy)
                        a = 1.0
                    return exit_xy, phi, ev, kv, a

                exit_xy, phi, ev, kv, a = jax.vmap(one)(x0, y0, n0, e_start)
                vals = (amps[:, m] * a * jnp.exp(1j * phi))[:, None] * _unit2(ev)
                field, _ = R.deposit(exit_xy[:, 0], exit_xy[:, 1], vals, nx, ny, dx, dy,
                                     kv[:, 0], kv[:, 1])
                new = new + field
            E = new

        Jb = jones_product(back, wl)
        if Jb is not None:
            E = apply_jones(Jb, E)
        return SolverOutput(None, E)
