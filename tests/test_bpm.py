"""BPM solver: Jones limit, paraxial diffraction, walk-off, power, gradients."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import loxiax as lx
from loxiax.core import fields as F

pytestmark = pytest.mark.slow

MAT = lx.Uniaxial(1.5, 1.7)


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def strip_beam(nx=256, dx=0.5, w0=6.0, pol=(1.0, 0.0)):
    """Gaussian varying along x only (ny = 2), so the exact theory is the 1D one."""
    x = (jnp.arange(nx) - nx / 2) * dx
    return x, jnp.exp(-(x / w0) ** 2)[:, None, None] * jnp.ones((nx, 2, 1)) * jnp.array(pol)


def tilted_layer(nx, L, tilt, twist=0.0, nz=40):
    return lx.LCLayer(L, MAT, jnp.full((nz, nx, 2), tilt), jnp.full((nz, nx, 2), twist))


def test_uniform_sample_reduces_to_jones():
    tilt = jnp.full((20, 8, 8), 0.3)
    twist = jnp.linspace(0, 1.2, 20)[:, None, None] * jnp.ones((20, 8, 8))
    cell = lx.crossed_polarizers(lx.LCLayer(5.0, MAT, tilt, twist))
    wl = jnp.array([0.45, 0.55])
    Tb = lx.Propagator(lx.BPM(dx=0.5))(cell, wl, F.horizontal()).intensity
    Tj = lx.Propagator()(cell, wl, F.horizontal()).intensity
    close(Tb, Tj, 1e-12)
    # absolute phase of an isotropic slab
    E = lx.Propagator(lx.BPM(dx=0.5))(lx.IsotropicLayer(1.234, 1.5), 0.55,
                                      jnp.ones((8, 8, 1)) * F.horizontal()).E_out
    close(E[..., 0], jnp.exp(1j * 2 * jnp.pi / 0.55 * 1.5 * 1.234), 1e-10)


def test_paraxial_gaussian_in_glass():
    x, E0 = strip_beam(nx=512, w0=6.0)
    n, wl, L = 1.5, 0.5, 100.0
    E = lx.Propagator(lx.BPM(dx=0.5))(lx.LCLayer(L, lx.Uniaxial(n, n), jnp.zeros((50, 1, 1))),
                                      wl, E0).E_out
    I = lx.analysis.intensity(E)[:, 0]
    zR = jnp.pi * 6.0**2 * n / wl
    close(I.max(), 1 / jnp.sqrt(1 + (L / zR) ** 2), 1e-5)  # 1D Gaussian beam
    close(I.sum(), (jnp.abs(E0[:, 0, 0]) ** 2).sum(), 1e-8)


@pytest.mark.parametrize("tilt", [jnp.pi / 4, jnp.pi / 6])
def test_walk_off_matches_crystal_optics(tilt):
    x, E0 = strip_beam()
    L, wl, no, ne = 50.0, 0.5, 1.5, 1.7
    layer = tilted_layer(x.size, L, tilt)
    I = lx.analysis.intensity(lx.Propagator(lx.BPM(dx=0.5))(layer, wl, E0).E_out)[:, 0]
    theta = jnp.pi / 2 - tilt  # angle between optic axis and z
    n_th2 = 1 / (jnp.cos(theta) ** 2 / no**2 + jnp.sin(theta) ** 2 / ne**2)
    tan_rho = n_th2 * (1 / no**2 - 1 / ne**2) * jnp.sin(theta) * jnp.cos(theta)
    close(jnp.sum(I * x) / jnp.sum(I), L * tan_rho, 1e-3)
    # the ordinary beam does not walk off, and DTMM (isotropic reference) shows no walk-off
    _, E0y = strip_beam(pol=(0.0, 1.0))
    Io = lx.analysis.intensity(lx.Propagator(lx.BPM(dx=0.5))(layer, wl, E0y).E_out)[:, 0]
    close(jnp.sum(Io * x) / jnp.sum(Io), 0.0, 1e-6)
    Id = lx.analysis.intensity(lx.Propagator(lx.DTMM(dx=0.5))(layer, wl, E0).E_out)[:, 0]
    close(jnp.sum(Id * x) / jnp.sum(Id), 0.0, 1e-6)


def test_power_conservation_in_texture():
    nx, dx = 64, 0.5
    x = jnp.arange(nx) * dx
    tilt = jnp.broadcast_to((0.4 * jnp.sin(2 * jnp.pi * x / (nx * dx)) ** 2)[None, :, None],
                            (20, nx, 4))
    twist = jnp.broadcast_to((0.8 * jnp.cos(2 * jnp.pi * x / (nx * dx)))[None, :, None],
                             (20, nx, 4))
    E = lx.Propagator(lx.BPM(dx=dx))(lx.LCLayer(10.0, MAT, tilt, twist), 0.55,
                                     F.diagonal()).E_out
    close(lx.analysis.intensity(E).mean(), 1.0, 1e-8)


@pytest.mark.x64_only  # finite-difference gradient checks need float64
def test_bpm_gradients_and_errors():
    def loss(amp):
        nx, dx = 32, 0.5
        x = jnp.arange(nx) * dx
        tilt = jnp.broadcast_to((amp * jnp.sin(2 * jnp.pi * x / (nx * dx)) ** 2)[None, :, None],
                                (6, nx, 2))
        layer = lx.LCLayer(4.0, MAT, tilt, jnp.full((6, nx, 2), 0.4))
        r = lx.Propagator(lx.BPM(dx=dx))(lx.crossed_polarizers(layer), 0.55, F.horizontal())
        return jnp.sum(r.intensity * jnp.arange(nx)[:, None])

    check_grads(loss, (0.5,), order=1, modes=["rev"], eps=1e-6)
    with pytest.raises(ValueError, match="two grid axes"):
        lx.Propagator(lx.BPM(dx=0.5))(lx.LCLayer(1.0, MAT, 0.1, 0.2), 0.55, F.horizontal())


def test_fixed_step_gmres_matches_adaptive():
    """The default fixed-step solver (no convergence checks) agrees with JAX's adaptive
    GMRES on a texture with strong tilt and fine features, and reports its residual."""
    nx = 32
    x = (jnp.arange(nx) + 0.5) / nx * 2 * jnp.pi
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    z = (jnp.arange(12) + 0.5) / 12
    tilt = 1.2 * jnp.sin(2 * X)[None] * jnp.sin(jnp.pi * z)[:, None, None]
    twist = (jnp.pi / 2) * z[:, None, None] + 0.8 * jnp.cos(2 * Y)[None]
    layer = lx.LCLayer(4.0, MAT, tilt, twist)
    ref = lx.Propagator(lx.BPM(dx=0.1, krylov=None))(layer, 0.55, F.diagonal())
    out = lx.Propagator(lx.BPM(dx=0.1))(layer, 0.55, F.diagonal())
    tol = 1e-8 if lx.config.x64_enabled() else 3e-4
    close(out.E_out, ref.E_out, tol)
    assert float(out.residual) < (1e-8 if lx.config.x64_enabled() else 1e-4)
    more = lx.Propagator(lx.BPM(dx=0.1, krylov=6, cycles=3))(layer, 0.55, F.diagonal())
    close(more.E_out, ref.E_out, tol)
    with pytest.raises(ValueError, match="krylov"):
        lx.BPM(dx=0.1, krylov=0)
    with pytest.raises(ValueError, match="cycles"):
        lx.BPM(dx=0.1, cycles=0)


def test_gmres_fixed_solves_small_systems():
    from loxiax.core.bpm import gmres_fixed

    rng = np.random.default_rng(0)
    n = 12
    A = jnp.asarray(np.eye(n) + 0.2 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))))
    b = jnp.asarray(rng.normal(size=n) + 1j * rng.normal(size=n))
    x = gmres_fixed(lambda v: A @ v, b, jnp.zeros_like(b), lambda v: v, krylov=n)
    close(A @ x, b, 1e-8 if lx.config.x64_enabled() else 1e-3)
    # breakdown: identity operator is solved in one step; extra steps must stay finite
    y = gmres_fixed(lambda v: v, b, jnp.zeros_like(b), lambda v: v, krylov=5, cycles=2)
    close(y, b, 1e-12 if lx.config.x64_enabled() else 1e-5)
