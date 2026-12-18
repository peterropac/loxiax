"""Ray tracer: exact trajectories, interpolation, wave limits, comparison with BPM."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax.core import fields as F
from loxiax.core import raytrace as R

pytestmark = pytest.mark.slow

MAT = lx.Uniaxial(1.5, 1.7)


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


@pytest.mark.parametrize("x0", [5.0, 20.0])
def test_grin_trajectory_is_exact(x0):
    n0, alpha, k0, L = 1.5, 0.02, 2 * jnp.pi / 0.5, 60.0

    def H(r, k):
        return jnp.dot(k, k) - k0**2 * n0**2 * (1 - alpha**2 * r[0] ** 2)

    nx0 = n0 * jnp.sqrt(1 - alpha**2 * x0**2)
    r, k, phi = R.integrate(H, jnp.array([x0, 0.0, 0.0]), jnp.array([0.0, 0.0, k0 * nx0]),
                            L, 200)
    close(r[0], x0 * jnp.cos(n0 * alpha / nx0 * L), 1e-7)


def test_interpolation_is_exact_at_nodes_and_smooth():
    nx, dx = 32, 0.5
    x = jnp.arange(nx) * dx
    g = jnp.sin(2 * jnp.pi * x / (nx * dx))[None, :, None] * jnp.ones((3, nx, 4))
    close(R.interpolate(g, 1.0, dx, dx, jnp.array([3 * dx, 0.0, 1.5])), g[1, 3, 0], 1e-12)
    xs = jnp.linspace(0, 10, 7)
    vals = jax.vmap(lambda u: R.interpolate(g, 1.0, dx, dx, jnp.array([u, 0.3, 1.2])))(xs)
    close(vals, jnp.sin(2 * jnp.pi * xs / 16), 2e-4)


def test_walk_off_and_phase_in_tilted_slab():
    wl, L, tilt = 0.55, 50.0, jnp.pi / 4
    k0 = 2 * jnp.pi / wl
    n = jnp.array([jnp.cos(tilt), 0.0, jnp.sin(tilt)])
    eps = MAT.epsilon(wl, n)
    xe, ye, phi, ev, kv = R.trace(0.0, 0.0, lambda r: eps, 1.5, 1.7, k0, "e", L, 20, n,
                                  jnp.array([1.0, 0, 0]))
    theta = jnp.pi / 2 - tilt
    n_th2 = 1 / (jnp.cos(theta) ** 2 / 1.5**2 + jnp.sin(theta) ** 2 / 1.7**2)
    close(xe, L * n_th2 * (1 / 1.5**2 - 1 / 1.7**2) * jnp.sin(theta) * jnp.cos(theta), 1e-8)
    close(phi, k0 * jnp.sqrt(n_th2) * L, 1e-8)


def test_planar_layer_matches_exact_field():
    layer = lx.LCLayer(5.0, MAT, jnp.zeros((10, 6, 6)), jnp.full((10, 6, 6), 0.3))
    Er = lx.Propagator(lx.RayTracer(dx=1.0))(layer, 0.55, F.diagonal()).E_out
    Eb = lx.Propagator(lx.BPM(dx=1.0))(layer, 0.55, F.diagonal()).E_out  # exact here
    close(Er, Eb, 1e-10)


def test_mauguin_twisted_nematic():
    d, nz = 20.0, 80
    tw = (jnp.arange(nz) + 0.5) / nz * jnp.pi / 2
    tn = lx.LCLayer(d, MAT, jnp.zeros((nz, 4, 4)), tw[:, None, None] * jnp.ones((nz, 4, 4)))
    cell = lx.crossed_polarizers(tn)
    Tr = lx.Propagator(lx.RayTracer(dx=1.0))(cell, 0.55, F.horizontal()).intensity
    Tj = lx.Propagator()(cell, 0.55, F.horizontal()).intensity
    u = 2 * d * 0.2 / 0.55
    assert float(jnp.abs(Tr - Tj).max()) < 1 / (1 + u**2)  # adiabatic-following error bound


@pytest.mark.parametrize("walk", [False, True])
def test_focusing_texture_agrees_with_bpm(walk):
    nx, ny, dx = 128, 2, 0.5
    x = jnp.arange(nx) * dx
    tilt = jnp.broadcast_to((0.3 * (1 - jnp.cos(2 * jnp.pi * x / 64.0)))[None, :, None],
                            (40, nx, ny))
    twist = jnp.full((40, nx, ny), 0.0 if walk else jnp.pi / 2)
    layer = lx.LCLayer(30.0, MAT, tilt, twist)
    E_in = F.horizontal() if walk else F.vertical()  # extraordinary light
    Ir = lx.analysis.intensity(lx.Propagator(lx.RayTracer(dx=dx))(layer, 0.55, E_in).E_out)
    Ib = lx.analysis.intensity(lx.Propagator(lx.BPM(dx=dx))(layer, 0.55, E_in).E_out)
    close(Ir.mean(), 1.0, 1e-3)  # energy-conserving ray-tube amplitudes
    assert float(Ib.max()) > 1.1  # the texture focuses noticeably...
    assert float(jnp.abs(Ir - Ib).max()) < 0.03  # ...and geometric and wave optics agree


def test_options_and_errors():
    layer = lx.LCLayer(5.0, MAT, jnp.zeros((4, 4, 4)), 0.2)
    E = lx.Propagator(lx.RayTracer(dx=1.0, amplitude="none", supersample=2))(
        layer, 0.55, F.horizontal()).E_out
    assert E.shape == (4, 4, 2)
    with pytest.raises(ValueError, match="two grid axes"):
        lx.Propagator(lx.RayTracer(dx=1.0))(lx.LCLayer(1.0, MAT, 0.1, 0.2), 0.55,
                                            F.horizontal())

    @lx.pytree_dataclass
    class Biaxial(lx.Layer):  # a dielectric layer without a uniaxial material
        thickness: float

        has_dielectric = True

        def dielectric_params(self):
            return None

        def dielectric_slice(self, p, wl):
            return jnp.broadcast_to(jnp.diag(jnp.array([2.2, 2.4, 2.6])), (4, 4, 3, 3))

    with pytest.raises(ValueError, match="uniaxial layers"):
        lx.Propagator(lx.RayTracer(dx=1.0))(Biaxial(1.0), 0.55, F.horizontal())
