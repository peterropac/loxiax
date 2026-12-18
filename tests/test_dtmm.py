"""DTMM solver: Jones limit, diffraction, power, convergence."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import loxiax as lx
from loxiax.core import diffraction as Dif
from loxiax.core import fields as F

MAT = lx.Uniaxial(1.5, 1.6)


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def gaussian(nx=256, dx=0.8, w0=10.0):
    x = (jnp.arange(nx) - nx / 2) * dx
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    return jnp.exp(-(X**2 + Y**2) / w0**2)[..., None] * jnp.array([1.0, 0.0])


def test_uniform_sample_reduces_to_jones():
    tilt = jnp.full((20, 8, 8), 0.3)
    twist = jnp.linspace(0, 1.2, 20)[:, None, None] * jnp.ones((20, 8, 8))
    cell = lx.crossed_polarizers(lx.LCLayer(5.0, MAT, tilt, twist))
    wl = jnp.array([0.45, 0.55])
    Td = lx.Propagator(lx.DTMM(dx=0.5))(cell, wl, F.horizontal()).intensity
    Tj = lx.Propagator()(cell, wl, F.horizontal()).intensity
    close(Td, Tj, 1e-12)


@pytest.mark.parametrize("n", [1.0, 1.5])
def test_gaussian_beam_spreading(n):
    w0, lam, L = 10.0, 0.5, 100.123  # non-integer number of wavelengths: checks absolute phase
    E0 = gaussian(w0=w0)
    E = lx.Propagator(lx.DTMM(dx=0.8))(lx.IsotropicLayer(L, n), lam, E0).E_out
    I = lx.analysis.intensity(E)
    zR = jnp.pi * w0**2 * n / lam
    close(I.max(), 1 / (1 + (L / zR) ** 2), 1e-4)  # paraxial theory; exact kernel differs ~1e-5
    close(I.sum(), (jnp.abs(E0) ** 2).sum(), 1e-8)
    # same as the free-space helper
    close(E, Dif.propagate(E0, L, 0.8, 0.8, lam, n), 1e-10)


def grating(slices):
    nx, dx = 64, 0.25
    x = jnp.arange(nx) * dx
    tw = 0.5 * jnp.sin(4 * jnp.pi * x / (nx * dx))[:, None] * jnp.ones((nx, 4))
    return lx.LCLayer(3.0, MAT, jnp.zeros((slices, nx, 4)), jnp.broadcast_to(tw, (slices, nx, 4)))


def test_power_conservation_and_convergence():
    solver = lx.Propagator(lx.DTMM(dx=0.25))
    coarse = solver(grating(12), 0.55, F.horizontal()).E_out
    fine = solver(grating(96), 0.55, F.horizontal()).E_out
    close(lx.analysis.intensity(fine).mean(), 1.0, 1e-10)
    assert float(jnp.abs(coarse - fine).max()) < 5e-3  # second-order splitting converges
    # diffraction makes a fine texture differ from the Jones (no-diffraction) result
    jones = lx.Propagator()(grating(96), 0.55, F.horizontal()).E_out
    assert float(jnp.abs(jnp.abs(fine[..., 0]) - jnp.abs(jones[..., 0])).max()) > 1e-3


def test_lowpass_and_errors():
    E = gaussian()
    close(Dif.lowpass(E, 1.0, 0.8, 0.8, 0.5), E, 1e-8)  # NA 1 keeps a wide beam
    narrow = Dif.lowpass(E, 0.001, 0.8, 0.8, 0.5)
    assert float(jnp.abs(narrow).max()) < 0.5
    with pytest.raises(ValueError, match="two grid axes"):
        lx.Propagator(lx.DTMM(dx=0.5))(lx.LCLayer(1.0, MAT, 0.1, 0.2), 0.55, F.horizontal())
    with pytest.raises(ValueError):
        lx.Propagator(lx.DTMM(dx=0.5))(grating(4), 0.55)  # needs an input field


@pytest.mark.x64_only  # finite-difference gradient checks need float64
def test_dtmm_gradients():
    def loss(amp):
        nx, dx = 32, 0.25
        x = jnp.arange(nx) * dx
        tw = amp * jnp.sin(2 * jnp.pi * x / (nx * dx))[:, None] * jnp.ones((nx, 2))
        layer = lx.LCLayer(2.0, MAT, jnp.zeros((6, nx, 2)), jnp.broadcast_to(tw, (6, nx, 2)))
        r = lx.Propagator(lx.DTMM(dx=dx))(lx.crossed_polarizers(layer), 0.55, F.horizontal())
        return jnp.mean(r.intensity)

    check_grads(loss, (0.4,), order=1, modes=["rev"], eps=1e-6)
