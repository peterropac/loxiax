"""Differentiability: gradient checks, pytree gradients, jit and vmap over structures."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import loxiax as lx
from loxiax.core import fields as F
from loxiax.core import lc
from loxiax.core import matrices as m

WL = jnp.linspace(0.45, 0.65, 4)


@pytest.mark.x64_only  # finite-difference gradient checks need float64
def test_core_gradients():
    f = lambda eta, th: jnp.sum(jnp.abs(m.linear_retarder(eta, th) @ F.horizontal())[1] ** 2)
    check_grads(f, (0.7, 0.3), order=2, modes=["fwd", "rev"])
    w = jnp.arange(4.0).reshape(2, 2)
    g = lambda G, P: jnp.sum(jnp.abs(lc.uniform_twist_matrix(G, P, 0.2)) ** 2 * w)
    check_grads(g, (2.3, 1.1), order=2, modes=["fwd", "rev"])


def test_uniform_twist_gradient_finite_at_zero():
    def f(x):
        J = lc.uniform_twist_matrix(x[0], x[1])
        return jnp.abs((J @ F.horizontal())[1]) ** 2 + jnp.real(J[0, 0])

    grad = jax.grad(f)(jnp.array([0.0, 0.0]))
    assert np.all(np.isfinite(np.asarray(grad)))


def structure(angles, thickness=5.0):
    return lx.Structure([
        lx.Polarizer(0.0),
        lx.RetarderStack(angles, jnp.pi, wl0=0.55),
        lx.TwistedNematic(thickness, lx.Uniaxial(1.5, 1.6), twist_angle=jnp.pi / 3),
        lx.Polarizer(jnp.pi / 2),
    ])


def test_gradients_agree_across_methods():
    angles = jnp.array([0.1, 0.5, 0.9])
    grads = []
    for solver in ["scan", "scan_vector", "tree", "associative"]:
        p = lx.Propagator(solver=solver)

        def loss(a, p=p):
            r = p(structure(a), WL, F.horizontal())
            return jnp.mean(r.intensity)

        grads.append(jax.grad(loss)(angles))
    for g in grads[1:]:
        np.testing.assert_allclose(np.asarray(g), np.asarray(grads[0]), atol=1e-10)
    check_grads(lambda a: jnp.mean(lx.Propagator()(structure(a), WL, F.horizontal()).intensity),
                (angles,), order=1, modes=["rev"])


def test_gradient_is_a_structure():
    s = structure(jnp.array([0.1, 0.5, 0.9]))
    p = lx.Propagator()
    g = jax.grad(lambda s: jnp.mean(p(s, WL, F.horizontal()).intensity))(s)
    assert isinstance(g, lx.Structure)
    assert isinstance(g[1], lx.RetarderStack) and g[1].angles.shape == (3,)
    assert isinstance(g[2], lx.TwistedNematic)
    assert g[2].method == "analytic"  # static fields carried over


def test_jit_and_vmap_over_structures():
    p = lx.Propagator()

    @jax.jit
    def T(s):
        return jnp.mean(p(s, WL, F.horizontal()).intensity)

    batch = jax.vmap(lambda a: structure(a))(jnp.linspace(0, 1, 6).reshape(2, 3))
    vals = jax.vmap(T)(batch)
    assert vals.shape == (2,)
    np.testing.assert_allclose(vals[0], T(structure(jnp.linspace(0, 1, 6)[:3])), atol=1e-12)


def test_partition_combine():
    s = structure(jnp.array([0.1, 0.5, 0.9]))
    mask = jax.tree_util.tree_map(lambda _: False, s)
    mask = mask.replace_layer(1, lx.RetarderStack(True, False, wl0=0.55))
    trainable, frozen = lx.partition(s, mask)
    p = lx.Propagator()
    def loss(t):
        return jnp.mean(p(lx.combine(t, frozen), WL, F.horizontal()).intensity)

    g = jax.grad(loss)(trainable)
    assert g[1].angles.shape == (3,)
    assert g[2].thickness is None
    rebuilt = lx.combine(trainable, frozen)
    np.testing.assert_allclose(rebuilt.matrix(0.55), s.matrix(0.55))


def test_dispersion_coefficients_are_differentiable():
    def loss(A):
        layer = lx.Waveplate(2.0, lx.Cauchy(A, 0.002), 0.4)
        return jnp.mean(lx.Propagator()(lx.crossed_polarizers(layer), WL, F.horizontal()).intensity)

    check_grads(loss, (0.05,), order=1, modes=["rev"])


def _profile_loss(tilts, remat):
    layer = lx.LCLayer(5.0, lx.Uniaxial(1.5, 1.6), tilts, jnp.linspace(0, 1.2, tilts.size))
    p = lx.Propagator(lx.JonesScan(remat=remat))
    r = p(lx.crossed_polarizers(layer), WL)
    return jnp.mean(r.intensity_for(F.horizontal()))


def test_lc_profile_gradient_with_remat():
    """Rematerialisation must not change the gradient (in any precision, on any backend)."""
    tilts = jnp.linspace(0.1, 0.5, 20)
    g_remat = jax.grad(lambda t: _profile_loss(t, True))(tilts)
    g_plain = jax.grad(lambda t: _profile_loss(t, False))(tilts)
    assert np.all(np.isfinite(np.asarray(g_remat)))
    scale = float(jnp.max(jnp.abs(g_plain)))
    np.testing.assert_allclose(np.asarray(g_remat), np.asarray(g_plain), atol=1e-10 * scale)


@pytest.mark.x64_only  # finite differences in float32 are too noisy for 20 parameters
def test_lc_profile_gradient_finite_differences():
    check_grads(lambda t: _profile_loss(t, True), (jnp.linspace(0.1, 0.5, 20),), order=1,
                modes=["rev"])
