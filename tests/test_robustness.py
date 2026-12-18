"""Robustness: finite gradients at defaults, no nan on edge cases, input validation, caching."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax import propagator as propagator_module
from loxiax.core import fields as F
from loxiax.core import lc
from loxiax.core.matrices import matmul2, matvec2

MAT = lx.Uniaxial(lx.Cauchy(1.5, 0.004), lx.Cauchy(1.65, 0.01))
WL = jnp.array([0.45, 0.55, 0.65])


def all_finite(tree):
    return all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(tree))


LAYERS = [
    lx.Retarder(1.0, 0.2),
    lx.HalfWavePlate(0.3, wl0=0.55),
    lx.QuarterWavePlate(0.1),
    lx.Waveplate(2.0, 0.05, 0.4),
    lx.EllipticalRetarder(1.0, 0.2, 0.1),
    lx.Polarizer(0.3),
    lx.Diattenuator(0.9, 0.2, 0.1),
    lx.Rotator(0.4),
    lx.CircularRetarder(0.5),
    lx.CircularPolarizer(1),
    lx.RetarderStack(jnp.array([0.1, 0.5, 0.9]), jnp.pi, wl0=0.55),
    lx.Stacked(lx.Retarder(jnp.pi, jnp.array([0.1, 0.4])), per_slice=("angle",)),
    lx.TwistedNematic(5.0, MAT),
    lx.TwistedNematic(5.0, MAT, method="slices", slices=16),
    lx.CLC(3.0, 0.4, MAT),
    lx.LCLayer(4.0, MAT, jnp.linspace(0, 1.0, 8), jnp.linspace(0, 1.5, 8)),
    lx.IsotropicLayer(1.0, 1.5),
    lx.Waveplate(2.0, 0.05).rotated(0.3),
]


@pytest.mark.parametrize("layer", LAYERS, ids=lambda layer: type(layer).__name__)
def test_gradients_finite_at_default_parameters(layer):
    """Every leaf (including defaults such as Polarizer.extinction = 0) gets a finite gradient."""
    structure = lx.crossed_polarizers(layer, 0.1)
    prop = lx.Propagator(solver="scan")

    def loss(s):
        r = prop(s, WL, F.horizontal())
        return jnp.mean(r.intensity) + jnp.mean(lx.analysis.degree_of_polarization(r.stokes))

    assert all_finite(jax.grad(loss)(structure))


def test_berreman_gradient_finite_under_tir():
    film = lx.IsotropicLayer(0.3, 1.5)

    def loss(angle):
        p = lx.Propagator(lx.Berreman(n_in=1.5, n_out=1.0, angle=angle), jit=False)
        return p(film, 0.55, F.horizontal()).intensity

    assert np.isfinite(float(jax.grad(loss)(1.2)))  # beyond the critical angle


def test_analysis_and_fields_on_dark_or_unpolarised_light():
    dark = jnp.zeros(4)
    unpolarised = jnp.array([1.0, 0.0, 0.0, 0.0])
    for f in (lx.analysis.ellipticity, lx.analysis.degree_of_polarization):
        assert np.all(np.isfinite(np.asarray(f(dark))))
        assert np.isfinite(float(jax.grad(lambda s, f=f: f(s))(unpolarised)[0]))
    np.testing.assert_allclose(lx.analysis.poincare(dark), 0.0)
    np.testing.assert_allclose(lx.fields.normalize(jnp.zeros(2)), 0.0)
    np.testing.assert_allclose(lx.analysis.transmission(jnp.eye(2), jnp.zeros(2)), 0.0)
    # ellipticity unchanged for ordinary states
    for E, chi in [(F.right_circular(), jnp.pi / 4), (F.left_circular(), -jnp.pi / 4),
                   (F.linear(0.3), 0.0)]:
        np.testing.assert_allclose(lx.analysis.ellipticity(lx.analysis.stokes(E)), chi,
                                   atol=1e-12)


def test_director_conversion_edge_cases():
    tilt, twist = lc.director_to_angles(jnp.zeros((3, 4)))
    assert np.all(np.isfinite(np.asarray(tilt))) and np.all(np.isfinite(np.asarray(twist)))

    def f(t):  # through homeotropic alignment
        n = jnp.array([[jnp.sin(t)], [0.0], [jnp.cos(t)]])
        return lc.director_to_angles(n)[0].sum()

    assert np.isfinite(float(jax.grad(f)(0.0)))
    # still exact for ordinary directors
    t0, p0 = jnp.array([0.3, -0.7]), jnp.array([1.1, -2.0])
    t1, p1 = lc.director_to_angles(lc.angles_to_director(t0, p0), z_axis=0)
    np.testing.assert_allclose(t1, t0, atol=1e-12)
    np.testing.assert_allclose(p1, p0, atol=1e-12)


def test_explicit_2x2_products_match_matmul():
    k = jax.random.split(jax.random.key(0), 4)
    A = jax.random.normal(k[0], (3, 1, 2, 2)) + 1j * jax.random.normal(k[1], (3, 1, 2, 2))
    B = jax.random.normal(k[2], (4, 2, 2)) + 1j * jax.random.normal(k[3], (4, 2, 2))
    np.testing.assert_allclose(matmul2(A, B), A @ B, atol=1e-12)
    np.testing.assert_allclose(matvec2(A, B[..., 0]), jnp.einsum("...ij,...j->...i", A, B[..., 0]),
                               atol=1e-12)
    C = jnp.ones((3, 3))
    np.testing.assert_allclose(matmul2(C, C), C @ C)  # other sizes fall back to @


def test_static_choices_are_validated():
    with pytest.raises(ValueError, match="method"):
        lx.TwistedNematic(5.0, MAT, method="slice")
    with pytest.raises(ValueError, match="handedness"):
        lx.CLC(5.0, 0.4, MAT, handedness=0)
    with pytest.raises(ValueError, match="slices"):
        lx.CLC(5.0, 0.4, MAT, method="slices", slices=0)
    with pytest.raises(ValueError, match="mode"):
        lx.JonesScan(mode="vector")
    with pytest.raises(ValueError, match="product"):
        lx.Berreman(product="scan_tree")
    with pytest.raises(ValueError, match="amplitude"):
        lx.RayTracer(dx=0.1, amplitude="jacobi")
    with pytest.raises(ValueError, match="extrapolate"):
        lx.Tabulated(jnp.array([0.5, 0.6]), jnp.array([1.5, 1.6]), extrapolate="edge")


def test_propagator_input_checks():
    with pytest.raises(TypeError, match="Solver instance"):
        lx.Propagator(lx.DTMM)
    with pytest.raises(TypeError, match="not a Layer"):
        lx.Propagator()(lx.Structure([lx.HalfWavePlate(0.1), 3.0]), 0.55)
    with pytest.raises(ValueError, match="last axis of size 2"):
        lx.Propagator()(lx.HalfWavePlate(0.1), 0.55, jnp.ones(3))
    with pytest.warns(UserWarning, match="micrometres"):
        lx.Propagator()(lx.HalfWavePlate(0.1), 550.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lx.Propagator()(lx.HalfWavePlate(0.1), jnp.linspace(400, 700, 4) * lx.nm)
    with pytest.raises(ValueError, match="solver='scan'"):
        _ = lx.Propagator()(lx.HalfWavePlate(0.1), 0.55, F.horizontal()).mueller


def test_tabulated_extrapolation_modes():
    wl, n = jnp.array([0.5, 0.6]), jnp.array([1.5, 1.6])
    x = jnp.array([0.4, 0.55, 0.7])
    assert np.isnan(np.asarray(lx.Tabulated(wl, n)(x))[[0, 2]]).all()
    np.testing.assert_allclose(lx.Tabulated(wl, n, "clamp")(x), [1.5, 1.55, 1.6])
    np.testing.assert_allclose(lx.Tabulated(wl, n, "linear")(x), [1.4, 1.55, 1.7], atol=1e-12)


def test_equal_propagators_share_compiled_code():
    s = lx.crossed_polarizers(lx.HalfWavePlate(0.2))
    lx.Propagator(solver="scan")(s, WL)
    before = propagator_module._run_jit._cache_size()
    for _ in range(3):
        lx.Propagator(solver="scan")(s, WL)
    assert propagator_module._run_jit._cache_size() == before
    # array-valued solver settings stay hashable, so propagate() can cache them too
    r = lx.propagate(lx.IsotropicLayer(1.0, 1.5), 0.55, F.horizontal(),
                     solver=lx.Berreman(n_in=jnp.array(1.5)))
    assert np.isfinite(float(r.intensity))


def test_bpm_batch_members_are_independent():
    nx = 16
    x = (jnp.arange(nx) + 0.5) / nx * 2 * jnp.pi
    X, _ = jnp.meshgrid(x, x, indexing="ij")
    a = jnp.broadcast_to(0.6 * jnp.sin(X), (6, nx, nx))
    b = jnp.zeros((6, nx, nx))
    solver = lx.Propagator(lx.BPM(dx=0.25))
    single = solver(lx.LCLayer(3.0, lx.Uniaxial(1.5, 1.7), a), 0.55, F.horizontal()).E_out
    pair = solver(lx.LCLayer(3.0, lx.Uniaxial(1.5, 1.7), jnp.stack([a, b], 1)), 0.55,
                  F.horizontal()).E_out
    np.testing.assert_allclose(pair[0], single, atol=1e-10)


def test_ray_amplitudes_are_capped_at_caustics():
    tracer = lx.RayTracer(dx=0.2, min_tube_area=0.25)
    nx = 8
    layer = lx.LCLayer(2.0, lx.Uniaxial(1.5, 1.7), jnp.full((4, nx, nx), 0.4))
    E = lx.Propagator(tracer)(layer, 0.55, F.horizontal()).E_out
    assert np.all(np.isfinite(np.asarray(E)))
    assert float(jnp.max(jnp.abs(E))) <= 2.0 + 1e-9  # 1 / sqrt(0.25)
