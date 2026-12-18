"""Berreman 4x4 solver against analytic optics."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import loxiax as lx
from loxiax.core import berreman as B
from loxiax.core import dielectric as D
from loxiax.core import fields as F
from loxiax.core import lc

WL = jnp.linspace(0.45, 0.65, 4)


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def test_thin_film_matches_airy():
    n, d = 1.5, 0.3
    r = lx.Propagator(lx.Berreman())(lx.IsotropicLayer(d, n), WL, F.horizontal())
    r1, r2 = (1 - n) / (1 + n), (n - 1) / (n + 1)
    ph = jnp.exp(2j * 2 * jnp.pi / WL * n * d)
    R = jnp.abs((r1 + r2 * ph) / (1 + r1 * r2 * ph)) ** 2
    close(r.reflectance, R)
    close(r.reflectance + r.intensity, 1.0)


@pytest.mark.parametrize("theta", [0.3, 0.9])
def test_fresnel_at_oblique_incidence(theta):
    n2 = 1.5
    solver = lx.Berreman(n_in=1.0, n_out=n2, angle=theta)
    r = lx.Propagator(solver)(lx.IsotropicLayer(0.0, 1.0), 0.55)
    ci, ct = np.cos(theta), np.sqrt(1 - (np.sin(theta) / n2) ** 2)
    rs = (ci - n2 * ct) / (ci + n2 * ct)
    rp = (n2 * ci - ct) / (n2 * ci + ct)
    close(r.reflectance_for(F.vertical()), rs**2)  # s = y
    close(r.reflectance_for(F.horizontal()), rp**2)  # p = x (in the plane of incidence)
    close(r.transmission_for(F.vertical()) + rs**2, 1.0)


def test_brewster_angle():
    r = lx.Propagator(lx.Berreman(n_out=1.5, angle=float(np.arctan(1.5))))(
        lx.IsotropicLayer(0.0, 1.0), 0.55)
    close(r.reflectance_for(F.horizontal()), 0.0)


def test_cholesteric_bragg_band():
    p = 0.35
    clc = lx.CLC(thickness=20 * p, pitch=p, material=lx.Uniaxial(1.5, 1.7), handedness=+1,
                 slices=400)
    solver = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6))
    inside, outside = jnp.array([0.54, 0.56, 0.58]), jnp.array([0.45, 0.70])
    right = solver(clc, inside, F.right_circular())
    left = solver(clc, inside, F.left_circular())
    assert np.all(np.asarray(right.reflectance) > 0.99)  # matching handedness reflected
    assert np.all(np.asarray(left.reflectance) < 0.01)  # other handedness transmitted
    assert np.all(np.asarray(solver(clc, outside, F.right_circular()).reflectance) < 0.1)
    close(right.reflectance + right.intensity, 1.0)
    # reflection keeps its handedness relative to its own direction
    S = lx.analysis.stokes(F.reflected_frame(right.E_r))
    assert np.all(np.asarray(S[..., 3] / S[..., 0]) > 0.99)
    # a left-handed helix reflects left-circular light
    lclc = lx.CLC(thickness=20 * p, pitch=p, material=lx.Uniaxial(1.5, 1.7), handedness=-1,
                  slices=400)
    assert np.all(np.asarray(solver(lclc, inside, F.left_circular()).reflectance) > 0.99)


def test_index_matched_twisted_nematic_agrees_with_jones():
    tn = lx.TwistedNematic(5.0, lx.Uniaxial(1.5, 1.52), slices=300)
    cell = lx.crossed_polarizers(tn)
    Tj = lx.Propagator()(cell, WL, F.horizontal()).intensity
    Tb = lx.Propagator(lx.Berreman(n_in=1.51, n_out=1.51))(cell, WL, F.horizontal()).intensity
    close(Tb, Tj, 1e-4)


def test_energy_conservation_angles_and_products():
    mat = lx.Uniaxial(1.5, 1.7)
    st = lx.Structure([lx.IsotropicLayer(0.4, 1.8), lx.LCLayer(1.0, mat, 0.2, 0.4),
                       lx.Rotated(lx.TwistedNematic(2.0, mat, slices=20), 0.3)])
    r = lx.Propagator(lx.Berreman(n_out=1.5, angle=(0.0, 0.3, 0.6)))(st, WL, F.diagonal())
    assert r.intensity.shape == (4, 3)
    close(r.reflectance + r.intensity, 1.0)
    tree = lx.Propagator(lx.Berreman(n_out=1.5, angle=0.6, product="tree"))(st, WL)
    scan = lx.Propagator(lx.Berreman(n_out=1.5, angle=0.6))(st, WL)
    close(tree.J, scan.J)
    close(tree.J_r, scan.J_r)


def test_kernels_agree_with_jones_slices():
    mat = lx.Uniaxial(1.5, 1.7)
    tilt, twist, dz, wl = 0.3, 0.7, 0.8, 0.55
    eps = mat.epsilon(wl, lc.angles_to_director(tilt, twist))
    neff = lc.effective_index(1.5, 1.7, tilt)
    common = jnp.exp(1j * 2 * jnp.pi / wl * dz * (1.5 + neff) / 2)
    close(D.forward_jones(eps, dz, wl), lc.slice_matrices(tilt, twist, dz, 1.5, 1.7, wl) * common)
    # Delta for an isotropic medium at normal incidence couples (Ex, Hy) and (Ey, -Hx) only
    Dl = B.delta_matrix(2.25 * jnp.eye(3))
    close(Dl, [[0, 1, 0, 0], [2.25, 0, 0, 0], [0, 0, 0, 1], [0, 0, 2.25, 0]])


def test_hybrid_and_errors():
    mat = lx.Uniaxial(1.5, 1.52)
    s = lx.crossed_polarizers(lx.LCLayer(3.0, mat, 0.0, jnp.pi / 4))
    lx.Propagator(lx.Berreman(n_in=1.51, n_out=1.51))(s, WL, F.horizontal())
    with pytest.raises(ValueError, match="inside the dielectric stack"):
        bad = lx.Structure([lx.LCLayer(1.0, mat), lx.HalfWavePlate(), lx.LCLayer(1.0, mat)])
        lx.Propagator(lx.Berreman())(bad, 0.55)
    with pytest.raises(ValueError, match="needs layers made of materials"):
        lx.Propagator(lx.Berreman())(lx.HalfWavePlate(), 0.55)
    with pytest.raises(ValueError):
        lx.Propagator(lx.Berreman(), inside=True)


@pytest.mark.x64_only  # finite-difference gradient checks need float64
def test_berreman_gradients():
    def loss(ne):
        clc = lx.CLC(2.0, 0.35, lx.Uniaxial(1.5, ne), slices=96)
        r = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6))(clc, WL, F.right_circular())
        return jnp.mean(r.reflectance)

    check_grads(loss, (1.7,), order=1, modes=["rev"], eps=1e-6)
