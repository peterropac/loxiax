"""Physics checks against analytic results."""

import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax.core import analysis as A
from loxiax.core import fields as F
from loxiax.core import lc
from loxiax.core import matrices as m

prop = lx.Propagator()


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def test_malus_law():
    th = jnp.linspace(0, jnp.pi, 13)
    s = lx.Structure([lx.Polarizer(0.0), lx.Polarizer(th)])
    T = prop(s, 0.55).intensity_for(F.horizontal())
    close(T, jnp.cos(th) ** 2)


def test_half_wave_plate_rotates_by_twice_angle():
    th = 0.3
    E = m.half_wave_plate(th) @ F.horizontal()
    close(A.azimuth(A.stokes(E)), 2 * th)


def test_quarter_wave_plate_makes_circular():
    E = m.quarter_wave_plate(jnp.pi / 4) @ F.horizontal()
    S = A.stokes(E)
    close(jnp.abs(S[3]), 1.0)


def test_twisted_nematic_gooch_tarry_and_slices():
    wl = jnp.linspace(0.4, 0.8, 9)
    d, no, ne = 5.0, 1.5, 1.6
    cell = lx.crossed_polarizers(lx.TwistedNematic(d, lx.Uniaxial(no, ne)))
    T_an = prop(cell, wl).intensity_for(F.horizontal())
    u = 2 * d * (ne - no) / wl
    gt = 1 - jnp.sin(jnp.pi / 2 * jnp.sqrt(1 + u**2)) ** 2 / (1 + u**2)
    close(T_an, gt, 1e-12)
    tn_s = lx.TwistedNematic(d, lx.Uniaxial(no, ne), method="slices", slices=4000)
    T_sl = prop(lx.crossed_polarizers(tn_s), wl).intensity_for(F.horizontal())
    close(T_sl, gt, 1e-6)


def test_uniform_twist_matrix_converges_to_slices():
    gamma, phi, phi0 = 3.1, 1.7, 0.4
    n = 6000
    slices = lc.slice_matrices(0.0, lc.twist_profile(phi0, phi, n), 1.0 / n, 1.0,
                               1.0 + gamma * 0.55 / (2 * jnp.pi), 0.55)
    J_sl = lx.core.product_scan(slices)
    J_an = lc.uniform_twist_matrix(gamma, phi, phi0)
    close(J_sl, J_an, 1e-6)


def test_uniform_twist_limits():
    close(lc.uniform_twist_matrix(0.0, 0.0), np.eye(2))
    close(lc.uniform_twist_matrix(1.3, 0.0, 0.5), m.linear_retarder(-1.3, 0.5), 1e-12)


def test_clc_analytic_matches_slices():
    wl = jnp.array([0.45, 0.55, 0.65])
    mat = lx.Uniaxial(1.5, 1.7)
    a = lx.CLC(4.0, 0.8, mat, handedness=-1)
    b = lx.CLC(4.0, 0.8, mat, handedness=-1, method="slices", slices=4000)
    close(prop(a, wl).J, prop(b, wl).J, 1e-5)


def test_effective_index_limits():
    close(lc.effective_index(1.5, 1.7, 0.0), 1.7)
    close(lc.effective_index(1.5, 1.7, jnp.pi / 2), 1.5)


def test_director_field_input_matches_profile():
    nz, d = 50, 5.0
    z = (jnp.arange(nz) + 0.5) * d / nz
    tilt = 0.4 * jnp.sin(jnp.pi * z / d)
    twist = jnp.pi / 2 * z / d
    n = jnp.stack([jnp.cos(tilt) * jnp.cos(twist), jnp.cos(tilt) * jnp.sin(twist), jnp.sin(tilt)])
    director = jnp.broadcast_to(n[:, None, None, :], (3, 2, 3, nz))  # (3, nx, ny, nz)
    mat = lx.Uniaxial(1.5, 1.65)
    a = lx.LCLayer.from_director(director, d, mat)
    b = lx.LCLayer.from_profile(d, mat, lambda z: 0.4 * jnp.sin(jnp.pi * z / d),
                                lambda z: jnp.pi / 2 * z / d, n_slices=nz)
    Ja, Jb = prop(a, 0.55).J, prop(b, 0.55).J
    assert Ja.shape == (2, 3, 2, 2)
    close(Ja, jnp.broadcast_to(Jb, Ja.shape), 1e-10)
    # n and -n are the same director
    c = lx.LCLayer.from_director(-director, d, mat)
    close(prop(c, 0.55).J, Ja, 1e-10)


def test_lyot_filter_transmission():
    wl = jnp.linspace(0.45, 0.65, 7)
    d, dn = jnp.array([10.0, 20.0, 40.0]), 0.05
    T = prop(lx.lyot_filter(d, dn), wl).intensity_for(F.horizontal())
    gam = 2 * jnp.pi * dn * d[:, None] / wl
    close(T, jnp.prod(jnp.cos(gam / 2) ** 2, axis=0))


@pytest.mark.parametrize("n", [3, 6])
def test_solc_filters_at_design_wavelength(n):
    T = prop(lx.solc_folded(n, jnp.pi), 0.55).intensity_for(F.horizontal())
    close(T, 1.0)
    T = prop(lx.solc_fan(n, 2 * jnp.pi), 0.55).intensity_for(F.horizontal())
    close(T, 1.0)
    # folded Solc blocks where the plates are full-wave
    T = prop(lx.solc_folded(n, 2 * jnp.pi), 0.55).intensity_for(F.horizontal())
    close(T, 0.0)


def test_mueller_consistency():
    rng = np.random.default_rng(0)
    J = jnp.asarray(rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2)))
    E = jnp.asarray(rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2)))
    lhs = A.stokes(jnp.einsum("...ij,...j->...i", J, E))
    rhs = jnp.einsum("...ij,...j->...i", A.mueller_from_jones(J), A.stokes(E))
    close(lhs, rhs, 1e-10)


def test_coherency_unpolarised_through_polariser():
    rho = F.propagate_coherency(m.linear_polarizer(0.3), F.unpolarized(1.0))
    S = A.stokes_from_coherency(rho)
    close(S[0], 0.5)
    close(A.degree_of_polarization(S), 1.0)
    close(A.stokes_from_coherency(F.coherency(F.right_circular())), [1, 0, 0, 1])


def test_reverse_matrix_of_retarder_mirrors_angle():
    from loxiax.core.modifiers import reverse_matrix

    close(reverse_matrix(m.linear_retarder(0.9, 0.3)), m.linear_retarder(0.9, -0.3))


def test_dispersion_models():
    wl = jnp.array([0.5, 0.6])
    close(lx.Cauchy(1.5, 0.01)(wl), 1.5 + 0.01 / wl**2)
    # BK7 Sellmeier at 0.5876 um ~ 1.5168
    bk7 = lx.Sellmeier(B=jnp.array([1.03961212, 0.231792344, 1.01046945]),
                       C=jnp.array([0.00600069867, 0.0200179144, 103.560653]))
    close(bk7(0.5876), 1.5168, 2e-4)
    close(lx.Tabulated(jnp.array([0.4, 0.8]), jnp.array([1.6, 1.5]))(0.6), 1.55)
    # dispersive LC layer runs
    layer = lx.TwistedNematic(5.0, lx.Uniaxial(lx.Cauchy(1.5, 0.005), lx.Cauchy(1.6, 0.01)))
    assert prop(layer, wl).J.shape == (2, 2, 2)


def test_color_normalisation():
    wl = jnp.linspace(0.38, 0.78, 201)
    cmf = lx.color.cie_xyz_cmf(wl)
    assert 0.95 < float(cmf[:, 1].max()) < 1.05
    xyz = lx.color.spectrum_to_xyz(jnp.ones_like(wl), wl)
    close(xyz[1], 1.0, 1e-12)
    rgb = lx.color.spectrum_to_srgb(jnp.zeros((wl.size, 4)), wl)
    assert rgb.shape == (4, 3)
    close(rgb, 0.0)
