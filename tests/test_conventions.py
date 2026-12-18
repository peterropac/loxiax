"""Pin every convention to Wikipedia's "Jones calculus" article (see CONVENTIONS.md)."""

import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax.core import fields as F
from loxiax.core import matrices as m

s2 = np.sqrt(2.0)


def close(a, b, tol=1e-12):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def test_jones_vectors():
    close(F.horizontal(), [1, 0])
    close(F.vertical(), [0, 1])
    close(F.diagonal(), [1 / s2, 1 / s2])
    close(F.antidiagonal(), [1 / s2, -1 / s2])
    close(F.right_circular(), [1 / s2, -1j / s2])
    close(F.left_circular(), [1 / s2, 1j / s2])
    close(F.circular(+1), F.right_circular())
    close(F.circular(-1), F.left_circular())


def test_right_circular_rotates_clockwise_for_receiver():
    # E(t) = Re(E exp(-i w t)) at z = 0; the receiver looks back along -z, seeing x right, y up.
    E = F.right_circular()
    t = jnp.array([0.0, 0.1])
    ex = jnp.real(E[0] * jnp.exp(-1j * t))
    ey = jnp.real(E[1] * jnp.exp(-1j * t))
    angle = jnp.arctan2(ey, ex)
    assert angle[1] < angle[0]  # clockwise


def test_quarter_wave_plates():
    qwp_v = jnp.exp(1j * jnp.pi / 4) * jnp.array([[1, 0], [0, -1j]])
    close(m.quarter_wave_plate(jnp.pi / 2), qwp_v)
    close(m.quarter_wave_plate(0.0), jnp.exp(-1j * jnp.pi / 4) * jnp.array([[1, 0], [0, 1j]]))
    th = 0.37
    c, s = np.cos(th), np.sin(th)
    expected = np.exp(-1j * np.pi / 4) * np.array(
        [[c * c + 1j * s * s, (1 - 1j) * s * c], [(1 - 1j) * s * c, s * s + 1j * c * c]])
    close(m.quarter_wave_plate(th), expected)


def test_half_wave_plate():
    th = 0.81
    expected = np.exp(-1j * np.pi / 2) * np.array(
        [[np.cos(2 * th), np.sin(2 * th)], [np.sin(2 * th), -np.cos(2 * th)]])
    close(m.half_wave_plate(th), expected)


@pytest.mark.parametrize("th,eta", [(0.3, 1.1), (-1.2, 2.5), (2.0, -0.4)])
def test_general_retarder_matches_wikipedia(th, eta):
    c, s, e = np.cos(th), np.sin(th), np.exp(1j * eta)
    expected = np.exp(-0.5j * eta) * np.array(
        [[c * c + e * s * s, (1 - e) * c * s], [(1 - e) * c * s, s * s + e * c * c]])
    close(m.linear_retarder(eta, th), expected)
    # and the rotation form R(-theta) J0 R(theta)
    J0 = m.linear_retarder(eta, 0.0)
    close(m.rotate(J0, th), expected)
    close(m.rotation(th), [[c, s], [-s, c]])


def test_elliptical_retarder_reduces_to_linear():
    close(m.elliptical_retarder(0.7, 0.2, 0.0), m.linear_retarder(0.7, 0.2))


def test_linear_polarizer():
    th = 0.6
    c, s = np.cos(th), np.sin(th)
    close(m.linear_polarizer(th), [[c * c, c * s], [c * s, s * s]])


def test_circular_polarizers():
    close(m.circular_polarizer(+1), 0.5 * np.array([[1, 1j], [-1j, 1]]))
    close(m.circular_polarizer(-1), 0.5 * np.array([[1, -1j], [1j, 1]]))
    close(m.circular_polarizer(+1) @ F.right_circular(), F.right_circular())
    close(m.circular_polarizer(+1) @ F.left_circular(), [0, 0])


def test_polarizer_then_qwp_at_45_gives_right_circular():
    J = lx.circular_polarizer_sheet(0.0, +1).matrix(0.55)
    E = J @ F.horizontal()
    S = lx.analysis.stokes(E)
    close(S / S[0], [1, 0, 0, 1], 1e-12)
    J = lx.circular_polarizer_sheet(0.0, -1).matrix(0.55)
    S = lx.analysis.stokes(J @ F.horizontal())
    close(S / S[0], [1, 0, 0, -1], 1e-12)


def test_stokes_signs():
    close(lx.analysis.stokes(F.horizontal()), [1, 1, 0, 0])
    close(lx.analysis.stokes(F.vertical()), [1, -1, 0, 0])
    close(lx.analysis.stokes(F.diagonal()), [1, 0, 1, 0])
    close(lx.analysis.stokes(F.right_circular()), [1, 0, 0, 1])
    close(lx.analysis.stokes(F.left_circular()), [1, 0, 0, -1])
    close(lx.analysis.stokes(F.elliptical(0.0, jnp.pi / 4)), [1, 0, 0, 1])


def test_rotator_direction():
    E = m.rotator(0.3) @ F.horizontal()
    close(E, [np.cos(0.3), np.sin(0.3)])


def test_waveplate_axis_is_slow_axis():
    wl, d, dn, th = 0.55, 2.0, 0.1, 0.4
    eta = 2 * np.pi * dn * d / wl
    close(lx.Waveplate(d, dn, th).matrix(wl), m.linear_retarder(-eta, th))
    close(m.linear_retarder(-eta, th), m.linear_retarder(eta, th + np.pi / 2))


def test_opposite_phase_convention_is_conjugation():
    from loxiax.core.conventions import from_opposite_phase_convention, to_opposite_phase_convention

    E = F.right_circular()
    close(to_opposite_phase_convention(E), F.left_circular())
    close(from_opposite_phase_convention(to_opposite_phase_convention(E)), E)
