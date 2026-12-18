"""Polarised optical microscope: illumination, objective, compensator, colour."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax.microscope import condenser_directions

pytestmark = pytest.mark.slow

N, DX = 16, 0.25
MAT = lx.Uniaxial(1.5, 1.6)
X = (jnp.arange(N) + 0.5) * DX
XX, YY = jnp.meshgrid(X, X, indexing="ij")
WL = jnp.array([0.45, 0.55, 0.65])


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def slab(azimuth=jnp.pi / 4, thickness=2.0):
    """Uniform planar slab on the grid (exact answer from Jones calculus)."""
    return lx.LCLayer(thickness, MAT, jnp.zeros((1, N, N)), jnp.full((1, N, N), azimuth))


def texture():
    tilt = 0.7 * jnp.sin(2 * jnp.pi * XX / (N * DX))[None] * jnp.ones((6, 1, 1))
    twist = 0.4 * jnp.cos(2 * jnp.pi * YY / (N * DX))[None] * jnp.ones((6, 1, 1))
    return lx.LCLayer(2.0, MAT, tilt, twist)


def phase_grating(dn=0.2, thickness=0.1):
    """Thin isotropic phase grating (period 2 um along x): phase amplitude k0 dn d."""
    n = 1.5 + dn * jnp.cos(2 * jnp.pi * XX / (N * DX) * 2)
    return lx.LCLayer(thickness, lx.Uniaxial(n, n), jnp.zeros((1, N, N)),
                      jnp.zeros((1, N, N)))


def test_condenser_sampling():
    for rings in range(4):
        sx, sy, w = condenser_directions(0.3, rings)
        assert len(w) == (1 + 3 * rings * (rings + 1) if rings else 1)
        assert np.isclose(w.sum(), 1.0) and np.all(w > 0)
        assert np.all(np.hypot(sx, sy) <= 0.3 + 1e-12)
        assert np.allclose([sx @ w, sy @ w], 0.0, atol=1e-12)  # symmetric aperture
    assert len(condenser_directions(0.0, 3)[0]) == 1
    with pytest.raises(ValueError):
        condenser_directions(-0.1, 2)


@pytest.mark.parametrize("solver", [lx.DTMM(dx=DX), lx.BPM(dx=DX)])
def test_uniform_slab_matches_jones(solver):
    I = lx.Microscope(solver)(slab(), WL).intensity
    assert I.shape == (3, N, N)
    expected = jnp.sin(jnp.pi * 0.1 * 2.0 / WL) ** 2  # retarder at 45 deg, crossed
    close(I, jnp.broadcast_to(expected[:, None, None], I.shape), 1e-9 if lx.config.x64_enabled()
          else 2e-5)
    # parallel polarisers are the complement
    par = lx.Microscope(solver, analyzer=0.0)(slab(), WL).intensity
    close(I + par, jnp.ones_like(I), 1e-9 if lx.config.x64_enabled() else 2e-5)


@pytest.mark.parametrize("solver", [lx.DTMM(dx=DX), lx.BPM(dx=DX)])
def test_open_microscope_conserves_light(solver):
    """No polariser or analyser and no aperture: all light reaches the camera, for any
    illumination cone and focus."""
    m = lx.Microscope(solver, polarizer=None, analyzer=None, condenser_na=0.3,
                      condenser_rings=1, focus=-1.0)
    I = m(texture(), 0.55).intensity
    close(jnp.mean(I), 1.0, 1e-6 if lx.config.x64_enabled() else 1e-4)
    # unpolarised light through an analyser only: half, for an empty (isotropic) sample
    half = lx.Microscope(solver, polarizer=None, analyzer=0.3)(phase_grating(), 0.55)
    close(jnp.mean(half.intensity), 0.5, 1e-9 if lx.config.x64_enabled() else 1e-5)


def test_focus_and_aperture_on_a_phase_object():
    """A pure phase object is invisible in focus without polarisers, shows contrast when
    defocused, and an objective that passes only the zero order removes the contrast."""
    def image(**kw):
        m = lx.Microscope(lx.DTMM(dx=DX), polarizer=None, analyzer=None, **kw)
        return m(phase_grating(), 0.55).intensity

    in_focus = image(focus=-0.05)  # middle of the 0.1 um grating
    defocused = image(focus=3.0)
    assert float(jnp.std(in_focus)) < 0.01 < 0.05 < float(jnp.std(defocused))
    # first orders at sin(theta) = 0.55 / 2 = 0.275: an NA 0.2 objective passes only the
    # zero order (a single plane wave: perfectly uniform), NA 0.35 the first orders too
    close(image(focus=3.0, objective_na=0.2), jnp.full((N, N), 0.0) + image(
        focus=3.0, objective_na=0.2)[0, 0], 1e-9 if lx.config.x64_enabled() else 1e-5)
    close(image(focus=3.0, objective_na=0.35), defocused, 0.05)
    # defocus up and back down is the identity on propagating waves
    E = jnp.exp(1j * jnp.cos(XX))[..., None] * jnp.array([1.0, 0.0])
    there = lx.diffraction.propagate(E, 2.0, DX, DX, 0.55)
    close(lx.diffraction.propagate(there, -2.0, DX, DX, 0.55),
          lx.diffraction.lowpass(E, 1.0, DX, DX, 0.55), 1e-6)


def test_first_order_red_compensator():
    """Empty sample, crossed polarisers, full-wave plate at 45 deg: the classic magenta."""
    red = lx.Waveplate(55.0, 0.01, 45 * lx.deg)  # 550 nm retardation, dispersionless
    m = lx.Microscope(lx.DTMM(dx=DX), compensator=red)
    I = m(phase_grating(0.0), WL).intensity[:, 0, 0]
    close(I, jnp.sin(jnp.pi * 0.55 / WL) ** 2, 1e-9 if lx.config.x64_enabled() else 1e-5)


def test_tilted_illumination_matches_explicit_tilt():
    """One illumination direction on the grid's reciprocal lattice equals feeding the
    solver an explicitly tilted plane wave (the Bloch offset is exact)."""
    L = N * DX
    sx = 0.55 / L  # kx = 2 pi / L
    for solver in [lx.DTMM(dx=DX), lx.BPM(dx=DX)]:
        s = lx.Structure([texture()])
        k0 = 2 * jnp.pi / 0.55
        E0 = jnp.array([1.0, 0.0], dtype=jnp.result_type(1j))
        phase = jnp.exp(1j * k0 * sx * XX)[..., None]
        explicit = solver.solve(s, 0.55, E0 * phase).E_out
        bloch = solver.solve(s, 0.55, jnp.broadcast_to(E0, (N, N, 2)),
                             k_parallel=(k0 * sx, 0.0)).E_out
        # grid 16 x 0.25 um aliases a little near Nyquist for the explicit field
        close(explicit, bloch * phase, 1e-3)


def test_gradients_and_chunking():
    sample = texture()

    def mean_image(tilt_scale, focus, analyzer):
        layer = lx.replace(sample, tilt=tilt_scale * sample.tilt)
        m = lx.Microscope(lx.DTMM(dx=DX), analyzer=analyzer, focus=focus, condenser_na=0.2,
                          condenser_rings=1, objective_na=0.6)
        return jnp.mean(m(layer, WL).intensity * jnp.cos(XX))

    args = (1.0, -0.5, 1.4)
    g = jax.grad(mean_image, argnums=(0, 1, 2))(*args)
    h = 1e-4 if lx.config.x64_enabled() else 3e-2
    for i, gi in enumerate(g):
        up = list(args)
        dn = list(args)
        up[i] += h
        dn[i] -= h
        fd = (mean_image(*up) - mean_image(*dn)) / (2 * h)
        assert np.isfinite(float(gi))
        np.testing.assert_allclose(float(gi), float(fd), rtol=1e-4 if lx.config.x64_enabled()
                                   else 0.1, atol=1e-7 if lx.config.x64_enabled() else 1e-3)
    m1 = lx.Microscope(lx.DTMM(dx=DX), condenser_na=0.2, condenser_rings=1)
    m2 = lx.Microscope(lx.DTMM(dx=DX), condenser_na=0.2, condenser_rings=1, chunk=2)
    close(m1(sample, WL).intensity, m2(sample, WL).intensity)
    assert m1.n_directions == 7


def test_colour_images():
    wl = jnp.linspace(0.40, 0.70, 16)
    empty = phase_grating(0.0)
    white = lx.Microscope(lx.DTMM(dx=DX), analyzer=0.0)(empty, wl)
    rgb = white.rgb()
    assert rgb.shape == (N, N, 3)
    close(rgb, jnp.ones_like(rgb), 2e-3)  # white balance: full transmission is white
    lamp = lx.color.blackbody(wl, 3200.0)
    close(white.rgb(illuminant=lamp), jnp.ones_like(rgb), 2e-3)
    warm = white.rgb(illuminant=lamp, white_balance=False)[0, 0]
    assert warm[0] > warm[2]  # an unbalanced halogen lamp looks orange
    dark = lx.Microscope(lx.DTMM(dx=DX))(empty, wl)
    close(dark.rgb(), jnp.zeros_like(rgb), 1e-6)
    close(white.luminance(), jnp.ones((N, N)), 1e-3)


def test_validation():
    with pytest.raises(TypeError, match="grid solver"):
        lx.Microscope(lx.JonesScan())
    with pytest.raises(ValueError, match="tilted"):
        lx.Microscope(lx.RayTracer(dx=DX), condenser_na=0.2)
    with pytest.raises(ValueError, match="objective_na"):
        lx.Microscope(lx.DTMM(dx=DX), objective_na=0.0)
