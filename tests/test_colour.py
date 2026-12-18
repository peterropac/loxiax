"""Colour: tabulated observers, illuminants, white balance, RGB spaces, cameras, and
round trips with colour-science (skipped where it is not installed)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax.core import color as C

WL1 = jnp.arange(360, 831, 1.0) / 1e3  # full CIE range, 1 nm
WL5 = jnp.arange(380, 781, 5.0) / 1e3


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def interference(wl, retardance=0.8):
    """Crossed-polariser spectrum of a retarder at 45 deg (a typical POM colour)."""
    return jnp.sin(jnp.pi * retardance / wl) ** 2


def test_observers_and_illuminants():
    cmf = C.cie_xyz_cmf(WL1)
    assert cmf.shape == (471, 3)
    i555 = 195
    close(cmf[i555], [0.5121, 1.0, 0.005749999], 1e-4)  # CIE 1931 table at 555 nm
    close(C.cie_xyz_cmf(jnp.array([0.30, 0.90])), jnp.zeros((2, 3)))  # zero outside
    # the analytic fit is close to the table (it is the fast approximation)
    assert float(jnp.max(jnp.abs(C.cie_xyz_cmf(WL1, "wyman2013") - cmf))) < 0.03
    assert float(jnp.max(jnp.abs(C.cie_xyz_cmf(WL1, "CIE 1964 10") - cmf))) > 0.05
    for name in ("D65", "A", "E"):
        close(C.illuminant(name, jnp.array([0.56]))[0], 1.0, 1e-6)
    with pytest.raises(ValueError, match="observer"):
        C.cie_xyz_cmf(WL1, "CIE 1931")
    with pytest.raises(ValueError, match="illuminant"):
        C.illuminant("F2", WL1)


def test_white_balance_and_rgb_spaces():
    white = jnp.ones_like(WL5)
    for space in C.RGB_SPACES:
        for lamp in (None, "D65", "A", lx.color.blackbody(WL5, 3200.0)):
            xyz = C.spectrum_to_xyz(white, WL5, lamp)
            balanced = C.chromatic_adaptation(xyz, xyz)  # white -> D65 white
            close(C.xyz_to_rgb(balanced, space, gamma=False), jnp.ones(3), 2e-4)
    # D65 lamp needs (almost) no adaptation
    xyz = C.spectrum_to_xyz(jnp.ones_like(WL1), WL1, "D65")
    close(xyz, C.D65_WHITE, 2e-3)
    # adaptation is linear, exact for the white and the identity for equal whites
    v = jnp.array([0.3, 0.4, 0.2])
    close(C.chromatic_adaptation(v, C.D65_WHITE, C.D65_WHITE), v, 1e-12)
    with pytest.raises(ValueError, match="RGB space"):
        C.xyz_to_rgb(v, "Adobe RGB")
    with pytest.raises(ValueError, match="adaptation"):
        C.chromatic_adaptation(v, C.D65_WHITE, method="Hunt")


def test_camera_rgb():
    S = jnp.stack([jnp.exp(-((WL5 - c) / 0.04) ** 2) for c in (0.60, 0.54, 0.46)], -1)
    flat = jnp.full((WL5.size, 2), 0.5)
    rgb = C.spectrum_to_camera_rgb(flat, WL5, S, "A")
    close(rgb, jnp.full((2, 3), 0.5), 1e-12)
    T = interference(WL5)
    g = jax.grad(lambda r: jnp.sum(C.spectrum_to_camera_rgb(interference(WL5, r), WL5, S)))
    assert np.isfinite(float(g(0.8)))
    assert C.spectrum_to_camera_rgb(T, WL5, S).shape == (3,)


def test_micrograph_colour_methods():
    N = 4
    T = jnp.broadcast_to(interference(WL5)[:, None, None], (WL5.size, N, N))
    img = lx.Micrograph(intensity=T, wl=WL5)
    for space in ("sRGB", "Display P3", "Rec. 2020"):
        assert img.rgb(space=space).shape == (N, N, 3)
    white = lx.Micrograph(intensity=jnp.ones((WL5.size, N, N)), wl=WL5)
    for lamp in (None, "A", "D65"):
        close(white.rgb(illuminant=lamp), jnp.ones((N, N, 3)), 2e-4)
    close(white.luminance(), jnp.ones((N, N)), 1e-9)
    warm = white.rgb(illuminant="A", white_balance=False)[0, 0]
    assert warm[0] > warm[2]
    S = jnp.stack([jnp.exp(-((WL5 - c) / 0.04) ** 2) for c in (0.60, 0.54, 0.46)], -1)
    close(white.camera_rgb(S), jnp.ones((N, N, 3)), 1e-12)


# ---------------------------------------------------------------------------------------
# colour-science
# ---------------------------------------------------------------------------------------
try:  # through loxiax, which removes colour-science's mock modules (see below)
    colour = C._colour()
except ImportError:  # the tests above still run
    colour = None
needs_colour = pytest.mark.skipif(colour is None, reason="colour-science not installed")


@needs_colour
def test_tables_match_colour_science():
    ref = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    close(C.cie_xyz_cmf(WL1), ref[np.asarray(WL1) * 1e3], 1e-6)
    ref10 = colour.MSDS_CMFS["CIE 1964 10 Degree Standard Observer"]
    close(C.cie_xyz_cmf(WL1, "CIE 1964 10"), ref10[np.asarray(WL1) * 1e3], 1e-6)
    w = jnp.arange(300, 781, 5.0) / 1e3
    for name in ("D65", "A"):
        sd = colour.SDS_ILLUMINANTS[name]
        expected = sd[np.asarray(w) * 1e3] / sd[560.0]
        close(C.illuminant(name, w), expected, 1e-5 * float(np.max(expected)))  # 6 digits


@needs_colour
def test_xyz_adaptation_and_rgb_match_colour_science():
    T = jnp.stack([interference(WL1, r) for r in (0.3, 0.8, 1.4)], -1)
    for lamp in ("D65", "A"):
        ours = C.spectrum_to_xyz(T, WL1, lamp)
        ref = colour.msds_to_XYZ(np.asarray(T).T, illuminant=colour.SDS_ILLUMINANTS[lamp],
                                 method="Integration",
                                 shape=colour.SpectralShape(360, 830, 1)) / 100
        close(ours, ref, 2e-4)
    xyz = jnp.array([[0.3, 0.4, 0.2], [0.7, 0.6, 0.9]])
    A = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["A"])
    for method in ("Bradford", "CAT02", "CAT16", "Von Kries"):
        ref = colour.chromatic_adaptation(np.asarray(xyz), A, np.asarray(C.D65_WHITE),
                                          method="Von Kries", transform=method)
        close(C.chromatic_adaptation(xyz, A, C.D65_WHITE, method), ref, 1e-9)
    for ours, name in [("sRGB", "sRGB"), ("Display P3", "Display P3"),
                       ("Rec. 2020", "ITU-R BT.2020")]:
        space = colour.RGB_COLOURSPACES[name]
        ref = colour.XYZ_to_RGB(np.asarray(xyz), space, apply_cctf_encoding=False)
        close(C.xyz_to_rgb(xyz, ours, gamma=False, clip=False), ref, 1e-6)
        ref = colour.XYZ_to_RGB(np.asarray(xyz) * 0.5, space, apply_cctf_encoding=True)
        if name != "ITU-R BT.2020":  # colour encodes BT.2020 with BT.1886 by default
            close(C.xyz_to_rgb(xyz * 0.5, ours, clip=False), ref, 1e-6)


@needs_colour
def test_from_colour():
    cmf = C.from_colour("CIE 1931 2 Degree Standard Observer", WL5)
    close(cmf, C.cie_xyz_cmf(WL5), 1e-6)
    close(C.from_colour("CIE 1931 2 Degree Standard Observer", jnp.array([0.30]))[0],
          jnp.zeros(3))  # zero outside the table
    cam = C.from_colour("Nikon 5100 (NPL)", WL5)
    assert cam.shape == (WL5.size, 3) and float(cam.min()) > -1e-6
    fl2 = C.from_colour(colour.SDS_ILLUMINANTS["FL2"], WL5)
    assert fl2.shape == WL5.shape
    # names and colour-science objects work wherever an illuminant or observer is taken
    T = interference(WL5)
    close(C.spectrum_to_xyz(T, WL5, "FL2"), C.spectrum_to_xyz(T, WL5, fl2), 1e-12)
    close(C.spectrum_to_xyz(T, WL5, cmf="CIE 2015 2 Degree Standard Observer"),
          C.spectrum_to_xyz(T, WL5, cmf=C.from_colour(
              "CIE 2015 2 Degree Standard Observer", WL5)), 1e-12)
    with pytest.raises(KeyError, match="datasets"):
        C.from_colour("no such lamp", WL5)


@needs_colour
def test_export_to_colour_science():
    N = 3
    T = jnp.stack([interference(WL5, r) for r in (0.3, 0.8, 1.4)], -1)  # (n_wl, 3)
    sd = C.to_colour(T[:, 1], WL5, name="retarder")
    assert isinstance(sd, colour.SpectralDistribution)
    close(sd.wavelengths, np.asarray(WL5) * 1e3, 1e-9)
    close(sd.values, T[:, 1])
    msds = C.to_colour(T, WL5, labels=["a", "b", "c"])
    assert isinstance(msds, colour.MultiSpectralDistributions)
    assert list(msds.labels) == ["a", "b", "c"]
    # a micrograph's spectral image goes straight into colour.msds_to_XYZ
    img = lx.Micrograph(intensity=jnp.broadcast_to(T[:, None, :], (WL5.size, N, 3)), wl=WL5)
    spectra, shape = img.to_colour()
    assert spectra.shape == (N, 3, WL5.size)
    assert (shape.start, shape.end, shape.interval) == (380, 780, 5)
    ref = colour.msds_to_XYZ(spectra, method="Integration", shape=shape) / 100
    close(img.xyz(white_balance=False), ref, 2e-3)  # trapezoid vs rectangle rule at the ends
    px = img.to_colour(pixel=(1, 2))
    close(px.values, T[:, 2])
    with pytest.raises(ValueError, match="evenly"):
        C.to_colour_image(T, jnp.concatenate([WL5[:-1], WL5[-1:] + 0.001]))


@needs_colour
def test_colour_import_leaves_no_mock_modules():
    """colour-science replaces missing optional dependencies (e.g. matplotlib) with
    MagicMock objects in sys.modules; loxiax removes them, so code that does
    ``try: import matplotlib`` still sees the truth (this broke the examples in CI)."""
    import sys

    mocks = [name for name, module in sys.modules.items()
             if type(module).__module__ == "unittest.mock"]
    assert mocks == []
