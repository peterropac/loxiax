"""Spectrum -> colour for simulated micrographs (differentiable), and colour-science interop.

Everything here is JAX and differentiable with respect to the spectra:

* **Observers** (:func:`cie_xyz_cmf`): the tabulated CIE 1931 2-degree (default) and CIE
  1964 10-degree colour-matching functions (1 nm tables, interpolated linearly), or the
  analytic multi-lobe fit of Wyman, Sloan and Shirley (JCGT 2013, ``"wyman2013"``).
* **Illuminants** (:func:`illuminant`): CIE D65 (tabulated), A and E, and
  :func:`blackbody` for any lamp temperature.
* **Tristimulus values** (:func:`spectrum_to_xyz`), white balance by chromatic adaptation
  (:func:`chromatic_adaptation`: Bradford, CAT02, CAT16, Von Kries, XYZ scaling), RGB
  encodings (:func:`xyz_to_rgb`: sRGB, Display P3, Rec. 2020), and camera images from
  measured RGB sensitivities (:func:`spectrum_to_camera_rgb`).

Interop with `colour-science <https://www.colour-science.org>`_ (optional, ``pip install
colour-science``): :func:`from_colour` samples any of its spectral data (observers,
illuminants, light sources, camera sensitivities) on loxiax wavelengths, and
:func:`to_colour` / :func:`to_colour_image` turn loxiax spectra and spectral images into
its objects. Wavelengths are in micrometres here and in nanometres in colour-science; the
conversion happens in these functions. XYZ here has ``Y = 1`` for full transmission
(colour-science's default scale is 100).

References
----------
Observers: ISO/CIE 11664-1:2019; illuminants: ISO/CIE 11664-2:2022. Analytic observer:
C. Wyman, P.-P. Sloan and P. Shirley, J. Comput. Graph. Tech. 2(2), 1 (2013). Bradford:
K. M. Lam (1985); CAT02: CIE 159:2004; CAT16: C. Li et al., Color Res. Appl. 42, 703
(2017). sRGB: IEC 61966-2-1; Display P3: SMPTE EG 432-1 primaries; Rec. 2020: ITU-R
BT.2020.
Full list: ``docs/references.md``.
"""

import functools
import sys
from importlib import resources

import jax.numpy as jnp
import numpy as np

from ._numerics import einsum

__all__ = [
    "OBSERVERS", "RGB_SPACES", "CHROMATIC_ADAPTATIONS", "D65_WHITE", "cie_xyz_cmf",
    "illuminant", "blackbody", "spectrum_to_xyz", "xy_to_xyz", "chromatic_adaptation",
    "xyz_to_rgb", "xyz_to_srgb", "spectrum_to_srgb", "spectrum_to_camera_rgb",
    "from_colour", "to_colour", "to_colour_image",
]

#: observers accepted by :func:`cie_xyz_cmf`
OBSERVERS = ("CIE 1931 2", "CIE 1964 10", "wyman2013")
_TABLES = {"CIE 1931 2": "cie_1931_2deg.csv", "CIE 1964 10": "cie_1964_10deg.csv"}


@functools.cache
def _table(name: str) -> np.ndarray:
    path = resources.files("loxiax") / "data" / name
    with path.open() as f:
        return np.loadtxt(f, delimiter=",", comments="#")


# ---------------------------------------------------------------------------------------
# Observers and illuminants
# ---------------------------------------------------------------------------------------
def _g(x, mu, s1, s2):
    s = jnp.where(x < mu, s1, s2)
    return jnp.exp(-0.5 * ((x - mu) / s) ** 2)


def _wyman2013(nm):
    x = 1.056 * _g(nm, 599.8, 37.9, 31.0) + 0.362 * _g(nm, 442.0, 16.0, 26.7) \
        - 0.065 * _g(nm, 501.1, 20.4, 26.2)
    y = 0.821 * _g(nm, 568.8, 46.9, 40.5) + 0.286 * _g(nm, 530.9, 16.3, 31.1)
    z = 1.217 * _g(nm, 437.0, 11.8, 36.0) + 0.681 * _g(nm, 459.0, 26.0, 13.8)
    return jnp.stack([x, y, z], -1)


def cie_xyz_cmf(wl, observer: str = "CIE 1931 2"):
    """Colour-matching functions ``(..., 3)`` at wavelengths ``wl`` (um).

    ``observer``: ``"CIE 1931 2"`` (default) or ``"CIE 1964 10"`` (ISO/CIE 11664-1 tables,
    360-830 nm, zero outside), or ``"wyman2013"`` (analytic fit to the 1931 observer).
    """
    nm = jnp.asarray(wl) * 1e3
    if observer == "wyman2013":
        return _wyman2013(nm)
    if observer not in _TABLES:
        raise ValueError(f"unknown observer {observer!r}; use one of {OBSERVERS}")
    t = _table(_TABLES[observer])
    return jnp.stack([jnp.interp(nm, t[:, 0], t[:, i], left=0.0, right=0.0)
                      for i in (1, 2, 3)], -1)


def blackbody(wl, temperature=3200.0):
    """Planck spectrum at ``wl`` (um) for ``temperature`` (K), normalised to a maximum of 1
    over the given wavelengths. 3200 K is a typical halogen microscope lamp."""
    wl = jnp.asarray(wl)
    c2 = 14387.77  # second radiation constant hc/k_B in um K
    b = wl**-5 / jnp.expm1(c2 / (wl * temperature))
    return b / jnp.max(b)


def illuminant(name: str, wl):
    """Relative spectral power of a CIE illuminant at ``wl`` (um), 1 at 560 nm.

    ``"D65"`` (daylight, tabulated 300-780 nm; edge values outside), ``"A"`` (incandescent,
    the CIE's Planck formula, about 2856 K) or ``"E"`` (equal energy).
    """
    wl = jnp.asarray(wl)
    if name == "E":
        return jnp.ones_like(wl)
    if name == "A":
        def planck(w):  # CIE definition: c2 = 1.435e4 um K, T = 2848 K (2856 K today)
            return w**-5 / jnp.expm1(14350.0 / (w * 2848.0))
        return planck(wl) / planck(0.56)
    if name == "D65":
        t = _table("cie_d65.csv")
        return jnp.interp(wl * 1e3, t[:, 0], t[:, 1]) / float(np.interp(560.0, t[:, 0],
                                                                         t[:, 1]))
    raise ValueError(f"unknown illuminant {name!r}; use 'D65', 'A', 'E', blackbody(wl, T) "
                     "or from_colour(...)")


def _spectrum(spec, wl):
    """Illuminant/sensitivity argument -> array on ``wl``: a name, an array, a
    colour-science object, or ``None`` (equal energy)."""
    if spec is None:
        return jnp.ones_like(jnp.asarray(wl))
    if isinstance(spec, str):
        if spec in ("D65", "A", "E"):
            return illuminant(spec, wl)
        return from_colour(spec, wl)
    if hasattr(spec, "wavelengths") and hasattr(spec, "values"):  # colour-science object
        return from_colour(spec, wl)
    return jnp.asarray(spec)


# ---------------------------------------------------------------------------------------
# Tristimulus values, white balance, RGB
# ---------------------------------------------------------------------------------------
def _integrate(spec, weights, wl):
    """``int spec(wl) weights(wl, c) dwl`` with the wavelength on axis 0 of ``spec``."""
    s = jnp.moveaxis(jnp.asarray(spec), 0, -1)[..., None]
    return jnp.trapezoid(s * weights, wl, axis=-2)


def spectrum_to_xyz(spectrum, wl, illuminant=None, observer: str = "CIE 1931 2", cmf=None):
    """Integrate a transmission spectrum (wavelength on axis 0) to CIE XYZ ``(..., 3)``.

    ``illuminant``: lamp spectrum on ``wl``, a name (``"D65"``, ``"A"``, ``"E"``) or a
    colour-science object (default equal energy). ``cmf``: your own colour-matching
    functions ``(n_wl, 3)`` instead of ``observer``. Normalised so that full transmission
    gives ``Y = 1``.
    """
    wl = jnp.asarray(wl)
    if wl.ndim != 1:
        raise ValueError(f"spectrum_to_xyz needs 1-D wavelengths, got shape {wl.shape}")
    cmf = cie_xyz_cmf(wl, observer) if cmf is None else _spectrum(cmf, wl)
    w = _spectrum(illuminant, wl)[:, None] * cmf
    return _integrate(spectrum, w, wl) / jnp.trapezoid(w[:, 1], wl)


def xy_to_xyz(x, y):
    """Chromaticity -> XYZ with ``Y = 1`` (NumPy)."""
    return np.array([x / y, 1.0, (1 - x - y) / y])


#: XYZ of the D65 white point used by sRGB, Display P3 and Rec. 2020 (``Y = 1``)
D65_WHITE = tuple(xy_to_xyz(0.3127, 0.3290))

#: cone-response matrices for :func:`chromatic_adaptation`
CHROMATIC_ADAPTATIONS = {
    "Bradford": np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367],
                          [0.0389, -0.0685, 1.0296]]),
    "CAT02": np.array([[0.7328, 0.4296, -0.1624], [-0.7036, 1.6975, 0.0061],
                       [0.0030, 0.0136, 0.9834]]),
    "CAT16": np.array([[0.401288, 0.650173, -0.051461], [-0.250268, 1.204414, 0.045854],
                       [-0.002079, 0.048952, 0.953127]]),
    "Von Kries": np.array([[0.40024, 0.70760, -0.08081], [-0.22630, 1.16532, 0.04570],
                           [0.0, 0.0, 0.91822]]),
    "XYZ Scaling": np.eye(3),
}


def chromatic_adaptation(xyz, white_from, white_to=D65_WHITE, method: str = "Bradford"):
    """Adapt XYZ ``(..., 3)`` seen under ``white_from`` to ``white_to`` (von Kries scaling
    of cone responses; ``method`` picks the cone space, Bradford by default). This is how
    a camera's white balance works: a white sample maps exactly to ``white_to``."""
    if method not in CHROMATIC_ADAPTATIONS:
        raise ValueError(f"unknown adaptation {method!r}; use one of "
                         f"{tuple(CHROMATIC_ADAPTATIONS)}")
    xyz = jnp.asarray(xyz)
    M = jnp.asarray(CHROMATIC_ADAPTATIONS[method], xyz.dtype)
    Minv = jnp.asarray(np.linalg.inv(CHROMATIC_ADAPTATIONS[method]), xyz.dtype)
    gain = einsum("ij,...j->...i", M, jnp.asarray(white_to, xyz.dtype)) / \
        einsum("ij,...j->...i", M, jnp.asarray(white_from, xyz.dtype))
    lms = einsum("ij,...j->...i", M, xyz) * gain
    return einsum("ij,...j->...i", Minv, lms)


def _npm(primaries, white_xy):
    """XYZ -> RGB matrix from primaries' and white's chromaticities."""
    P = np.stack([xy_to_xyz(*p) for p in primaries], axis=1)
    S = np.linalg.solve(P, xy_to_xyz(*white_xy))
    return np.linalg.inv(P * S)


#: XYZ -> linear RGB matrices and transfer functions (all D65)
RGB_SPACES = {
    "sRGB": (np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                       [0.0557, -0.2040, 1.0570]]), "sRGB"),  # IEC 61966-2-1
    "Display P3": (_npm([(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)], (0.3127, 0.3290)),
                   "sRGB"),
    "Rec. 2020": (_npm([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)], (0.3127, 0.3290)),
                  "Rec. 2020"),
}


def _encode(rgb, transfer):
    if transfer == "sRGB":
        return jnp.where(rgb <= 0.0031308, 12.92 * rgb,
                         1.055 * jnp.where(rgb > 0.0031308, rgb, 1.0) ** (1 / 2.4) - 0.055)
    a, b = 1.09929682680944, 0.018053968510807  # ITU-R BT.2020
    return jnp.where(rgb < b, 4.5 * rgb, a * jnp.where(rgb >= b, rgb, 1.0) ** 0.45 - (a - 1))


def xyz_to_rgb(xyz, space: str = "sRGB", gamma: bool = True, clip: bool = True):
    """Convert XYZ ``(..., 3)`` (D65-referred, ``Y = 1`` white) to RGB in ``space``
    (``"sRGB"``, ``"Display P3"`` or ``"Rec. 2020"``); optionally clip to [0, 1] and apply
    the space's transfer function. Clipping shifts the hue of out-of-gamut colours (common
    for saturated interference colours in sRGB); wider spaces keep more of them."""
    if space not in RGB_SPACES:
        raise ValueError(f"unknown RGB space {space!r}; use one of {tuple(RGB_SPACES)}")
    matrix, transfer = RGB_SPACES[space]
    xyz = jnp.asarray(xyz)
    rgb = einsum("ij,...j->...i", jnp.asarray(matrix, xyz.dtype), xyz)
    if clip:
        rgb = jnp.clip(rgb, 0.0, 1.0)
    return _encode(rgb, transfer) if gamma else rgb


def xyz_to_srgb(xyz, gamma: bool = True, clip: bool = True):
    """Convert XYZ ``(..., 3)`` to sRGB (D65 white); optionally gamma-encode and clip."""
    return xyz_to_rgb(xyz, "sRGB", gamma, clip)


def spectrum_to_srgb(spectrum, wl, illuminant=None, gamma: bool = True):
    """Convenience: spectrum (wavelength on axis 0) -> sRGB ``(..., 3)`` (no white balance;
    see :meth:`loxiax.Micrograph.rgb` for balanced images)."""
    return xyz_to_srgb(spectrum_to_xyz(spectrum, wl, illuminant), gamma=gamma)


def spectrum_to_camera_rgb(spectrum, wl, sensitivities, illuminant=None,
                           white_balance: bool = True):
    """Linear camera RGB ``(..., 3)`` from a transmission spectrum (wavelength on axis 0).

    ``sensitivities``: the camera's spectral sensitivities ``(n_wl, 3)`` on ``wl``, a
    colour-science object or name (e.g. ``"Nikon 5100 (NPL)"``). With ``white_balance``
    each channel is scaled so that full transmission gives (1, 1, 1), like a camera's white
    balance; otherwise only so that green gives 1.
    """
    wl = jnp.asarray(wl)
    S = _spectrum(sensitivities, wl)
    w = _spectrum(illuminant, wl)[:, None] * S
    raw = _integrate(spectrum, w, wl)
    white = jnp.trapezoid(w, wl, axis=0)
    return raw / (white if white_balance else white[1])


# ---------------------------------------------------------------------------------------
# colour-science interop
# ---------------------------------------------------------------------------------------
def _colour():
    """Import colour-science without side effects on other imports.

    When an optional dependency of colour-science (matplotlib, scipy, ...) is missing, it
    puts a ``unittest.mock.MagicMock`` into ``sys.modules`` under that name, so a later
    ``import matplotlib`` anywhere in the program "succeeds" and returns the mock. Any such
    placeholder added by this import is removed again.
    """
    before = set(sys.modules)
    try:
        import colour
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("this needs colour-science: pip install colour-science "
                          "(or pip install loxiax[colour])") from e
    for name in set(sys.modules) - before:
        if type(sys.modules[name]).__module__ == "unittest.mock":
            del sys.modules[name]
    return colour


def _lookup(colour, name):
    tables = ("MSDS_CMFS", "MSDS_CAMERA_SENSITIVITIES", "SDS_ILLUMINANTS", "SDS_LIGHT_SOURCES",
              "SDS_FILTERS", "SDS_LENSES", "SDS_LEFS")
    for t in tables:
        table = getattr(colour, t, None)
        if table is not None and name in table:
            return table[name]
    raise KeyError(f"{name!r} is not in colour-science's datasets ({', '.join(tables)})")


def from_colour(data, wl):
    """Sample colour-science spectral data on loxiax wavelengths ``wl`` (um).

    ``data``: a ``colour.SpectralDistribution`` or ``MultiSpectralDistributions``, or the
    name of one in colour-science's datasets (observers such as ``"CIE 2015 2 Degree
    Standard Observer"``, illuminants such as ``"FL2"``, light sources, camera sensitivities
    such as ``"Nikon 5100 (NPL)"``). Returns ``(n_wl,)`` or ``(n_wl, n_channels)``.
    Multi-channel data (observers, sensitivities) are zero outside their range; single
    spectra keep colour-science's extrapolation (constant).
    """
    colour = _colour()
    if isinstance(data, str):
        data = _lookup(colour, data)
    nm = np.asarray(wl, dtype=float) * 1e3
    values = np.asarray(data[nm], dtype=float)
    if isinstance(data, colour.MultiSpectralDistributions):
        lo, hi = data.wavelengths[0] - 1e-3, data.wavelengths[-1] + 1e-3  # float32 slack
        values = np.where(((nm >= lo) & (nm <= hi))[..., None], values, 0.0)
    return jnp.asarray(values)


def _nm(wl):
    nm = np.asarray(wl, dtype=float).reshape(-1) * 1e3
    if nm.ndim != 1 or nm.size < 2:
        raise ValueError("needs at least two wavelengths in a 1-D array")
    return nm


def to_colour(spectra, wl, name: str | None = None, labels=None):
    """loxiax spectra -> colour-science objects (wavelength on axis 0, as in ``Result`` and
    ``Micrograph``): 1-D -> ``colour.SpectralDistribution``; 2-D ``(n_wl, k)`` ->
    ``colour.MultiSpectralDistributions`` with ``labels``. For images use
    :func:`to_colour_image`."""
    colour = _colour()
    nm = _nm(wl)
    values = np.asarray(spectra, dtype=float)
    if values.shape[0] != nm.size:
        raise ValueError(f"wavelength axis 0 has {values.shape[0]} entries, wl has {nm.size}")
    if values.ndim == 1:
        return colour.SpectralDistribution(values, nm, name=name or "loxiax")
    if values.ndim == 2:
        labels = labels or [f"{i}" for i in range(values.shape[1])]
        return colour.MultiSpectralDistributions(values, nm, labels=labels,
                                                 name=name or "loxiax")
    raise ValueError(f"to_colour takes 1-D or 2-D spectra, got shape {values.shape}; use "
                     "to_colour_image for images")


def to_colour_image(spectra, wl):
    """A spectral image (wavelength on axis 0) -> ``(array, shape)`` for colour-science:
    the array has the wavelength last, as ``colour.msds_to_XYZ`` expects, and ``shape`` is
    the matching ``colour.SpectralShape`` (wavelengths must be evenly spaced)::

        spectra, shape = lx.color.to_colour_image(img.intensity, img.wl)
        XYZ = colour.msds_to_XYZ(spectra, cmfs, illuminant, method="Integration",
                                 shape=shape) / 100
    """
    colour = _colour()
    nm = _nm(wl)
    step = np.diff(nm)
    interval = float(step.mean())
    if not np.allclose(step, interval, rtol=1e-3, atol=0):  # float32 wavelengths: slack
        raise ValueError("colour-science spectral images need evenly spaced wavelengths; "
                         "use jnp.linspace or convert pixels one by one with to_colour")
    start, interval = round(float(nm[0]), 3), round(interval, 3)
    shape = colour.SpectralShape(start, round(start + interval * (nm.size - 1), 3), interval)
    return np.moveaxis(np.asarray(spectra, dtype=float), 0, -1), shape
