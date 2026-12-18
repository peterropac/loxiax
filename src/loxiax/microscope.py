"""Polarised optical microscope: illumination, sample, objective, analyser, colour.

A :class:`Microscope` turns a sample on an ``(nx, ny)`` grid into the image a polarising
microscope would show, in the spirit of nemaktis:

1. **Köhler illumination.** The condenser aperture (``condenser_na``) is sampled with
   plane waves on concentric rings (``condenser_rings``); waves from different points of
   the aperture are mutually incoherent, so their images add in intensity. Each tilted
   wave is propagated with a Bloch offset, so any angle works on the periodic grid.
2. **Polariser.** A linear polariser at ``polarizer`` (rad), or unpolarised light
   (``polarizer=None``: two orthogonal polarisations added incoherently).
3. **Sample.** Any grid solver: :class:`~loxiax.DTMM` (fast, diffraction between
   slices) or :class:`~loxiax.BPM` (walk-off and anisotropic diffraction).
4. **Objective.** The image of the plane ``focus`` um above the sample's exit face
   (negative: inside the sample, as when focusing into the cell) is formed by propagating
   the exit field through the immersion medium and keeping the plane waves inside the
   objective's aperture (``objective_na``). Magnification is 1: image pixels are sample
   pixels.
5. **Compensator and analyser.** An optional Jones element (e.g. a first-order red plate,
   ``lx.Waveplate`` at 45 deg) and a linear analyser at ``analyzer`` (``None``: none).

Intensities are relative to the light reaching the sample: an empty sample between
parallel polarisers gives 1 everywhere. :meth:`Micrograph.rgb` turns spectral images into
colour (tabulated CIE observers, Bradford white balance, sRGB/Display P3/Rec. 2020),
:meth:`Micrograph.camera_rgb` simulates a colour camera from its spectral sensitivities, and
:meth:`Micrograph.to_colour` hands the spectral image to colour-science. Everything is
differentiable with respect to the sample, the polariser and analyser angles, the compensator
and the focus.

References
----------
The optical model follows nemaktis (G. Poy and S. Žumer, Soft Matter 15, 3659 (2019);
Opt. Express 28, 24327 (2020)), reimplemented in JAX. Köhler illumination: A. Köhler,
Z. wiss. Mikrosk. 10, 433 (1893).
Full list: ``docs/references.md``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ._pytree import pytree_dataclass, static_field
from .core import color as C
from .core import diffraction as Dif
from .core._numerics import full_precision, tensordot
from .core.matrices import linear_polarizer, matmul2, matvec2
from .layers.base import Layer
from .solvers.base import Solver
from .structures.base import Structure

__all__ = ["Microscope", "Micrograph", "condenser_directions"]


def condenser_directions(na: float, rings: int):
    """Sample points of a circular condenser aperture: ``(sx, sy, weight)`` NumPy arrays.

    ``sx, sy`` are the direction sines of the illuminating plane waves (``k_parallel =
    k0 (sx, sy)``); the centre plus ``6 i`` points on ring ``i = 1 .. rings`` at radius
    ``na i / rings``. Each point stands for an equal share of its annulus, so the weights
    are the aperture area each represents and sum to 1. ``na == 0`` or ``rings == 0`` gives
    normal incidence only.
    """
    if na < 0 or rings < 0:
        raise ValueError(f"condenser NA and rings must be >= 0, got {na}, {rings}")
    if na == 0 or rings == 0:
        return np.zeros(1), np.zeros(1), np.ones(1)
    sx, sy, w = [0.0], [0.0], [(0.5 / rings) ** 2]
    for i in range(1, rings + 1):
        inner, outer = (i - 0.5) / rings, min((i + 0.5) / rings, 1.0)
        m = 6 * i
        phi = 2 * np.pi * (np.arange(m) + 0.5 * (i % 2)) / m
        r = na * i / rings
        sx += list(r * np.cos(phi))
        sy += list(r * np.sin(phi))
        w += [(outer**2 - inner**2) / m] * m
    return np.asarray(sx), np.asarray(sy), np.asarray(w)


@pytree_dataclass
class Micrograph:
    """Images from a :class:`Microscope`.

    ``intensity`` has the wavelength axes first (the shape of ``wl``), then the sample's
    batch axes ending in ``(nx, ny)``; 1 means all the light reaching the sample.
    ``residual`` is BPM's worst GMRES residual over all illumination directions (``None``
    for other solvers).
    """

    intensity: jax.Array
    wl: jax.Array
    residual: jax.Array | None = None

    def xyz(self, illuminant=None, white_balance: bool = True, observer: str = "CIE 1931 2",
            cmf=None, adaptation: str = "Bradford"):
        """CIE XYZ images ``(..., nx, ny, 3)``; ``Y = 1`` for full transmission (needs 1-D
        ``wl``).

        ``illuminant``: lamp spectrum on ``wl``, ``"D65"``/``"A"``/``"E"`` or a
        colour-science object (default equal energy; :func:`loxiax.color.blackbody` for a
        halogen lamp). ``observer``/``cmf``: see :func:`loxiax.color.spectrum_to_xyz`.
        With ``white_balance`` the lamp's white is mapped to D65 by chromatic adaptation
        (``adaptation``, Bradford by default), as a camera's white balance does.
        """
        xyz = C.spectrum_to_xyz(self.intensity, self.wl, illuminant, observer, cmf)
        if white_balance:
            white = C.spectrum_to_xyz(jnp.ones_like(self.wl), self.wl, illuminant, observer,
                                      cmf)
            xyz = C.chromatic_adaptation(xyz, white, C.D65_WHITE, adaptation)
        return xyz

    def rgb(self, illuminant=None, exposure: float = 1.0, gamma: bool = True,
            white_balance: bool = True, space: str = "sRGB", observer: str = "CIE 1931 2",
            cmf=None, adaptation: str = "Bradford", clip: bool = True):
        """Display image ``(..., nx, ny, 3)`` in ``space`` (``"sRGB"``, ``"Display P3"``,
        ``"Rec. 2020"``), in ``[0, 1]`` with ``clip``.

        ``exposure`` scales the intensity before clipping (raise it for dark images). Other
        arguments as in :meth:`xyz`.
        """
        xyz = self.xyz(illuminant, white_balance, observer, cmf, adaptation) * exposure
        return C.xyz_to_rgb(xyz, space, gamma=gamma, clip=clip)

    def camera_rgb(self, sensitivities, illuminant=None, exposure: float = 1.0,
                   white_balance: bool = True, gamma: bool = False):
        """What a colour camera records: linear RGB ``(..., nx, ny, 3)`` from its spectral
        ``sensitivities`` (``(n_wl, 3)`` on ``wl``, a colour-science object or a dataset
        name such as ``"Nikon 5100 (NPL)"``). With ``white_balance`` full transmission gives
        (1, 1, 1). This is the image to compare with a raw (linear) micrograph; ``gamma``
        applies the sRGB curve for display.
        """
        rgb = C.spectrum_to_camera_rgb(self.intensity, self.wl, sensitivities, illuminant,
                                       white_balance) * exposure
        if gamma:
            rgb = C._encode(jnp.clip(rgb, 0.0, 1.0), "sRGB")
        return rgb

    def luminance(self, illuminant=None, observer: str = "CIE 1931 2"):
        """Brightness ``Y`` per pixel (a monochrome camera with the eye's sensitivity)."""
        return self.xyz(illuminant, white_balance=False, observer=observer)[..., 1]

    def to_colour(self, pixel=None):
        """Hand the spectra to colour-science.

        ``pixel=None``: ``(spectra, shape)``, the spectral image with the wavelength last
        and its ``colour.SpectralShape``, ready for ``colour.msds_to_XYZ(spectra, cmfs,
        illuminant, method="Integration", shape=shape)``. ``pixel=(i, j)`` (or any index
        into the image axes): that pixel's ``colour.SpectralDistribution``.
        """
        if pixel is None:
            return C.to_colour_image(self.intensity, self.wl)
        index = (slice(None),) + (tuple(pixel) if isinstance(pixel, tuple) else (pixel,))
        return C.to_colour(self.intensity[index], self.wl, name=f"loxiax pixel {pixel}")


@pytree_dataclass
class Microscope:
    """A polarising microscope (see the module docstring for the optical model).

    Parameters
    ----------
    solver
        A grid solver with ``dx`` (pixel size, um): :class:`~loxiax.DTMM` or
        :class:`~loxiax.BPM`; any grid solver for ``condenser_na=0``.
    polarizer, analyzer
        Angles (rad) of the linear polariser and analyser, or ``None`` for none. Default:
        crossed, polariser along x.
    compensator
        Optional Jones layer between objective and analyser, e.g.
        ``lx.Waveplate(thickness, dn, angle=45 * lx.deg)`` (first-order red plate:
        ``thickness * dn = 0.55``).
    focus
        Height (um) of the imaged plane above the sample's exit face; negative values
        focus into the sample. Differentiable.
    condenser_na, condenser_rings
        Illumination aperture and its sampling (``1 + 3 r (r + 1)`` plane waves for ``r``
        rings; each costs one solve). ``condenser_na=0``: parallel illumination.
    objective_na
        Objective aperture; ``None`` keeps every propagating plane wave.
    n_immersion
        Index of the medium between sample and objective (1 for a dry objective).
    chunk
        Wavelengths solved together (``None``: one at a time, least memory).
    """

    solver: Solver = static_field()
    polarizer: object = 0.0
    analyzer: object = jnp.pi / 2
    compensator: Layer | None = None
    focus: object = 0.0
    condenser_na: float = static_field(0.0)
    condenser_rings: int = static_field(2)
    objective_na: float | None = static_field(None)
    n_immersion: float = static_field(1.0)
    chunk: int | None = static_field(None)

    def __post_init__(self):
        s = self.solver
        if not isinstance(s, Solver) or not getattr(s, "needs_field", False) \
                or not hasattr(s, "dx"):
            raise TypeError(f"Microscope needs a grid solver such as lx.DTMM(dx=...) or "
                            f"lx.BPM(dx=...), got {s!r}")
        if self.condenser_na > 0 and self.condenser_rings > 0 \
                and not getattr(s, "supports_k_parallel", False):
            raise ValueError(f"{type(s).__name__} cannot propagate tilted plane waves; use "
                             "condenser_na=0 or lx.DTMM / lx.BPM")
        if not 0 <= self.condenser_na < self.n_immersion + 1:
            raise ValueError(f"condenser_na must be >= 0, got {self.condenser_na}")
        if self.objective_na is not None and self.objective_na <= 0:
            raise ValueError(f"objective_na must be positive or None, got {self.objective_na}")
        if self.chunk is not None and (not isinstance(self.chunk, int) or self.chunk < 1):
            raise ValueError(f"chunk must be a positive int or None, got {self.chunk!r}")

    @property
    def n_directions(self) -> int:
        """Number of illuminating plane waves (solves per wavelength and polarisation)."""
        return len(condenser_directions(self.condenser_na, self.condenser_rings)[0])

    def __call__(self, structure, wl) -> Micrograph:
        if isinstance(structure, Layer):
            structure = Structure([structure])
        wl = jnp.asarray(wl)
        out = _image_jit(self, structure, wl)
        if out.residual is not None:
            from .propagator import _check_residual

            _check_residual(out.residual, getattr(self.solver, "warn_residual", None))
        return out


def _analyser_matrix(mic, wl):
    """Jones matrix after the objective (compensator, then analyser), or ``None``."""
    J = None
    if mic.compensator is not None:
        J = Structure([mic.compensator]).matrix(wl)
    if mic.analyzer is not None:
        A = linear_polarizer(mic.analyzer)
        J = A if J is None else matmul2(A, J)
    return J


def _image(mic, structure, wl):
    with full_precision():  # no TF32 anywhere in the trace, user layers included
        return _image_body(mic, structure, wl)


def _image_body(mic, structure, wl):
    solver = mic.solver
    dx = solver.dx
    dy = dx if getattr(solver, "dy", None) is None else solver.dy
    sx, sy, weights = condenser_directions(mic.condenser_na, mic.condenser_rings)
    tilted = len(weights) > 1
    if mic.polarizer is None:  # unpolarised: two orthogonal polarisations, half each
        fields = jnp.eye(2, dtype=jnp.result_type(1j))
        pol_w = jnp.array([0.5, 0.5])
    else:
        p = jnp.asarray(mic.polarizer)
        fields = jnp.stack([jnp.cos(p), jnp.sin(p)])[None].astype(jnp.result_type(1j))
        pol_w = jnp.ones(1)
    sx, sy = jnp.asarray(sx), jnp.asarray(sy)
    weights = jnp.asarray(weights)
    has_residual = []  # set while tracing if the solver reports a residual (BPM)

    def one_wavelength(w):
        k0 = 2 * jnp.pi / w
        J = _analyser_matrix(mic, w)

        def one(E0, sxi, syi):
            if tilted:
                kp = (k0 * sxi, k0 * syi)
                out = solver.solve(structure, w, E0, k_parallel=kp)
            else:
                kp = None
                out = solver.solve(structure, w, E0)
            E = Dif.propagate(out.E_out, mic.focus, dx, dy, w, mic.n_immersion, kp)
            if mic.objective_na is not None:
                E = Dif.lowpass(E, mic.objective_na, dx, dy, w, kp)
            if J is not None:
                E = matvec2(J, E)
            I = jnp.sum(jnp.real(E * jnp.conj(E)), axis=-1)
            if out.residual is None:
                return I, jnp.zeros((), I.dtype)
            has_residual.append(True)
            return I, jnp.max(out.residual).astype(I.dtype)

        over_dirs = jax.vmap(one, in_axes=(None, 0, 0))
        I, r = jax.vmap(over_dirs, in_axes=(0, None, None))(fields, sx, sy)  # (pol, dir, ...)
        I = tensordot(pol_w[:, None] * weights[None, :], I, 2)
        return I, jnp.max(r)

    flat = wl.reshape(-1)
    if mic.chunk is None:
        I, r = jax.lax.map(one_wavelength, flat)
    else:
        I, r = jax.lax.map(one_wavelength, flat, batch_size=mic.chunk)
    I = I.reshape(wl.shape + I.shape[1:])
    return Micrograph(intensity=I, wl=wl, residual=jnp.max(r) if has_residual else None)


_image_jit = jax.jit(_image)
