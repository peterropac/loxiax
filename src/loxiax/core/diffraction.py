"""Scalar diffraction on a regular (x, y) grid with the angular-spectrum method.

Fields are ``(..., nx, ny, c)``: two grid axes followed by the component axis (2 for Jones
vectors). Grid spacings ``dx``, ``dy`` and wavelengths are in um. Propagation uses the exact
kernel ``exp(i kz dz)`` with ``kz = sqrt((k0 n)^2 - kx^2 - ky^2)``, so it is not paraxial;
evanescent components decay.

Tilted illumination uses a Bloch offset ``k_parallel = (kx0, ky0)``: the field is
``A(x, y) exp(i (kx0 x + ky0 y))`` with ``A`` periodic on the grid, and every function here
works on ``A`` with the plane-wave components shifted to ``(kx + kx0, ky + ky0)``. That
allows any angle of incidence on a periodic grid (not only multiples of ``2 pi / L``). The
offsets may carry leading batch axes.

References
----------
J. W. Goodman, Introduction to Fourier Optics, 4th ed. (2017).
Full list: ``docs/references.md``.
"""

import jax.numpy as jnp

__all__ = ["transverse_k", "transverse_k2", "angular_spectrum_kernel", "propagate",
           "lowpass"]


def transverse_k(nx, ny, dx, dy, k_parallel=None):
    """``(kx, ky)`` on the FFT grid, shapes ``(..., nx, 1)`` and ``(..., 1, ny)`` (rad / um),
    shifted by the Bloch offset ``k_parallel`` if given."""
    kx = 2 * jnp.pi * jnp.fft.fftfreq(nx, dx)[:, None]
    ky = 2 * jnp.pi * jnp.fft.fftfreq(ny, dy)[None, :]
    if k_parallel is not None:
        kx = kx + jnp.asarray(k_parallel[0])[..., None, None]
        ky = ky + jnp.asarray(k_parallel[1])[..., None, None]
    return kx, ky


def transverse_k2(nx, ny, dx, dy, k_parallel=None):
    """``kx^2 + ky^2`` on the FFT grid ``(nx, ny)`` (rad^2 / um^2), Bloch-shifted if given."""
    kx, ky = transverse_k(nx, ny, dx, dy, k_parallel)
    return kx**2 + ky**2


def angular_spectrum_kernel(nx, ny, dx, dy, wl, n, dz, *, relative=True, k_parallel=None):
    """``exp(i (kz - k0 n) dz)`` (``relative=True``) or ``exp(i kz dz)`` on the FFT grid.

    ``n`` may carry leading batch axes; the result is ``(..., nx, ny)``.
    """
    k = 2 * jnp.pi * jnp.asarray(n) / wl
    k = jnp.asarray(k)[..., None, None]
    kz = jnp.sqrt(k**2 - transverse_k2(nx, ny, dx, dy, k_parallel) + 0j)
    return jnp.exp(1j * (kz - k if relative else kz) * dz)


def _fft2(E):
    return jnp.fft.fft2(E, axes=(-3, -2))


def _ifft2(E):
    return jnp.fft.ifft2(E, axes=(-3, -2))


def propagate(E, dz, dx, dy, wl, n=1.0, k_parallel=None):
    """Propagate fields ``(..., nx, ny, c)`` by ``dz`` through a homogeneous medium ``n``.

    ``dz < 0`` propagates backwards (e.g. to image a plane inside the sample); evanescent
    components then decay with ``|dz|`` instead of growing exponentially.
    """
    nx, ny = E.shape[-3], E.shape[-2]
    k = (2 * jnp.pi * jnp.asarray(n) / wl)[..., None, None]
    kz = jnp.sqrt(k**2 - transverse_k2(nx, ny, dx, dy, k_parallel) + 0j)
    dz = jnp.asarray(dz)[..., None, None]
    K = jnp.exp(1j * jnp.real(kz) * dz - jnp.abs(jnp.imag(kz) * dz))
    return _ifft2(_fft2(E) * K[..., None])


def lowpass(E, na, dx, dy, wl, k_parallel=None):
    """Keep only plane-wave components with ``sqrt(kx^2 + ky^2) <= k0 NA`` (objective aperture;
    with a Bloch offset the absolute transverse wave vector counts)."""
    nx, ny = E.shape[-3], E.shape[-2]
    mask = transverse_k2(nx, ny, dx, dy, k_parallel) <= (2 * jnp.pi * na / wl) ** 2
    return _ifft2(_fft2(E) * mask[..., None])
