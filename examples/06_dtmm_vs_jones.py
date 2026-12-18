"""DTMM vs Jones on a fine texture: when diffraction matters.

A twisted nematic cell with a periodic in-plane modulation of the director. When the
modulation period approaches the cell thickness, light diffracts and the per-pixel Jones
picture (no diffraction) is no longer accurate. DTMM handles it; an objective aperture
(low-pass filter) then models what a microscope resolves.

At the finest period the difference exceeds 1: the modulated director acts as a grating of
weak lenses and focuses light, so local intensities above the input appear (total power is
still conserved). Jones calculus, which treats every pixel as an isolated column, cannot
show this.
"""

import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()

material = lx.Uniaxial(no=lx.Cauchy(1.52, 0.005), ne=lx.Cauchy(1.70, 0.012))
nx, ny, nz, dx = 128, 4, 40, 0.1  # 12.8 um wide strip, 0.1 um pixels
thickness = 4.0
x = jnp.arange(nx) * dx

for period in (12.8, 3.2, 1.6):
    azimuth = jnp.pi / 4 * jnp.sin(2 * jnp.pi * x / period)  # in-plane director modulation
    z = (jnp.arange(nz) + 0.5) / nz
    twist = azimuth[None, :, None] + jnp.pi / 2 * z[:, None, None]  # 90 deg twist on top
    layer = lx.LCLayer(thickness, material, jnp.zeros((nz, nx, ny)),
                       jnp.broadcast_to(twist, (nz, nx, ny)))
    cell = lx.crossed_polarizers(layer)

    wl = 0.55
    T_jones = lx.Propagator()(cell, wl, lx.fields.horizontal()).intensity[:, 0]
    E = lx.Propagator(lx.DTMM(dx=dx))(cell, wl, lx.fields.horizontal()).E_out
    T_dtmm = lx.analysis.intensity(E)[:, 0]
    imaged = lx.analysis.intensity(lx.diffraction.lowpass(E, 0.4, dx, dx, wl))[:, 0]
    print(f"period {period:4.1f} um: max |T_dtmm - T_jones| = "
          f"{jnp.abs(T_dtmm - T_jones).max():.3f}, contrast through NA 0.4 objective "
          f"{imaged.max() - imaged.min():.3f}")
