"""Polarised optical micrographs of a nematic texture with four +-1/2 disclinations.

A planar cell (3 um, E7-like dispersion) whose in-plane director winds around two +1/2
and two -1/2 defects. ``lx.Microscope`` with DTMM gives the images a polarising
microscope would show: crossed polarisers, the same with a first-order red plate, and a
defocused view; Köhler illumination with a condenser NA of 0.2 and an NA 0.4 objective.
"""

import time

import jax
import jax.numpy as jnp

import loxiax as lx

n, dx = 128, 0.25  # 32 um field of view
x = (jnp.arange(n) - n / 2 + 0.5) * dx
X, Y = jnp.meshgrid(x, x, indexing="ij")

# in-plane director: sum of the defects' winding angles (total charge 0, nearly periodic)
defects = [(-7.0, -6.0, 0.5), (7.0, -6.0, -0.5), (-7.0, 6.0, -0.5), (7.0, 6.0, 0.5)]
azimuth = 0.3 + sum(s * jnp.arctan2(Y - y0, X - x0) for x0, y0, s in defects)
# the director escapes along z within ~1 um of each core (no singularity)
core = sum(jnp.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / 1.0) for x0, y0, _ in defects)
tilt = jnp.pi / 2 * jnp.clip(core, 0.0, 1.0)

nz = 8
material = lx.Uniaxial(no=lx.Cauchy(1.5, 0.0058), ne=lx.Cauchy(1.68, 0.0124))
cell = lx.LCLayer(3.0, material, jnp.broadcast_to(tilt, (nz, n, n)),
                  jnp.broadcast_to(azimuth, (nz, n, n)))
wl = jnp.linspace(0.40, 0.70, 31)
lamp = lx.color.blackbody(wl, 3200.0)  # halogen lamp, white-balanced in rgb()

base = dict(solver=lx.DTMM(dx=dx), condenser_na=0.2, condenser_rings=1, objective_na=0.4,
            focus=-1.5)  # focus in the middle of the cell
views = {
    "crossed polarisers": lx.Microscope(**base),
    "+ first-order red plate": lx.Microscope(
        **base, compensator=lx.Waveplate(55.0, 0.01, 45 * lx.deg)),
    "defocused by 10 um": lx.Microscope(**{**base, "focus": 8.5}),
}
images = {}
for title, mic in views.items():
    t = time.perf_counter()
    images[title] = jax.block_until_ready(mic(cell, wl).rgb(illuminant=lamp))
    print(f"{title}: {time.perf_counter() - t:.1f} s ({mic.n_directions} directions x "
          f"{wl.size} wavelengths)")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4.2))
    extent = (float(x[0]), float(x[-1])) * 2
    for ax, (title, rgb) in zip(axes, images.items(), strict=True):
        ax.imshow(jnp.swapaxes(rgb, 0, 1), origin="lower", extent=extent)
        ax.set_title(title)
        ax.set_xlabel("x (um)")
    axes[0].set_ylabel("y (um)")
    fig.tight_layout()
    fig.savefig("microscope_disclinations.png", dpi=130)
    print("saved microscope_disclinations.png")
except ImportError:
    pass
