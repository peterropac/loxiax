"""Polarised-microscopy colour image of an escaped-radial nematic texture.

The director field has the component axis first, ``(3, nx, ny, nz)``. Every pixel is
treated as an independent column (Jones calculus: no diffraction).
"""

import jax
import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()

nx = ny = 160
nz = 8
size, thickness = 60.0, 8.0  # um
x = jnp.linspace(-size / 2, size / 2, nx)
X, Y = jnp.meshgrid(x, x, indexing="ij")
R = jnp.hypot(X, Y)

# Escaped radial +1 defect: radial in-plane azimuth, tilt rising to vertical at the core
azimuth = jnp.arctan2(Y, X)
tilt = jnp.pi / 2 * jnp.exp(-(R / 12.0) ** 2)
n = jnp.stack([jnp.cos(tilt) * jnp.cos(azimuth), jnp.cos(tilt) * jnp.sin(azimuth), jnp.sin(tilt)])
director = jnp.broadcast_to(n[..., None], (3, nx, ny, nz))  # uniform along z

material = lx.Uniaxial(no=lx.Cauchy(1.52, 0.005), ne=lx.Cauchy(1.70, 0.012))
layer = lx.LCLayer.from_director(director, thickness, material)
wl = jnp.linspace(0.40, 0.70, 31)
prop = lx.Propagator(chunk=8)  # 8 wavelengths at a time keeps memory bounded


@jax.jit
def micrograph(layer, analyzer):
    s = lx.between_polarizers(layer, 0.0, analyzer)
    T = prop(s, wl, lx.fields.horizontal()).intensity  # (wl, nx, ny)
    return lx.color.spectrum_to_srgb(T, wl)  # (nx, ny, 3)


crossed = micrograph(layer, jnp.pi / 2)
print("image:", crossed.shape, "mean RGB:", crossed.mean(axis=(0, 1)).round(3))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(jnp.swapaxes(crossed, 0, 1), origin="lower", extent=(x[0], x[-1]) * 2)
    axes[0].set_title("crossed polarisers")
    axes[1].imshow(jnp.swapaxes(micrograph(layer, jnp.pi / 4), 0, 1), origin="lower",
                   extent=(x[0], x[-1]) * 2)
    axes[1].set_title("analyser at 45 deg")
    for ax in axes:
        ax.set_xlabel("x (um)")
    fig.tight_layout()
    fig.savefig("pom_escaped_radial.png", dpi=130)
    print("saved pom_escaped_radial.png")
except ImportError:
    pass
