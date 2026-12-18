"""Twisted nematic and cholesteric layers; polarisation evolution inside a cell."""

import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()
wl = jnp.linspace(0.40, 0.70, 7)

# Twisted nematic between crossed polarisers: exact (Gooch-Tarry) vs 500 slices
nematic = lx.Uniaxial(no=1.50, ne=1.60)
tn = lx.TwistedNematic(thickness=5.0, material=nematic, twist_angle=jnp.pi / 2)
tn_sliced = lx.TwistedNematic(5.0, nematic, jnp.pi / 2, method="slices", slices=500)
T_exact = lx.Propagator()(lx.crossed_polarizers(tn), wl, lx.fields.horizontal()).intensity
T_slice = lx.Propagator()(lx.crossed_polarizers(tn_sliced), wl, lx.fields.horizontal()).intensity
print("TN crossed pol., exact :", T_exact.round(4))
print("TN crossed pol., sliced:", T_slice.round(4))

# Dispersive nematic (Cauchy) with a tilt profile: field after every slice
dispersive = lx.Uniaxial(no=lx.Cauchy(1.50, 0.004), ne=lx.Cauchy(1.62, 0.010))
cell = lx.LCLayer.from_profile(
    thickness=5.0, material=dispersive,
    tilt_fn=lambda z: 0.6 * jnp.sin(jnp.pi * z / 5.0),
    twist_fn=lambda z: jnp.pi / 2 * z / 5.0, n_slices=200)
res = lx.Propagator(inside=True)(cell, 0.55, lx.fields.horizontal())
S = lx.analysis.stokes(res.inside_fields())
print("\nPoincare coordinates at 0, 1/4, 1/2, 3/4, 1 of the cell:")
print(lx.analysis.poincare(S)[::50].round(3), lx.analysis.poincare(S)[-1].round(3))

# Cholesteric: optical rotation / ellipticity of transmitted light (no Bragg band in Jones)
clc = lx.CLC(thickness=10.0, pitch=2.0, material=nematic, handedness=+1)
E = lx.Propagator()(clc, wl, lx.fields.horizontal()).E_out
S = lx.analysis.stokes(E)
print("\nCLC output azimuth (deg):", jnp.rad2deg(lx.analysis.azimuth(S)).round(1))
print("CLC output ellipticity (deg):", jnp.rad2deg(lx.analysis.ellipticity(S)).round(1))

try:
    import matplotlib

    matplotlib.use("Agg")
    from loxiax.plotting import plot_poincare

    ax = plot_poincare(S)
    ax.figure.savefig("lc_poincare.png", dpi=120)
    print("\nsaved lc_poincare.png")
except ImportError:
    pass
