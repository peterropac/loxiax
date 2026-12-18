"""Basics: elements, structures, propagation and analysis."""

import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()

# --- elements are plain Jones matrices ------------------------------------------------
print("QWP at 45 deg:\n", lx.core.quarter_wave_plate(jnp.pi / 4))
E = lx.core.quarter_wave_plate(jnp.pi / 4) @ lx.fields.horizontal()
# S3 = +1: right-circular (Wikipedia convention)
print("H through QWP(45) -> Stokes", lx.analysis.stokes(E))

# --- structures and spectra -------------------------------------------------------------
wl = jnp.linspace(0.40, 0.70, 7)  # micrometres
plate = lx.Waveplate(thickness=10.0, dn=0.009, angle=jnp.pi / 4)  # quartz-like plate
cell = lx.crossed_polarizers(plate)
res = lx.Propagator()(cell, wl, E_in=lx.fields.horizontal())
print("\nwavelength (nm):", (wl * 1e3).round())
print("transmission   :", res.intensity.round(3))

# --- parameter sweeps are just array parameters ------------------------------------------
angles = jnp.linspace(0, jnp.pi / 2, 5)
sweep = lx.crossed_polarizers(lx.HalfWavePlate(angle=angles))
T = lx.Propagator()(sweep, 0.55, lx.fields.horizontal()).intensity
print("\nHWP angle (deg):", jnp.rad2deg(angles).round(1))
print("transmission   :", T.round(3))  # sin^2(4 theta)

# --- rotate anything: here a whole structure, like turning a microscope stage ----------
stage = jnp.deg2rad(jnp.array([0.0, 22.5, 45.0]))
sample = lx.Waveplate(10.0, 0.009, 0.0)
T = lx.Propagator()(lx.crossed_polarizers(sample.rotated(stage)), 0.55,
                    lx.fields.horizontal()).intensity
print("\nstage angle (deg):", jnp.rad2deg(stage), "-> transmission", T.round(3))

# --- full matrix: any input, Mueller matrices ------------------------------------------
res = lx.Propagator(solver="scan")(lx.circular_polarizer_sheet(), 0.55)
print("\nCircular polariser sheet, Mueller matrix:\n", res.mueller.round(3))
