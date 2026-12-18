"""All field solvers on one texture: what each method keeps and drops.

A nematic layer whose tilt varies periodically along x. Extraordinary light (polarised
along x, the director's azimuth) sees an index that varies with x, so it is focused, and it
also walks off because the director is tilted. The four solvers differ:

* Jones      - every pixel is an isolated column: no focusing, no walk-off
* DTMM       - diffraction through an isotropic mean medium: focusing, no walk-off
* BPM        - local anisotropic diffraction: focusing and walk-off (paraxial)
* RayTracer  - geometric optics: bending and walk-off, no diffraction

BPM and the ray tracer agree to about 1-2 % here, because the texture (64 um) is much
larger than the wavelength. DTMM misplaces the focus because it has no walk-off.
"""

import time

import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()

material = lx.Uniaxial(no=1.5, ne=1.7)
nx, ny, dx, nz, thickness = 128, 2, 0.5, 40, 30.0
x = jnp.arange(nx) * dx
tilt = 0.3 * (1 - jnp.cos(2 * jnp.pi * x / (nx * dx)))
layer = lx.LCLayer(thickness, material, jnp.broadcast_to(tilt[None, :, None], (nz, nx, ny)),
                   jnp.zeros((nz, nx, ny)))
wl, E_in = 0.55, lx.fields.horizontal()

profiles = {}
for name, solver in [("Jones", None), ("DTMM", lx.DTMM(dx=dx)), ("BPM", lx.BPM(dx=dx)),
                     ("RayTracer", lx.RayTracer(dx=dx))]:
    prop = lx.Propagator() if solver is None else lx.Propagator(solver)
    prop(layer, wl, E_in)  # compile
    t = time.perf_counter()
    E_out = prop(layer, wl, E_in).E_out.block_until_ready()  # JAX runs asynchronously
    dt = time.perf_counter() - t
    I = lx.analysis.intensity(E_out)[:, 0]
    profiles[name] = I
    print(f"{name:10s} peak {I.max():.3f} at x = {x[jnp.argmax(I)]:5.1f} um   "
          f"power {I.mean():.4f}   {dt * 1e3:7.1f} ms")

print(f"max |rays - BPM| = {jnp.abs(profiles['RayTracer'] - profiles['BPM']).max():.3f}")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, I in profiles.items():
        ax.plot(x, I, label=name)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("transmitted intensity")
    ax.legend()
    fig.tight_layout()
    fig.savefig("solver_comparison.png", dpi=130)
    print("saved solver_comparison.png")
except ImportError:
    pass
