"""Berreman 4x4: the Bragg reflection band of a cholesteric layer, and oblique incidence.

Jones calculus cannot produce selective reflection; the Berreman solver can.
"""

import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()

material = lx.Uniaxial(no=1.50, ne=1.70)
pitch = 0.35  # um -> band from no*p = 525 nm to ne*p = 595 nm
clc = lx.CLC(thickness=10 * pitch, pitch=pitch, material=material, handedness=+1, slices=300)
wl = jnp.linspace(0.45, 0.70, 101)

solver = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6))
R_right = solver(clc, wl, lx.fields.right_circular()).reflectance
R_left = solver(clc, wl, lx.fields.left_circular()).reflectance
for w, rr, rl in zip(wl[::10], R_right[::10], R_left[::10], strict=True):
    print(f"{w * 1e3:5.0f} nm   R(right) {rr:.3f}   R(left) {rl:.3f}")

# Oblique incidence blue-shifts the band (angles as a batch axis)
angles = (0.0, 0.3, 0.6)
R = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6, angle=angles))(
    clc, wl, lx.fields.right_circular()).reflectance  # (wl, angle)
for i, a in enumerate(angles):
    print(f"angle {jnp.rad2deg(a):4.1f} deg: band centre ~ {wl[jnp.argmax(R[:, i])] * 1e3:.0f} nm")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from loxiax.plotting import plot_spectrum

    ax = plot_spectrum(wl, R_right, label="right-circular in")
    plot_spectrum(wl, R_left, ax=ax, label="left-circular in")
    ax.set_ylabel("reflectance")
    ax.set_title("Right-handed cholesteric, 10 pitches")
    plt.savefig("clc_bragg.png", dpi=120)
    print("saved clc_bragg.png")
except ImportError:
    pass
