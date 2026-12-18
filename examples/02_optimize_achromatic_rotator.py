"""Inverse design: choose the azimuths of N identical half-wave plates (designed for 550 nm)
so the stack rotates horizontal polarisation by 90 deg over the whole 420-680 nm band.

Uses plain Adam written with jax.numpy so the example has no extra dependencies.
"""

import jax
import jax.numpy as jnp

import loxiax as lx

lx.enable_x64()

wl = jnp.linspace(0.42, 0.68, 60)
prop = lx.Propagator()
n_plates = 5


def transmission(angles):
    s = lx.crossed_polarizers(lx.RetarderStack(angles, retardance=jnp.pi, wl0=0.55))
    return prop(s, wl, lx.fields.horizontal()).intensity


@jax.jit
def loss(angles):
    return jnp.mean((1.0 - transmission(angles)) ** 2)


def adam(f, x, steps=400, lr=0.02, b1=0.9, b2=0.999, eps=1e-8):
    grad = jax.jit(jax.value_and_grad(f))
    m = v = jnp.zeros_like(x)
    for t in range(1, steps + 1):
        val, g = grad(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        x = x - lr * (m / (1 - b1**t)) / (jnp.sqrt(v / (1 - b2**t)) + eps)
        if t % 100 == 0:
            print(f"step {t:4d}  loss {val:.3e}")
    return x


# Start from small azimuths plus noise
x0 = jnp.full(n_plates, jnp.pi / 4 / n_plates) + 0.05 * jax.random.normal(
    jax.random.key(0), (n_plates,))
print(f"initial mean transmission: {jnp.mean(transmission(x0)):.4f}, "
      f"min {jnp.min(transmission(x0)):.4f}")
x = adam(loss, x0)
T = transmission(x)
print(f"optimised mean transmission: {jnp.mean(T):.4f}, min {jnp.min(T):.4f}")
print("plate azimuths (deg):", jnp.rad2deg(x).round(2))

single = lx.Propagator()(lx.crossed_polarizers(lx.HalfWavePlate(jnp.pi / 4, wl0=0.55)), wl,
                         lx.fields.horizontal()).intensity
print(f"single HWP for comparison: mean {jnp.mean(single):.4f}, min {jnp.min(single):.4f}")
