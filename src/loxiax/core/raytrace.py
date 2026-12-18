"""Hamiltonian ray tracing in inhomogeneous uniaxial media (geometric optics).

A ray carries a position ``r`` and wavevector ``k`` on the dispersion surface ``H(r, k) = 0``:

* ordinary:      ``H_o = k.k / n_o^2 - k0^2``
* extraordinary: ``H_e = k^T eps(r) k / (n_o^2 n_e^2) - k0^2``

(``eps = n_o^2 I + (n_e^2 - n_o^2) n n^T``, so ``H_e`` needs no director sign and works with
the interpolated tensor directly.) With ``z`` as the evolution variable,

    dr/dz = (dH/dk) / (dH/dk_z),   dk/dz = -(dH/dr) / (dH/dk_z),   dphi/dz = k . dr/dz.

Both gradients come from ``jax.grad`` of ``H``; nothing is differentiated by hand. Rays use
RK4 with ``k_z`` projected back onto the dispersion surface after each step. Every ray takes
the same number of steps, so ``vmap`` over rays and ``lax.scan`` over steps keep a GPU fully
busy with no data-dependent control flow.

The tensor field is sampled at slice centres ``z_i = (i + 1/2) dz`` on a periodic pixel grid
``x_j = j dx``, ``y_l = l dy`` and interpolated smoothly (:func:`interpolate`). Lengths in um.

References
----------
Hamiltonian ray tracing in uniaxial media follows G. Poy and S. Žumer, Soft Matter 15, 3659
(2019), doi:10.1039/C8SM02448K (as used in nemaktis); amplitudes here come from ray-tube
Jacobians. Interpolation: E. Catmull and R. Rom (1974).
Full list: ``docs/references.md``.
"""

import jax
import jax.numpy as jnp

from ._numerics import dot, full_precision, tensordot

__all__ = [
    "trilinear",
    "interpolate",
    "hamiltonian",
    "launch_kz",
    "principal_axis",
    "follow_axis",
    "mode_vector",
    "integrate",
    "trace",
    "deposit",
]


def trilinear(grid, dz, dx, dy, r):
    """Interpolate ``grid`` ``(nz, nx, ny, ...)`` at ``r = (x, y, z)``.

    Periodic in x and y, clamped in z (constant within the first and last half slice).
    """
    nz, nx, ny = grid.shape[:3]
    fx, fy = r[0] / dx, r[1] / dy
    fz = jnp.clip(r[2] / dz - 0.5, 0.0, nz - 1.0)
    x0, y0, z0 = jnp.floor(fx), jnp.floor(fy), jnp.floor(fz)
    tx, ty, tz = fx - x0, fy - y0, fz - z0
    i0, j0 = x0.astype(int) % nx, y0.astype(int) % ny
    i1, j1 = (i0 + 1) % nx, (j0 + 1) % ny
    k0 = jnp.clip(z0.astype(int), 0, nz - 1)
    k1 = jnp.clip(k0 + 1, 0, nz - 1)

    def plane(k):
        return ((1 - tx) * (1 - ty) * grid[k, i0, j0] + tx * (1 - ty) * grid[k, i1, j0]
                + (1 - tx) * ty * grid[k, i0, j1] + tx * ty * grid[k, i1, j1])

    return (1 - tz) * plane(k0) + tz * plane(k1)


def _catmull_rom_weights(t):
    t2, t3 = t * t, t * t * t
    return jnp.stack([(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2,
                      (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2])


def interpolate(grid, dz, dx, dy, r):
    """Smooth (C1) interpolation of ``grid`` ``(nz, nx, ny, ...)`` at ``r = (x, y, z)``.

    Catmull-Rom cubics in x and y (periodic), linear in z (clamped). Rays need continuous
    first derivatives of the medium for their paths and second derivatives for ray-tube
    amplitudes, which trilinear interpolation does not provide.
    """
    nz, nx, ny = grid.shape[:3]
    fx, fy = r[0] / dx, r[1] / dy
    fz = jnp.clip(r[2] / dz - 0.5, 0.0, nz - 1.0)
    x0, y0, z0 = jnp.floor(fx), jnp.floor(fy), jnp.floor(fz)
    wx, wy = _catmull_rom_weights(fx - x0), _catmull_rom_weights(fy - y0)
    tz = fz - z0
    ii = (x0.astype(int) + jnp.arange(-1, 3)) % nx
    jj = (y0.astype(int) + jnp.arange(-1, 3)) % ny
    k0 = jnp.clip(z0.astype(int), 0, nz - 1)
    k1 = jnp.clip(k0 + 1, 0, nz - 1)

    def plane(k):
        patch = grid[k, ii[:, None], jj[None, :]]  # (4, 4, ...): gather only the patch
        return tensordot(wx, tensordot(wy, patch, axes=(0, 1)), axes=(0, 0))

    return (1 - tz) * plane(k0) + tz * plane(k1)


def hamiltonian(k, eps, no, ne, k0, mode):
    """Dispersion function ``H(k)`` for the ordinary (``"o"``) or extraordinary (``"e"``) wave."""
    if mode == "o":
        return dot(k, k) / no**2 - k0**2
    return dot(dot(k, eps), k) / (no**2 * ne**2) - k0**2


def launch_kz(eps, no, ne, k0, mode, kx=0.0, ky=0.0):
    """Forward ``k_z`` on the dispersion surface for given transverse ``kx, ky``."""
    if mode == "o":
        return jnp.sqrt(k0**2 * no**2 - kx**2 - ky**2)
    # k^T eps k = k0^2 no^2 ne^2 is quadratic in kz: a kz^2 + b kz + c = 0
    a = eps[2, 2]
    b = 2 * (eps[0, 2] * kx + eps[1, 2] * ky)
    c = eps[0, 0] * kx**2 + 2 * eps[0, 1] * kx * ky + eps[1, 1] * ky**2 - k0**2 * no**2 * ne**2
    return (-b + jnp.sqrt(b * b - 4 * a * c)) / (2 * a)


def principal_axis(eps, no):
    """Director (sign arbitrary) as the principal axis of ``eps - no^2 I``."""
    w, v = jnp.linalg.eigh(eps - no**2 * jnp.eye(3))
    return v[:, jnp.argmax(jnp.abs(w))]


def follow_axis(eps, no, n_prev):
    """Update a carried director with one power-iteration step (keeps its sign continuous).

    ``eps - no^2 I = (ne^2 - no^2) n n^T`` is rank one for a uniaxial medium, so a single
    step converges; in isotropic regions the previous director is kept.
    """
    v = dot(eps - no**2 * jnp.eye(3), n_prev)
    norm = jnp.linalg.norm(v)
    ok = norm > 1e-9
    return jnp.where(ok, v / jnp.where(ok, norm, 1.0), n_prev)


def mode_vector(k, n, eps, mode, fallback):
    """Unit polarisation (E-field) vector of a mode for wavevector ``k`` and director ``n``.

    ``o``: ``k x n``; ``e``: ``eps^-1 (k x (k x n))``. Continuous in ``k`` and ``n``, so a
    continuously carried director gives continuously signed vectors. Where the mode is
    degenerate (``k`` along the director) ``fallback`` is returned.
    """
    if mode == "o":
        v = jnp.cross(k, n)
    else:
        with full_precision():
            v = jnp.linalg.solve(eps, jnp.cross(k, jnp.cross(k, n)))
    norm = jnp.linalg.norm(v)
    ok = norm > 1e-6 * dot(k, k)
    return jnp.where(ok, v / jnp.where(ok, norm, 1.0), fallback)


def _rk4_step(H, r, k, phi, h):
    # one reverse pass gives both gradients (the medium is interpolated once per stage)
    grad_rk = jax.grad(H, argnums=(0, 1))

    def rhs(r, k):
        gr, hk = grad_rk(r, k)
        drdz = hk / hk[2]
        return drdz, -gr / hk[2], dot(k, drdz)

    d1 = rhs(r, k)
    d2 = rhs(r + h / 2 * d1[0], k + h / 2 * d1[1])
    d3 = rhs(r + h / 2 * d2[0], k + h / 2 * d2[1])
    d4 = rhs(r + h * d3[0], k + h * d3[1])
    r = r + h / 6 * (d1[0] + 2 * d2[0] + 2 * d3[0] + d4[0])
    k = k + h / 6 * (d1[1] + 2 * d2[1] + 2 * d3[1] + d4[1])
    phi = phi + h / 6 * (d1[2] + 2 * d2[2] + 2 * d3[2] + d4[2])
    # one Newton step on k_z keeps the ray on H = 0 (removes integration drift)
    Hv, gk = jax.value_and_grad(H, argnums=1)(r, k)
    k = k.at[2].add(-Hv / gk[2])
    return r, k, phi


def integrate(H, r0, k_init, z_end, n_steps):
    """Integrate a ray of any Hamiltonian ``H(r, k)`` from ``r0`` (at ``z = r0[2]``) to
    ``z_end``; returns ``(r, k, phase)``."""
    h = (z_end - r0[2]) / n_steps

    def step(state, _):
        return _rk4_step(H, *state, h), None

    (r, k, phi), _ = jax.lax.scan(step, (r0, k_init, jnp.zeros(())), None, length=n_steps)
    return r, k, phi


def trace(x0, y0, eps_fn, no, ne, k0, mode, z_end, n_steps, n_start, e_start):
    """Trace one ray from ``(x0, y0, 0)`` at normal incidence to ``z = z_end``.

    ``eps_fn(r)`` returns the dielectric tensor at ``r``; ``n_start`` is the director at the
    entrance (its sign fixes the sign convention of the polarisation vectors) and
    ``e_start`` the entrance polarisation vector (used where the exit mode is degenerate).
    Returns ``(x, y, phase, e_vec, k)``: exit position, accumulated phase ``int k . dr``,
    exit polarisation vector and exit wavevector.
    """
    h = z_end / n_steps

    def H(r, k):
        return hamiltonian(k, eps_fn(r), no, ne, k0, mode)

    def step(state, _):
        r, k, phi, n = state
        r, k, phi = _rk4_step(H, r, k, phi, h)
        return (r, k, phi, follow_axis(eps_fn(r), no, n)), None

    r = jnp.array([x0, y0, 0.0])
    k = jnp.array([0.0, 0.0, launch_kz(eps_fn(r), no, ne, k0, mode)])
    (r, k, phi, n), _ = jax.lax.scan(step, (r, k, jnp.zeros(()), n_start), None,
                                     length=n_steps)
    e = mode_vector(k, n, eps_fn(r), mode, e_start)
    return r[0], r[1], phi, e, k


def deposit(x, y, values, nx, ny, dx, dy, kx=None, ky=None):
    """Coherently splat ray values onto the periodic pixel grid with bilinear weights.

    ``values`` ``(n_rays, c)``. If the rays' transverse wavevectors ``kx, ky`` are given,
    each ray is treated as a local plane wave and its phase is advanced to every pixel it
    touches (``exp(i k_perp . (r_pixel - r_ray))``), which avoids cancellation between
    rays whose phases differ across a pixel. Returns the weighted average per pixel
    ``(nx, ny, c)`` (zero where no ray lands) and the total weight per pixel.
    """
    fx, fy = x / dx, y / dy
    x0, y0 = jnp.floor(fx), jnp.floor(fy)
    tx, ty = fx - x0, fy - y0
    i0, j0 = x0.astype(int) % nx, y0.astype(int) % ny
    i1, j1 = (i0 + 1) % nx, (j0 + 1) % ny
    acc = jnp.zeros((nx * ny, values.shape[-1]), values.dtype)
    wsum = jnp.zeros((nx * ny,))
    corners = [(i0, j0, (1 - tx) * (1 - ty), -tx, -ty), (i1, j0, tx * (1 - ty), 1 - tx, -ty),
               (i0, j1, (1 - tx) * ty, -tx, 1 - ty), (i1, j1, tx * ty, 1 - tx, 1 - ty)]
    for ii, jj, w, ox, oy in corners:
        idx = ii * ny + jj
        v = values
        if kx is not None:
            v = v * jnp.exp(1j * (kx * ox * dx + ky * oy * dy))[:, None]
        acc = acc.at[idx].add(w[:, None] * v)
        wsum = wsum.at[idx].add(w)
    field = acc / jnp.where(wsum > 0, wsum, 1.0)[:, None]
    return field.reshape(nx, ny, -1), wsum.reshape(nx, ny)
