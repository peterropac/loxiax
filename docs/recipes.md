# Recipes

Copy-paste solutions to common tasks. Every block on this page is run as a doctest
(`pytest docs/recipes.md`), so the outputs shown are real. Lengths are in micrometres and
angles in radians; `lx.nm` and `lx.deg` convert.

## Transmission spectrum of a plate between crossed polarisers

```pycon
>>> import jax, jax.numpy as jnp
>>> import loxiax as lx
>>> wl = jnp.linspace(400, 700, 4) * lx.nm                  # micrometres
>>> plate = lx.Waveplate(thickness=10.0, dn=0.009, angle=45 * lx.deg)
>>> T = lx.propagate(lx.crossed_polarizers(plate), wl, lx.fields.horizontal()).intensity
>>> print(T.shape, [round(float(t), 3) for t in T])
(4,) [0.422, 0.287, 0.206, 0.154]

```

## Full Jones and Mueller matrices (no input field)

```pycon
>>> res = lx.propagate(lx.QuarterWavePlate(45 * lx.deg), 0.55, solver="scan")
>>> print(res.J.shape, res.mueller.shape)
(2, 2) (4, 4)
>>> print((jnp.round(res.mueller, 3)[3] + 0.0).tolist())
[0.0, 1.0, 0.0, 0.0]

```

## Stokes parameters and handedness

```pycon
>>> E = lx.core.quarter_wave_plate(45 * lx.deg) @ lx.fields.horizontal()
>>> S = lx.analysis.stokes(E)
>>> print([round(float(s), 3) + 0.0 for s in S], round(float(lx.analysis.ellipticity(S) / lx.deg), 1))
[1.0, 0.0, 0.0, 1.0] 45.0

```

## Sweep a parameter (array parameters are batch axes)

```pycon
>>> angles = jnp.linspace(0, 45, 4) * lx.deg
>>> T = lx.propagate(lx.crossed_polarizers(lx.HalfWavePlate(angles)), 0.55,
...                  lx.fields.horizontal()).intensity
>>> print([round(float(t), 3) for t in T])                  # sin^2(4 theta)
[0.0, 0.25, 0.75, 1.0]

```

## Twisted nematic cell with dispersive indices

```pycon
>>> e7 = lx.Uniaxial(no=lx.Cauchy(1.50, 0.004), ne=lx.Cauchy(1.69, 0.010))
>>> tn = lx.TwistedNematic(thickness=5.0, material=e7, twist_angle=90 * lx.deg)
>>> T = lx.propagate(lx.parallel_polarizers(tn), jnp.array([0.45, 0.55, 0.65]),
...                  lx.fields.horizontal()).intensity
>>> print([round(float(t), 3) for t in T])                  # parallel polarisers: nearly dark
[0.04, 0.0, 0.073]

```

## Optimise a design with gradients

```pycon
>>> wl = jnp.linspace(0.45, 0.65, 16)
>>> def loss(angles):
...     s = lx.crossed_polarizers(lx.RetarderStack(angles, jnp.pi, wl0=0.55))
...     return -jnp.mean(lx.propagate(s, wl, lx.fields.horizontal()).intensity)
...
>>> angles = jnp.array([0.1, 0.5, 0.9])
>>> grad = jax.jit(jax.grad(loss))
>>> print(round(float(-loss(angles)), 1))                     # mean transmission before
0.7
>>> for _ in range(200):
...     angles = angles - 0.1 * grad(angles)
...
>>> print(round(float(-loss(angles)), 1))                     # and after
0.9

```

## Freeze some parameters (train only the plates)

```pycon
>>> s = lx.Polarizer(0.0) >> lx.RetarderStack(jnp.array([0.2, 0.7]), jnp.pi) >> lx.Polarizer(1.0)
>>> mask = jax.tree_util.tree_map(lambda _: False, s)
>>> mask = lx.Structure([mask[0], lx.replace(mask[1], angles=True, retardance=False), mask[2]])
>>> trainable, frozen = lx.partition(s, mask)
>>> g = jax.grad(lambda t: lx.propagate(lx.combine(t, frozen), 0.55,
...                                     lx.fields.horizontal()).intensity)(trainable)
>>> print(g[1].angles.shape, g[0].angle is None)
(2,) True

```

## Bounded parameters by reparameterisation

```pycon
>>> def plate(raw_thickness, raw_angle):
...     thickness = jax.nn.softplus(raw_thickness)          # > 0
...     angle = jnp.pi / 2 * jax.nn.sigmoid(raw_angle)       # in (0, pi/2)
...     return lx.Waveplate(thickness, 0.01, angle)
...
>>> print(round(float(plate(1.0, 0.0).angle / lx.deg), 1))
45.0

```

## Polarised micrograph of a director field (DTMM)

```pycon
>>> x = jnp.linspace(0, 2 * jnp.pi, 16, endpoint=False)
>>> X, Y, Z = jnp.meshgrid(x, x, jnp.linspace(0, 1, 8), indexing="ij")
>>> director = jnp.stack([jnp.cos(X), jnp.sin(X), 0.2 * jnp.ones_like(X)])  # (3, nx, ny, nz)
>>> layer = lx.LCLayer.from_director(director, thickness=3.0, material=e7)
>>> E = lx.propagate(lx.crossed_polarizers(layer), 0.55, lx.fields.horizontal(),
...                  solver=lx.DTMM(dx=0.2)).E_out
>>> print(E.shape, lx.analysis.intensity(E).shape)
(16, 16, 2) (16, 16)

```

## Microscope image with Köhler illumination and colour

```pycon
>>> mic = lx.Microscope(lx.DTMM(dx=0.2), condenser_na=0.2, condenser_rings=1,
...                     objective_na=0.4, focus=-1.5)    # crossed polarisers by default
>>> wl = jnp.linspace(0.40, 0.70, 4)
>>> img = mic(layer, wl)
>>> print(img.intensity.shape, img.rgb().shape, mic.n_directions)
(4, 16, 16) (16, 16, 3) 7

```

## Bragg reflection of a cholesteric (Berreman)

```pycon
>>> clc = lx.CLC(thickness=10.0, pitch=0.35, material=lx.Uniaxial(1.5, 1.7),
...              slices=600)                                 # <= 22.5 deg of twist per slice
>>> r = lx.propagate(clc, 0.56, lx.fields.right_circular(), solver=lx.Berreman(n_in=1.6, n_out=1.6))
>>> print(round(float(r.reflectance), 2), round(float(r.reflectance + r.intensity), 3))  # R, R + T
1.0 1.0

```

## Sweep a stage angle over a texture

```pycon
>>> stage = jnp.array([0.0, 22.5, 45.0]) * lx.deg
>>> res = lx.propagate(lx.crossed_polarizers(layer.rotated(stage[:, None, None])), 0.55)
>>> print(res.J.shape)                                       # (angles, nx, ny, 2, 2)
(3, 16, 16, 2, 2)

```

## Check a structure before solving

```pycon
>>> print(lx.crossed_polarizers(layer).describe())
#  layer      slices  batch     dielectric
0  Polarizer  1       ()        no
1  LCLayer    8       (16, 16)  yes
2  Polarizer  1       ()        no
total slices: 10

```
