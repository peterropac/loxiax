"""Full-precision matrix products and the GPU-aware auto rules.

On NVIDIA GPUs (Ampere and newer) JAX computes float32 matrix products in TF32 by default,
keeping only ~3 significant digits; GPU float32 runs then failed tests that pass on CPU.
loxiax requests ``precision=HIGHEST`` everywhere. These
tests check the lowered programs on any backend: every ``dot_general`` must be HIGHEST.
"""

import re

import jax
import jax.numpy as jnp
import pytest

import loxiax as lx
from loxiax.core import analysis, berreman, color
from loxiax.core import fields as F
from loxiax.core import matrices as m
from loxiax.propagator import choose_jones_solver

MAT = lx.Uniaxial(1.5, 1.7)


def dot_precisions(fn, *args):
    text = jax.jit(fn).lower(*args).as_text()
    dots = re.findall(r"stablehlo\.dot(?:_general)?\b.*", text)
    return dots, [d for d in dots if "HIGHEST" not in d]


def assert_full_precision(fn, *args):
    dots, low = dot_precisions(fn, *args)
    assert not low, f"{len(low)} of {len(dots)} matrix products not at HIGHEST:\n" + \
        "\n".join(d[:160] for d in low[:5])


J = m.linear_retarder(0.7, 0.3)
E = F.linear(0.2)


@pytest.mark.parametrize("fn,args", [
    (F.to_circular, (E,)),
    (F.from_circular, (jnp.array([1.0, 0.5]),)),
    (F.matrix_to_circular, (J,)),
    (F.matrix_from_circular, (J,)),
    (lambda r: F.coherency_to_basis(r, F.circular_basis()), (F.coherency(E),)),
    (lambda r: F.propagate_coherency(J, r), (F.coherency(E),)),
    (analysis.mueller_from_jones, (J,)),
    (analysis.stokes_from_coherency, (F.coherency(E),)),
    (lambda j: analysis.transmission(j, E), (J,)),
    (lambda x: color.xyz_to_srgb(x), (jnp.ones((4, 3)),)),
    (lambda x: color.xyz_to_rgb(x, "Display P3"), (jnp.ones((4, 3)),)),
    (lambda x: color.chromatic_adaptation(x, jnp.array([1.1, 1.0, 0.4])), (jnp.ones((4, 3)),)),
    (lambda e: berreman.slice_transfer(e, 0.3, 0.55, 0.2), (2.25 * jnp.eye(3),)),
    (lambda e: berreman.solve_stack(berreman.slice_transfer(e, 0.3, 0.55), 1.0, 1.5),
     (2.25 * jnp.eye(3),)),
])
def test_core_functions_use_full_precision(fn, args):
    assert_full_precision(fn, *args)


def grid_layer():
    tilt = jnp.full((6, 8, 8), 0.3)
    return lx.LCLayer(2.0, MAT, tilt, jnp.linspace(0, 1, 6)[:, None, None] * jnp.ones((6, 8, 8)))


@pytest.mark.parametrize("solver", [
    "scan", "tree", "associative",
    lx.Berreman(n_in=1.6, n_out=1.6, product="scan"),
    lx.Berreman(n_in=1.6, n_out=1.6, product="tree"),
    lx.DTMM(dx=0.5), lx.BPM(dx=0.5), lx.RayTracer(dx=0.5),
])
def test_every_solver_uses_full_precision(solver):
    if isinstance(solver, str):
        s = lx.crossed_polarizers(lx.Rotated(lx.TwistedNematic(3.0, MAT, method="slices",
                                                               slices=8), 0.2))
    elif isinstance(solver, lx.Berreman):
        s = lx.Structure([lx.CLC(1.0, 0.35, MAT, slices=8)])
    else:
        s = lx.crossed_polarizers(grid_layer())
    prop = lx.Propagator(solver=solver)

    def run(s):
        r = prop(s, jnp.array([0.5, 0.6]), F.horizontal())
        return r.E_out

    assert_full_precision(run, s)


@pytest.mark.parametrize("solver", [lx.DTMM(dx=0.5), lx.BPM(dx=0.5)])
def test_microscope_uses_full_precision(solver):
    mic = lx.Microscope(solver, condenser_na=0.2, condenser_rings=1, objective_na=0.5,
                        compensator=lx.Waveplate(55.0, 0.01, 0.7))
    assert_full_precision(lambda s: mic(s, jnp.array([0.5, 0.6])).intensity, grid_layer())


def test_user_layers_are_covered_inside_propagation():
    def fn(wl, theta):  # a user-written element using plain `@`
        R = m.rotation(theta)
        return R.T @ m.linear_retarder(1.0, 0.0) @ R

    layer = lx.GenericLayer(fn, (0.3,))
    assert_full_precision(lambda l: lx.Propagator(solver="scan")(l, 0.55).J, layer)


def test_auto_rule_on_accelerators():
    big = dict(memory_limit=2e9, nbytes=1e6, has_field=True, inside=False)
    # long single columns (8192 slices x 64 wavelengths): log-depth product
    assert choose_jones_solver(accelerator=True, n_slices=8192, per_step=64, **big) \
        == lx.JonesTree()
    assert choose_jones_solver(accelerator=True, n_slices=8192, per_step=64,
                               **{**big, "inside": True}) == lx.JonesAssociative()
    # large textures (128 x 128 pixels x 8 wavelengths): the scan is already fast
    assert choose_jones_solver(accelerator=True, n_slices=100, per_step=128 * 128 * 8,
                               **big) == lx.JonesScan(mode="field")
    # too little memory, or very short stacks: scan
    assert choose_jones_solver(accelerator=True, n_slices=8192, per_step=64,
                               **{**big, "nbytes": 3e9}) == lx.JonesScan(mode="field")
    assert choose_jones_solver(accelerator=True, n_slices=8, per_step=64, **big) \
        == lx.JonesScan(mode="field")
    # CPU: always the scans
    assert choose_jones_solver(accelerator=False, n_slices=8192, per_step=64,
                               **{**big, "has_field": False}) == lx.JonesScan()


def test_berreman_auto_product_matches_explicit_choices():
    s = lx.Structure([lx.CLC(1.5, 0.35, MAT, slices=80)])
    wl = jnp.array([0.5, 0.55])
    auto = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6))(s, wl, F.right_circular())
    tree = lx.Propagator(lx.Berreman(n_in=1.6, n_out=1.6, product="tree"))(
        s, wl, F.right_circular())
    import numpy as np
    np.testing.assert_allclose(np.asarray(auto.reflectance), np.asarray(tree.reflectance),
                               atol=1e-6)
