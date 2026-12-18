"""Solvers, the Propagator, shapes and the Layer/Structure machinery."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import loxiax as lx
from loxiax.core import fields as F
from loxiax.core import matrices as m

MAT = lx.Uniaxial(1.5, 1.62)
WL = jnp.linspace(0.45, 0.65, 5)


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def mixed_structure():
    angles = jnp.linspace(0.1, 1.3, 7)
    lcl = lx.LCLayer.from_profile(4.0, MAT, lambda z: 0.2 + 0 * z,
                                  lambda z: jnp.pi / 3 * z / 4.0, n_slices=33)
    spatial = lx.Retarder(retardance=jnp.linspace(0, jnp.pi, 4).reshape(2, 2), angle=0.3)
    return lx.Structure([
        lx.Polarizer(0.1),
        lx.RetarderStack(angles, jnp.pi, wl0=0.55),
        lcl,
        spatial,
        lx.TwistedNematic(3.0, lx.Uniaxial(1.5, 1.6), twist_angle=1.0),
        lx.Stacked(lx.Waveplate(1.0, 0.05, jnp.array([0.2, 0.4, 0.6])), per_slice=("angle",)),
        lx.Rotated(lx.TwistedNematic(2.0, MAT, method="slices", slices=10), 0.4),
        lx.Polarizer(1.4),
    ])


def test_solvers_agree():
    s = mixed_structure()
    ref = lx.Propagator(solver="scan")(s, WL).J
    assert ref.shape == (5, 2, 2, 2, 2)
    for solver in ["tree", "associative", lx.JonesScan(lazy=False), lx.JonesScan(remat=True)]:
        close(lx.Propagator(solver=solver)(s, WL).J, ref)
    close(lx.Propagator(solver="scan", jit=False)(s, WL).J, ref)
    close(lx.Propagator(solver="scan", chunk=2)(s, WL).J, ref)
    E = F.linear(0.1)
    vec = lx.Propagator(solver="scan_vector")(s, WL, E)
    assert vec.J is None
    close(vec.E_out, jnp.einsum("...ij,j->...i", ref, E))


def test_inside_recording():
    s = mixed_structure()
    E = F.linear(0.1)
    fields = lx.Propagator(inside=True)(s, WL, E)  # auto records fields on every backend
    assert fields.inside_kind == "field"
    assert fields.inside.shape == (5, s.n_slices, 2, 2, 2)
    close(fields.inside[:, -1], fields.E_out)
    mats = lx.Propagator(inside=True)(s, WL)  # auto records matrices without a field
    assert mats.inside_kind == "matrix"
    assert mats.inside.shape == (5, s.n_slices, 2, 2, 2, 2)
    close(mats.inside[:, -1], mats.J)
    close(mats.inside_fields(E), fields.inside)
    assoc = lx.Propagator(solver="associative", inside=True)(s, WL, E)
    close(assoc.inside_fields(), fields.inside)
    with pytest.raises(ValueError):
        lx.Propagator(solver="tree", inside=True)
    with pytest.raises(ValueError):
        mats.inside_fields()


def test_matrices_and_n_slices():
    s = mixed_structure()
    Ms = s.matrices(0.55)
    assert Ms.shape == (s.n_slices, 2, 2, 2, 2)
    assert s.n_slices == 1 + 7 + 33 + 1 + 1 + 3 + 10 + 1
    close(s.matrix(0.55), lx.Propagator()(s, 0.55).J)


def test_products_work_for_any_matrix_size():
    rng = np.random.default_rng(1)
    Ms = jnp.asarray(rng.normal(size=(9, 3, 4, 4)) + 1j * rng.normal(size=(9, 3, 4, 4)))
    ref = Ms[0]
    for M in Ms[1:]:
        ref = M @ ref
    close(lx.core.product_scan(Ms), ref, 1e-9)
    close(lx.core.product_tree(Ms), ref, 1e-9)
    close(lx.core.partial_products(Ms)[-1], ref, 1e-9)


def test_stacked_equals_list_of_layers():
    angles = jnp.array([0.1, 0.7, -0.3])
    rets = jnp.array([1.0, 2.0, 3.0])
    listed = lx.Structure([lx.Retarder(r, a) for r, a in zip(rets, angles, strict=True)])
    p = lx.Propagator()
    close(p(lx.RetarderStack(angles, rets), WL).J, p(listed, WL).J)
    close(p(lx.Stacked(lx.Retarder(rets, angles)), WL).J, p(listed, WL).J)
    shared = lx.Stacked(lx.Retarder(2.0, angles), per_slice=("angle",))
    listed2 = lx.Structure([lx.Retarder(2.0, a) for a in angles])
    close(p(shared, WL).J, p(listed2, WL).J)


def test_stacked_shared_spatial_map_and_validation():
    shared = jnp.ones(4) * 0.5  # same spatial map for every slice
    layer = lx.Stacked(lx.Retarder(shared, jnp.array([0.0, 0.3, 0.6])[:, None]),
                       per_slice=("angle",))
    assert layer.matrices(0.55).shape == (3, 4, 2, 2)
    with pytest.raises(ValueError):  # per-slice fields of different lengths
        lx.Stacked(lx.Retarder(jnp.ones(4), jnp.ones(3))).matrices(0.55)
    with pytest.raises(ValueError):  # scalar can't be per-slice
        lx.Stacked(lx.Retarder(1.0, jnp.ones(3))).matrices(0.55)


def test_lc_layer_slice_inference():
    assert lx.LCLayer(5.0, MAT, 0.1, 0.2).n_slices == 1
    assert lx.LCLayer(5.0, MAT, jnp.zeros(12), 0.2).n_slices == 12
    layer = lx.LCLayer(5.0, MAT, jnp.zeros((12, 3, 4)), jnp.zeros((1, 3, 4)))
    assert layer.n_slices == 12 and layer.matrices(0.55).shape == (12, 3, 4, 2, 2)
    with pytest.raises(ValueError):
        lx.LCLayer(5.0, MAT, jnp.zeros((12, 3)), jnp.zeros(12)).matrices(0.55)
    # a uniform LC layer is exactly a waveplate
    close(lx.LCLayer(5.0, MAT, 0.0, 0.3).matrix(0.55),
          lx.Waveplate.from_material(5.0, MAT, 0.3).matrix(0.55))


def test_rotation_is_generic():
    close(lx.Rotated(lx.Retarder(1.1), 0.4).matrix(0.55), lx.Retarder(1.1, 0.4).matrix(0.55))
    close(lx.Retarder(1.1).rotated(0.4).matrix(0.55), lx.Retarder(1.1, 0.4).matrix(0.55))
    s = mixed_structure()
    J = s.matrix(0.55)
    close(s.rotated(0.7).matrix(0.55), m.rotate(J, 0.7))
    # stage sweep: array angle
    stage = jnp.linspace(0, jnp.pi, 6)
    T = lx.Propagator()(lx.crossed_polarizers(lx.HalfWavePlate().rotated(stage)), 0.55,
                        F.horizontal()).intensity
    close(T, jnp.sin(2 * stage) ** 2)


def test_scalar_wavelength_contract():
    with pytest.raises(ValueError, match="scalar wavelength"):
        lx.Retarder(1.0).matrix(WL)
    with pytest.raises(ValueError, match="scalar wavelength"):
        lx.LCLayer(5.0, MAT, jnp.zeros(4), 0.0).matrices(WL)


def test_wavelength_shapes():
    s = lx.Polarizer(0.0) >> lx.QuarterWavePlate(0.3, wl0=0.55)
    p = lx.Propagator()
    assert p(s, 0.55).J.shape == (2, 2)
    assert p(s, WL).J.shape == (5, 2, 2)
    assert p(s, WL.reshape(5, 1)).J.shape == (5, 1, 2, 2)


def test_layer_directly_and_shortcut():
    layer = lx.HalfWavePlate(0.2)
    close(lx.Propagator()(layer, 0.55).J, layer.matrix(0.55))
    close(lx.propagate(layer, 0.55).J, layer.matrix(0.55))


def test_composition_and_immutability():
    a, b, c = lx.Polarizer(0.0), lx.HalfWavePlate(0.1), lx.Polarizer(1.0)
    s = a >> b >> c
    assert isinstance(s, lx.Structure) and len(s) == 3
    assert isinstance(s.layers, tuple)
    assert isinstance(lx.Structure([a, b]).layers, tuple)
    s2 = lx.Structure([a]) >> lx.Structure([b, c])
    assert len(s2) == 3
    nested = lx.Structure([a, lx.Structure([b, c])])
    close(nested.matrix(0.55), s.matrix(0.55))
    assert len(s[1:]) == 2 and s[0] is a and list(s) == [a, b, c]
    s3 = s.replace_layer(1, lx.QuarterWavePlate(0.1))
    assert isinstance(s3[1], lx.QuarterWavePlate) and isinstance(s[1], lx.HalfWavePlate)


def test_generic_and_matrix_layers():
    def fn(wl, eta, th):
        return m.linear_retarder(eta * 0.55 / wl, th)

    g = lx.GenericLayer(fn, (1.2, 0.4))
    close(g.matrix(0.6), lx.Retarder(1.2, 0.4, wl0=0.55).matrix(0.6))
    M = lx.MatrixLayer(m.half_wave_plate(0.3))
    close(lx.Propagator()(M, WL).J[2], m.half_wave_plate(0.3))


def test_auto_solver_resolution():
    s = mixed_structure()
    p = lx.Propagator()
    inside = lx.Propagator(inside=True)
    if jax.default_backend() == "cpu":
        assert p.resolve_solver(s, WL, F.horizontal()) == lx.JonesScan(mode="field")
        assert inside.resolve_solver(s, WL) == lx.JonesScan()
        assert p.resolve_solver(s, WL) == lx.JonesScan()
    else:  # long stack (57 slices), few columns: log-depth products (see test_precision)
        assert p.resolve_solver(s, WL, F.horizontal()) == lx.JonesTree()
        assert inside.resolve_solver(s, WL) == lx.JonesAssociative()
    assert lx.Propagator(solver=lx.JonesTree()).resolve_solver(s, WL) == lx.JonesTree()
    with pytest.raises(ValueError):
        lx.Propagator(solver="nope")
    with pytest.raises(ValueError):
        lx.Propagator(solver="scan_vector")(s, WL)


def test_result_analysis():
    s = lx.circular_polarizer_sheet()
    r = lx.Propagator(solver="scan")(s, WL, F.horizontal())
    close(r.stokes[..., 3] / r.stokes[..., 0], 1.0)
    close(r.intensity, 1.0)  # from E_out
    assert r.mueller.shape == (5, 4, 4)
    close(r.transmission_for(F.horizontal()), 1.0)
    with pytest.raises(ValueError):
        _ = lx.Propagator()(s, WL).intensity  # no input field anywhere


def test_auto_inside_layout_is_backend_independent(monkeypatch):
    """On a GPU "auto" picks JonesAssociative for inside=True; the Result must still hold
    fields when an input field is given, exactly like the CPU choice."""
    s = mixed_structure()
    E = F.linear(0.3)
    wl = jnp.linspace(0.45, 0.65, 3)  # shape not used elsewhere: no compiled-cache reuse
    cpu = lx.Propagator(inside=True)(s, wl, E)
    jax.clear_caches()
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    try:
        p = lx.Propagator(inside=True)
        assert p.resolve_solver(s, wl, E) == lx.JonesAssociative()
        gpu = p(s, wl, E)
    finally:
        jax.clear_caches()
    assert gpu.inside_kind == cpu.inside_kind == "field"
    assert gpu.inside.shape == cpu.inside.shape
    close(gpu.inside, cpu.inside)
    close(gpu.E_out, cpu.E_out)


def test_scan_unroll_gives_the_same_result():
    s = mixed_structure()  # 57 slices: not a multiple of the unroll factor
    E = F.linear(0.2)
    ref = lx.Propagator(lx.JonesScan(unroll=1))(s, WL)
    for solver in [lx.JonesScan(unroll=8), lx.JonesScan(unroll=5, remat=True)]:
        close(lx.Propagator(solver)(s, WL).J, ref.J)
    rec = lx.Propagator(lx.JonesScan(mode="field", unroll=8), inside=True)(s, WL, E)
    close(rec.inside[:, -1], ref.output_for(E))
    with pytest.raises(ValueError, match="unroll"):
        lx.JonesScan(unroll=0)


def test_device_auto_routes_small_jones_problems_to_cpu(monkeypatch):
    import loxiax.propagator as P
    from loxiax.core._numerics import on_accelerator

    cpu = jax.devices("cpu")[0]
    s = mixed_structure()  # 57 slices
    small, big = jnp.linspace(0.45, 0.65, 4), jnp.linspace(0.45, 0.65, 8192)
    p = lx.Propagator(device="auto")
    if not on_accelerator():
        assert p.target_device(s, small) is None  # default device is already the CPU
    monkeypatch.setattr(P, "on_accelerator", lambda: True)  # (pretend) the default is a GPU
    assert p.target_device(s, small) == cpu
    assert p.target_device(s, big) is None  # 57 x 8192 x batch is enough work for a GPU
    assert lx.Propagator(lx.DTMM(dx=0.5), device="auto").target_device(s, small) is None

    seen = []

    @jax.jit
    def traced(w):
        seen.append(p.target_device(s, w))
        return p(s, w).J

    traced(small)
    assert seen == [None]  # inside the user's jit: placement is the outer computation's
    close(p(s, small).J, lx.Propagator()(s, small).J)
    assert lx.Propagator(device="cpu").target_device(s, small) == cpu
    with jax.default_device(cpu):
        assert not on_accelerator()
    with pytest.raises(TypeError, match="device"):
        lx.Propagator(device=0)
