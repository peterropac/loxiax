"""Robustness features (gradients, validation, warnings) and property tests on random
stacks."""

import runpy
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import tol

import loxiax as lx
from loxiax.core import fields as F
from loxiax.core.modifiers import reverse_matrix

MAT = lx.Uniaxial(1.5, 1.65)


def close(a, b, atol):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=atol, rtol=0)


# ---------------------------------------------------------------------------------------
# property tests: random lossless stacks
# ---------------------------------------------------------------------------------------
def random_stack(seed, n=12):
    k = jax.random.split(jax.random.key(seed), 4)
    return lx.Structure([
        lx.RetarderStack(jax.random.uniform(k[0], (n,), maxval=jnp.pi),
                         jax.random.uniform(k[1], (n,), maxval=2 * jnp.pi)),
        lx.Rotator(jax.random.uniform(k[2], ())),
        lx.TwistedNematic(3.0, MAT, twist_angle=jax.random.uniform(k[3], ()) * 3),
    ])


@pytest.mark.parametrize("seed", range(5))
def test_lossless_stacks_are_unitary_and_solvers_agree(seed):
    s = random_stack(seed)
    wl = jnp.linspace(0.45, 0.65, 5)
    Js = [lx.Propagator(solver)(s, wl).J for solver in ("scan", "tree", "associative")]
    eye = jnp.eye(2)
    for J in Js:
        close(jnp.conj(jnp.swapaxes(J, -1, -2)) @ J, jnp.broadcast_to(eye, J.shape), tol(1e-12))
        close(J, Js[0], tol(1e-12))
    E = F.elliptical(0.3, 0.2)
    close(lx.Propagator("scan_vector")(s, wl, E).E_out, Js[0] @ E, tol(1e-12))


@pytest.mark.parametrize("seed", range(5))
def test_mueller_matrices_map_physical_stokes_to_physical(seed):
    k = jax.random.split(jax.random.key(seed), 3)
    s = lx.Structure([lx.Polarizer(jax.random.uniform(k[0], ()), extinction=0.1),
                      lx.Retarder(1.3, jax.random.uniform(k[1], ()))])
    M = lx.Propagator("scan")(s, 0.55).mueller
    for E in (F.linear(0.4), F.right_circular(), F.elliptical(-0.7, 0.3)):
        S = M @ lx.analysis.stokes(E)
        assert float(S[0]) >= float(jnp.linalg.norm(S[1:])) - tol(1e-12)


def test_reverse_matrix_is_an_involution():
    J = lx.core.elliptical_retarder(1.1, 0.4, 0.3)
    close(reverse_matrix(reverse_matrix(J)), J, 1e-15)


# ---------------------------------------------------------------------------------------
# new features
# ---------------------------------------------------------------------------------------
def test_jones_tree_with_texture_and_thin_elements():
    tilt = jnp.full((16, 4, 5), 0.3)
    twist = jnp.linspace(0, 1.2, 16)[:, None, None] * jnp.ones((16, 4, 5))
    s = lx.crossed_polarizers(lx.LCLayer(4.0, MAT, tilt, twist))
    close(lx.Propagator("tree")(s, 0.55).J, lx.Propagator("scan")(s, 0.55).J, tol(1e-12))


def test_chunk_auto_matches_unchunked():
    s = lx.crossed_polarizers(lx.TwistedNematic(5.0, MAT, method="slices", slices=32))
    wl = jnp.linspace(0.4, 0.7, 9)
    ref = lx.Propagator()(s, wl, F.horizontal()).intensity
    tiny = lx.Propagator(chunk="auto", memory_limit=4000)(s, wl, F.horizontal()).intensity
    close(tiny, ref, tol(1e-13))
    with pytest.raises(ValueError, match="chunk"):
        lx.Propagator(chunk=0)


def test_berreman_with_dispersive_ambient_media():
    glass = lx.Cauchy(1.5, 0.004)
    film = lx.IsotropicLayer(0.2, 2.0)
    wl = jnp.array([0.45, 0.6])
    disp = lx.Propagator(lx.Berreman(n_out=glass))(film, wl, F.horizontal())
    for i, w in enumerate(wl):
        const = lx.Propagator(lx.Berreman(n_out=float(glass(w))))(film, w, F.horizontal())
        close(disp.intensity[i], const.intensity, tol(1e-12))
        close(disp.reflectance[i], const.reflectance, tol(1e-12))


def test_gaussian_beam_helper():
    E = F.gaussian_beam(32, 16, 0.5, 2.0, F.vertical())
    assert E.shape == (32, 16, 2)
    close(E[..., 0], 0.0, 0)
    assert float(jnp.max(jnp.abs(E))) <= 1.0
    i, j = np.unravel_index(int(jnp.argmax(jnp.abs(E[..., 1]))), (32, 16))
    assert (i, j) in {(15, 7), (15, 8), (16, 7), (16, 8)}


def test_rotated_sweep_error_explains_broadcasting():
    layer = lx.LCLayer(2.0, MAT, jnp.zeros((4, 8, 8)))
    with pytest.raises(ValueError, match=r"angles\[:, None, None\]"):
        lx.Propagator()(layer.rotated(jnp.array([0.0, 0.3, 0.6])), 0.55)
    ok = lx.Propagator()(layer.rotated(jnp.array([0.0, 0.3, 0.6])[:, None, None]), 0.55)
    assert ok.J.shape == (3, 8, 8, 2, 2)


def test_bpm_residual_warning():
    x = jnp.linspace(0, 2 * jnp.pi, 8, endpoint=False)
    layer = lx.LCLayer(1.0, MAT, jnp.broadcast_to(0.5 * jnp.sin(x)[:, None], (2, 8, 8)))
    bad = lx.BPM(dx=0.2, krylov=1, warn_residual=1e-300)
    with pytest.warns(RuntimeWarning, match="GMRES"):  # checked on the host at the call
        r = lx.Propagator(bad, jit=False)(layer, 0.55, F.horizontal())
    assert r.residual is not None and float(r.residual) > 0
    with pytest.warns(RuntimeWarning, match="GMRES"):  # cached compiled code: still checked
        lx.Propagator(bad)(layer, 0.55, F.horizontal())
        lx.Propagator(bad)(layer, 0.55, F.horizontal())

    # inside the user's own jit the value is unknown at the call: one debug callback
    @jax.jit
    def run(layer):
        return lx.Propagator(bad)(layer, 0.55, F.horizontal()).E_out

    with pytest.warns(RuntimeWarning, match="GMRES"):
        jax.block_until_ready(run(layer))
        jax.effects_barrier()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = lx.Propagator(lx.BPM(dx=0.2))(layer, 0.55, F.horizontal())
        jax.block_until_ready(r.E_out)
    assert lx.Propagator(lx.BPM(dx=0.2, warn_residual=None))(
        layer, 0.55, F.horizontal()).residual is None


def test_describe_lists_layers():
    s = lx.crossed_polarizers(lx.LCLayer(2.0, MAT, jnp.zeros((4, 8, 8))))
    text = s.describe()
    assert "LCLayer" in text and "(8, 8)" in text and "total slices: 6" in text


def test_version_and_units():
    assert isinstance(lx.__version__, str) and lx.__version__
    assert lx.nm * 550 == pytest.approx(0.55)
    assert lx.deg * 180 == pytest.approx(np.pi)


def test_solver_is_abstract():
    class Incomplete(lx.Solver):
        pass

    with pytest.raises(TypeError):
        Incomplete()


EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.py"))


@pytest.mark.slow
@pytest.mark.x64_only
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_run(path, monkeypatch, capsys):
    monkeypatch.chdir(path.parent)
    runpy.run_path(str(path), run_name="__main__")


def test_enable_cache_sets_jax_options(tmp_path):
    """Runs in a subprocess: the cache is global JAX configuration."""
    import subprocess
    import sys

    code = (
        "import jax, loxiax as lx, sys\n"
        "assert jax.config.jax_compilation_cache_dir in (None, '')\n"  # import changes nothing
        "p = lx.enable_cache(sys.argv[1])\n"
        "assert str(p) == jax.config.jax_compilation_cache_dir, p\n"
        "assert p.is_dir()\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "cache")],
                         capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "ok", out.stderr[-2000:]
    assert lx.config.default_cache_dir().name == "jax"
