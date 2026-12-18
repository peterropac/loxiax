"""Materials and the index/dispersion contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import loxiax as lx
from loxiax.core import fields as F


def close(a, b, tol=1e-12):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def test_uniaxial_indices_and_birefringence():
    mat = lx.Uniaxial(lx.Cauchy(1.5, 0.004), lx.Cauchy(1.6, 0.01))
    no, ne = mat.indices(0.5)
    close(no, 1.5 + 0.004 / 0.25)
    close(ne, 1.6 + 0.01 / 0.25)
    close(mat.birefringence(0.5), ne - no)
    close(mat.dn(0.5), ne - no)  # dispersion model view
    assert isinstance(mat.dn, lx.Dispersion)


def test_epsilon_tensor():
    mat = lx.Uniaxial(1.5, 1.7)
    director = jnp.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])  # x and z directors
    eps = mat.epsilon(0.55, director)
    assert eps.shape == (2, 3, 3)
    close(eps[0], jnp.diag(jnp.array([1.7**2, 1.5**2, 1.5**2])))
    close(eps[1], jnp.diag(jnp.array([1.5**2, 1.5**2, 1.7**2])))
    close(lx.Isotropic(1.33).epsilon(0.55), 1.33**2)


def test_waveplate_from_material():
    mat = lx.Uniaxial(1.5, 1.6)
    close(lx.Waveplate.from_material(2.0, mat, 0.3).matrix(0.55),
          lx.Waveplate(2.0, 0.1, 0.3).matrix(0.55))


def test_plain_functions_are_rejected_as_indices():
    with pytest.raises(TypeError, match="Dispersion"):
        lx.Uniaxial(lambda wl: 1.5, 1.6).indices(0.55)
    with pytest.raises(TypeError, match="Dispersion"):
        lx.Waveplate(1.0, lambda wl: 0.1).matrix(0.55)


def test_custom_dispersion_model():
    @lx.pytree_dataclass
    class Linear(lx.Dispersion):
        n0: float
        slope: float

        def __call__(self, wl):
            return self.n0 + self.slope * (wl - 0.55)

    mat = lx.Uniaxial(1.5, Linear(1.6, -0.05))
    layer = lx.TwistedNematic(5.0, mat)
    J = lx.Propagator()(layer, jnp.array([0.5, 0.6])).J
    assert J.shape == (2, 2, 2)


@pytest.mark.x64_only  # finite-difference gradient checks need float64
def test_material_gradients():
    wl = jnp.linspace(0.45, 0.65, 4)

    def loss(ne):
        layer = lx.TwistedNematic(5.0, lx.Uniaxial(1.5, ne))
        return jnp.mean(lx.Propagator()(lx.crossed_polarizers(layer), wl, F.horizontal()).intensity)

    check_grads(loss, (1.6,), order=1, modes=["rev"], eps=1e-6)
    g = jax.grad(lambda m: loss(m.ne))(lx.Uniaxial(1.5, 1.6))
    assert isinstance(g, lx.Uniaxial)
