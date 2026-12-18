"""Basis conversion helpers."""

import jax.numpy as jnp
import numpy as np

import loxiax as lx
from loxiax.core import fields as F
from loxiax.core import matrices as m


def close(a, b, tol=1e-12):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0)


def test_circular_states():
    close(F.from_circular(1.0, 0.0), F.right_circular())
    close(F.from_circular(0.0, 1.0), F.left_circular())
    close(F.from_circular(jnp.array([1.0, 0.0])), F.right_circular())
    close(F.to_circular(F.right_circular()), [1, 0])
    close(F.to_circular(F.left_circular()), [0, 1])
    # horizontal light is an equal mix
    close(jnp.abs(F.to_circular(F.horizontal())), [1 / np.sqrt(2)] * 2)
    # S3 sign agrees with the circular decomposition
    c = jnp.array([0.8, 0.6 * jnp.exp(0.3j)])
    S = lx.analysis.stokes(F.from_circular(c))
    close(S[3], jnp.abs(c[0]) ** 2 - jnp.abs(c[1]) ** 2)


def test_round_trips_and_batches():
    rng = np.random.default_rng(3)
    E = jnp.asarray(rng.normal(size=(4, 5, 2)) + 1j * rng.normal(size=(4, 5, 2)))
    close(F.from_circular(F.to_circular(E)), E)
    U = F.jones_vector(jnp.array([1.0, 1.0]), jnp.array([1.0, -1.0])).T / jnp.sqrt(2.0)  # D/A
    close(F.from_basis(F.to_basis(E, U), U), E)
    close(F.to_basis(F.diagonal(), U), [1, 0])


def test_matrices_in_circular_basis():
    close(F.matrix_to_circular(m.circular_polarizer(+1)), [[1, 0], [0, 0]])
    rho = 0.37
    Jc = F.matrix_to_circular(m.rotator(rho))  # rotators are diagonal in the circular basis
    close(Jc, jnp.diag(jnp.array([jnp.exp(1j * rho), jnp.exp(-1j * rho)])))
    J = m.linear_retarder(0.9, 0.2)
    close(F.matrix_from_circular(F.matrix_to_circular(J)), J)
    # end to end: circular input through the propagator, circular readout
    E_in = F.from_circular(1.0, 0.0)
    out = lx.Propagator()(lx.HalfWavePlate(0.3), 0.55, E_in).E_out
    close(jnp.abs(F.to_circular(out)), [0, 1])  # a half-wave plate turns R into L
    out = lx.Propagator()(lx.QuarterWavePlate(jnp.pi / 4), 0.55, E_in).E_out
    close(jnp.abs(F.to_circular(out)), [2**-0.5, 2**-0.5])  # ...a quarter-wave plate into linear


def test_coherency_in_circular_basis():
    rho = F.coherency(F.right_circular())
    close(F.coherency_to_basis(rho, F.circular_basis()), [[1, 0], [0, 0]])
