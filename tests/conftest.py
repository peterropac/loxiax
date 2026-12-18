"""Test configuration.

The suite runs in double precision by default. Set ``LOXIAX_X64=0`` to run it in single
precision (the GPU default); tolerances then follow :func:`tol`, and tests marked
``x64_only`` are skipped.
"""

import os

import jax
import numpy as np
import pytest

X64 = os.environ.get("LOXIAX_X64", "1") != "0"
jax.config.update("jax_enable_x64", X64)

# Absolute tolerance floor in single precision: float32 has ~7 significant digits, and
# long products and FFTs lose a few more.
FLOAT32_ATOL = float(os.environ.get("LOXIAX_F32_ATOL", "2e-4"))


def tol(x64_tol, f32_tol=None):
    """Tolerance for the active precision."""
    return x64_tol if X64 else max(x64_tol, f32_tol if f32_tol is not None else FLOAT32_ATOL)


def pytest_configure(config):
    config.addinivalue_line("markers", "x64_only: needs double precision (skipped in float32)")
    config.addinivalue_line("markers", "slow: takes several seconds (deselect with -m 'not slow')")


def pytest_collection_modifyitems(config, items):
    if X64:
        return
    skip = pytest.mark.skip(reason="needs double precision (LOXIAX_X64=0)")
    for item in items:
        if "x64_only" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _float32_tolerances(monkeypatch):
    """In float32 mode, widen assert_allclose tolerances to single-precision accuracy.

    Tests are written with double-precision tolerances; scaling them here keeps one copy of
    every test instead of two.
    """
    if X64:
        yield
        return
    original = np.testing.assert_allclose

    def loose(actual, desired, rtol=1e-7, atol=0, **kwargs):
        return original(actual, desired, rtol=max(rtol, FLOAT32_ATOL),
                        atol=max(atol, FLOAT32_ATOL), **kwargs)

    monkeypatch.setattr(np.testing, "assert_allclose", loose)
    yield


@pytest.fixture(autouse=True)
def _full_precision_reference_maths(request):
    """Run each test's own matrix products (``@``, ``jnp.einsum`` in reference values and
    checks) in full float32 precision. On recent NVIDIA GPUs JAX's default for float32
    products is TF32 (about 3 significant digits), which would make the references, not
    loxiax, inaccurate. loxiax's own products request full precision explicitly, and
    ``test_precision.py`` checks that structurally, so it runs without this context.
    """
    if request.node.path.name == "test_precision.py":
        yield
        return
    with jax.default_matmul_precision("highest"):
        yield
