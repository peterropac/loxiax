"""Propagator: maps a solver over wavelengths and packages the result."""

import dataclasses
import functools
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .core._numerics import full_precision, on_accelerator
from .layers.base import Layer
from .result import Result
from .solvers import SOLVERS, JonesAssociative, JonesScan, JonesTree, Solver
from .structures.base import Structure

__all__ = ["Propagator", "propagate"]

JONES_SOLVERS = (JonesScan, JonesTree, JonesAssociative)


@dataclasses.dataclass(frozen=True)
class Propagator:
    """Evaluate structures over wavelengths.

    Parameters
    ----------
    solver
        ``"auto"``, a name from ``lx.solvers.SOLVERS`` (``"scan"``, ``"scan_vector"``,
        ``"tree"``, ``"associative"``, ``"berreman"``) or a :class:`~loxiax.solvers.Solver`
        instance such as ``lx.JonesScan(remat=True)``, ``lx.Berreman(n_in=1.5, angle=0.3)``
        or ``lx.DTMM(dx=0.2)``. ``"auto"`` with an input field carries the field only, so
        ``Result.J`` is ``None``; pass ``solver="scan"`` to keep the full matrix.
    inside
        Also return the state after every slice (fields when an input field is given and
        the solver carries fields, matrices otherwise).
    chunk
        Process wavelengths in batches of this size with ``lax.map`` instead of all at once.
        ``"auto"`` picks the largest batch whose slice stack fits in ``memory_limit``
        (estimated from the structure's matrices; no chunking if everything fits).
    jit
        Compile the propagation (recommended; also fine inside an outer ``jax.jit``).
        Equal propagators share compiled code, so creating ``lx.Propagator()`` inline in a
        loop does not recompile.
    memory_limit
        Byte budget under which ``"auto"`` may pick the tree solver on accelerators, and
        that ``chunk="auto"`` aims to stay within.
    device
        Where to run: ``None`` (JAX's default device), a platform name (``"cpu"``,
        ``"gpu"``) or ``"auto"``. ``"auto"`` runs small Jones-calculus problems on the CPU
        when the default device is a GPU/TPU (each GPU call has a fixed cost of ~1 ms or
        more, which small problems never recover) and everything else on the default
        device. "Small" means fewer than ``AUTO_CPU_MAX_WORK`` slice x column products
        (columns: pixels x wavelengths). Inside your own ``jit``/``grad`` the placement is
        decided by the outer computation and ``device`` is ignored.

    Output axes: wavelength axes first (the shape of ``wl``), then the structure's batch axes.
    """

    solver: str | Solver = "auto"
    inside: bool = False
    chunk: int | str | None = None
    jit: bool = True
    memory_limit: float = 2e9
    device: str | None = None

    def __post_init__(self):
        if self.device is not None and not isinstance(self.device, str):
            raise TypeError(f"device must be None, 'auto' or a platform name such as 'cpu', "
                            f"got {self.device!r}")
        if not (self.chunk is None or self.chunk == "auto"
                or (isinstance(self.chunk, int) and self.chunk >= 1)):
            raise ValueError(f"chunk must be a positive int, 'auto' or None, got {self.chunk!r}")
        if isinstance(self.solver, type):
            raise TypeError(f"solver must be a Solver instance, not the class "
                            f"{self.solver.__name__}; e.g. lx.{self.solver.__name__}(...)")
        if not isinstance(self.solver, (str, Solver)):
            raise TypeError(f"solver must be a name or a Solver instance, got "
                            f"{type(self.solver).__name__}")
        if isinstance(self.solver, str) and self.solver != "auto" and self.solver not in SOLVERS:
            raise ValueError(f"unknown solver {self.solver!r}; use 'auto', one of "
                             f"{tuple(SOLVERS)} or a Solver instance")
        solver = SOLVERS.get(self.solver) if isinstance(self.solver, str) else self.solver
        if self.inside and solver is not None and not solver.supports_inside:
            raise ValueError(f"{type(solver).__name__} cannot record the state inside")
        if not self.jit:
            fn = functools.partial(_run, self)
        else:
            try:
                hash(self)
                fn = functools.partial(_run_jit, self)  # compiled code shared by equal settings
            except TypeError:  # unhashable solver settings (e.g. traced values)
                fn = jax.jit(functools.partial(_run, self))
        object.__setattr__(self, "_fn", fn)

    def __call__(self, structure, wl, E_in=None) -> Result:
        if isinstance(structure, Layer):
            structure = Structure([structure])
        if not isinstance(structure, Structure):
            raise TypeError(f"expected a Layer or Structure, got {type(structure).__name__}")
        layers = structure.flat_layers()  # type-checks every item before tracing
        solver = self.solver if isinstance(self.solver, Solver) else SOLVERS.get(self.solver)
        dielectric = bool(getattr(solver, "uses_dielectric", False))
        for layer in layers:
            for msg in layer.sampling_warnings(dielectric):
                warnings.warn(msg, stacklevel=2)
        _check_wavelength_units(wl)
        if E_in is not None:
            E_in = jnp.asarray(E_in)
            if E_in.ndim == 0 or E_in.shape[-1] != 2:
                raise ValueError(f"E_in must be Jones vector(s) with a last axis of size 2, got "
                                 f"shape {E_in.shape}; see lx.fields")
        wl = jnp.asarray(wl)
        target = self.target_device(structure, wl, E_in)
        if target is None:
            result = self._fn(structure, wl, E_in)
        else:
            with jax.default_device(target):
                result = self._fn(structure, wl, E_in)
        if result.residual is not None:
            _check_residual(result.residual, getattr(solver, "warn_residual", None))
        return result

    # ------------------------------------------------------------------------------
    def resolve_solver(self, structure, wl, E_in=None) -> Solver:
        """The concrete solver used for these inputs (on the current default device)."""
        if isinstance(self.solver, Solver):
            return self.solver
        if self.solver != "auto":
            return SOLVERS[self.solver]
        accelerator = on_accelerator()
        n_slices, per_step, nbytes = structure.n_slices, None, None
        if accelerator and n_slices >= AUTO_TREE_MIN_SLICES:
            size = _jones_size(structure, wl, self.chunk)
            if size is not None:
                per_step, nbytes = size
        return choose_jones_solver(accelerator=accelerator, n_slices=n_slices,
                                   per_step=per_step, nbytes=nbytes,
                                   memory_limit=self.memory_limit,
                                   has_field=E_in is not None, inside=self.inside)

    def target_device(self, structure, wl, E_in=None):
        """The device ``device`` asks for with these inputs, or ``None`` for JAX's default."""
        if self.device is None:
            return None
        if self.device != "auto":
            return jax.devices(self.device)[0]
        leaves = jax.tree_util.tree_leaves((structure, wl, E_in))
        if any(isinstance(x, jax.core.Tracer) for x in leaves) or not on_accelerator():
            return None
        solver = self.solver if isinstance(self.solver, Solver) else SOLVERS.get(self.solver)
        if solver is not None and not isinstance(solver, JONES_SOLVERS):
            return None  # dielectric solvers do enough work per slice to use the GPU
        size = _jones_size(structure, wl, None, E_in)
        if size is None:
            return None
        columns = size[0]
        if structure.n_slices * columns >= AUTO_CPU_MAX_WORK:
            return None
        return jax.devices("cpu")[0]

    def _run(self, structure, wl, E_in):
        return _run(self, structure, wl, E_in)


def _jones_size(structure, wl, chunk, E_in=None):
    """``(columns per slice, bytes of the slice stack x2)`` from the structure's matrices, or
    ``None`` if they cannot be evaluated (e.g. layers without Jones matrices)."""
    try:
        w0 = jax.ShapeDtypeStruct((), jnp.asarray(wl).dtype)
        out = jax.eval_shape(lambda s, w: s.matrices(w), structure, w0)
    except Exception:  # noqa: BLE001 - layers without Jones matrices
        return None
    n_wl = max(int(math.prod(jnp.shape(wl))), 1)
    if isinstance(chunk, int):
        n_wl = min(n_wl, chunk)
    batch = out.shape[1:-2]
    if E_in is not None:
        batch = jnp.broadcast_shapes(batch, jnp.shape(E_in)[:-1])
    per_step = math.prod(batch) * n_wl
    nbytes = 2 * math.prod(out.shape) * jnp.dtype(out.dtype).itemsize * n_wl
    return per_step, nbytes


#: ``device="auto"`` runs Jones problems below this many slice x column products on the CPU
#: when the default device is a GPU. Measured with benchmarks/gpu_report.py: 64 slices x 64
#: wavelengths took 0.5 ms on a CPU and 1.7 ms on an RTX 4080 SUPER; 8192 x 64 took 5 ms
#: and 1 ms (tree).
AUTO_CPU_MAX_WORK = 2**18


#: below this many independent columns (pixels x wavelengths) per slice, a sequential scan on
#: a GPU is dominated by per-step kernel launches (benchmarks/gpu_report.py: 8192 slices x
#: 64 wavelengths took 76-280 ms with a one-slice-per-step scan and 1.2-10 ms with the tree).
AUTO_TREE_MAX_COLUMNS = 2**15
AUTO_TREE_MIN_SLICES = 32


def choose_jones_solver(*, accelerator, n_slices, per_step, nbytes, memory_limit, has_field,
                        inside):
    """The rule behind ``solver="auto"`` (separate so it can be tested without a GPU).

    CPU: sequential scans (carrying the field when one is given). GPU/TPU: log-depth products
    (``JonesTree``, or ``JonesAssociative`` for ``inside=True``) when the stack is long, has
    few independent columns per slice and fits in memory; otherwise the scans, which are
    just as fast on large textures and use less memory.
    """
    if (accelerator and n_slices >= AUTO_TREE_MIN_SLICES and per_step is not None
            and per_step < AUTO_TREE_MAX_COLUMNS and nbytes < memory_limit):
        return JonesAssociative() if inside else JonesTree()
    if has_field:
        return JonesScan(mode="field")
    return JonesScan()


def _check_residual(residual, threshold):
    """Warn about unconverged iterative solves (BPM's GMRES).

    Called on the host after the run: no device callback, and the warning is raised at the
    call site. Only when the Propagator is itself traced (inside the user's ``jit``/``grad``)
    is the value unknown here; then a single debug callback reports it at run time.
    """
    if threshold is None:
        return
    if isinstance(residual, jax.core.Tracer):
        from .core.bpm import warn_if_unconverged

        warn_if_unconverged(jnp.max(residual), threshold)
        return
    worst = float(np.max(np.asarray(residual)))
    if not worst <= threshold:  # also catches NaN
        warnings.warn(f"BPM: GMRES did not converge (relative residual {worst:.2e} > "
                      f"{threshold:.0e}); increase maxiter, refine dz or dx, or loosen tol",
                      RuntimeWarning, stacklevel=3)


def _run(prop, structure, wl, E_in):
    # Full-precision matrix products everywhere inside (no TF32 on GPUs), including
    # products in user-written layers; see loxiax.core._numerics.
    with full_precision():
        return _run_body(prop, structure, wl, E_in)


def _run_body(prop, structure, wl, E_in):
    solver = prop.resolve_solver(structure, wl, E_in)
    if solver.needs_field and E_in is None:
        raise ValueError(f"{solver} needs an input field E_in")

    def one(w):
        return tuple(solver.solve(structure, w, E_in, prop.inside))

    chunk = _auto_chunk(prop, structure, wl) if prop.chunk == "auto" else prop.chunk
    if wl.ndim == 0:
        out = one(wl)
    else:
        flat = wl.reshape(-1)
        if chunk:
            out = jax.lax.map(one, flat, batch_size=chunk)
        else:
            out = jax.vmap(one)(flat)
        out = jax.tree_util.tree_map(lambda x: x.reshape(wl.shape + x.shape[1:]), out)
    J, E, inside, J_r, E_r, residual = out
    kind = solver.inside_kind if prop.inside else None
    result = Result(J=J, E_out=E, inside=inside, wl=wl, E_in=E_in, inside_kind=kind,
                    J_r=J_r, E_r=E_r, residual=residual)
    if prop.solver == "auto" and kind == "matrix" and E_in is not None:
        # "auto" may pick a matrix-recording solver on GPUs (JonesAssociative); with an input
        # field, record fields as the CPU choice (JonesScan(mode="field")) does, so the
        # Result has the same layout on every backend.
        result = dataclasses.replace(result, inside=result.inside_fields(), inside_kind="field")
    return result


def _auto_chunk(prop, structure, wl):
    """Largest wavelength batch whose slice stack (x2 for products) fits the memory budget."""
    n_wl = max(int(math.prod(wl.shape)), 1)
    try:
        w0 = jax.ShapeDtypeStruct((), wl.dtype)
        out = jax.eval_shape(lambda s, w: s.matrices(w), structure, w0)
        per_wl = 2 * math.prod(out.shape) * jnp.dtype(out.dtype).itemsize
    except Exception:  # noqa: BLE001 - e.g. layers without Jones matrices: no estimate
        return None
    fit = max(int(prop.memory_limit // max(per_wl, 1)), 1)
    return None if fit >= n_wl else fit


# One compiled function for all propagators; the (hashable) propagator is a static argument,
# so equal settings reuse the compilation cache.
_run_jit = jax.jit(_run, static_argnums=0)


def _check_wavelength_units(wl):
    """Warn when concrete wavelengths look like nanometres (loxiax uses micrometres)."""
    try:
        w = np.asarray(wl)
    except Exception:  # traced inside jit/grad: nothing to check
        return
    if w.size and w.dtype.kind in "iuf":
        hi, lo = float(np.max(w)), float(np.min(w))
        if hi > 20.0 or (lo <= 0.0):
            warnings.warn(f"wavelengths range from {lo:g} to {hi:g}; loxiax expects positive "
                          "values in micrometres (550 nm = 0.55, or 550 * lx.nm)",
                          stacklevel=3)


@functools.lru_cache(maxsize=64)
def _cached(**kwargs):
    return Propagator(**kwargs)


def propagate(structure, wl, E_in=None, **kwargs) -> Result:
    """Functional shortcut: ``Propagator(**kwargs)(structure, wl, E_in)`` (compiled once per
    distinct set of settings)."""
    try:
        prop = _cached(**kwargs)
    except TypeError:  # unhashable settings
        prop = Propagator(**kwargs)
    return prop(structure, wl, E_in)
