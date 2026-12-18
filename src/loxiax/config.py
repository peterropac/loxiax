"""Precision and dtype helpers.

loxiax never changes JAX's global configuration on import. Call :func:`enable_x64`
yourself (ideally right after importing JAX) when you want double precision, which is
recommended for structures with many slices, and :func:`enable_cache` to keep compiled
programs between runs.
"""

import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp


def enable_x64(enable: bool = True) -> None:
    """Turn JAX double precision on (or off). Must be called before arrays are created."""
    jax.config.update("jax_enable_x64", enable)


def x64_enabled() -> bool:
    """Whether JAX double precision is currently enabled."""
    return bool(jax.config.read("jax_enable_x64"))


def real_dtype():
    """Default real dtype under the current precision setting."""
    return jnp.float64 if x64_enabled() else jnp.float32


def complex_dtype():
    """Default complex dtype under the current precision setting."""
    return jnp.complex128 if x64_enabled() else jnp.complex64


def default_cache_dir() -> Path:
    """Where :func:`enable_cache` stores compiled programs by default: ``$LOXIAX_CACHE_DIR``,
    else the user cache folder (``%LOCALAPPDATA%\\loxiax\\jax`` on Windows,
    ``~/Library/Caches/loxiax/jax`` on macOS, ``$XDG_CACHE_HOME/loxiax/jax`` or
    ``~/.cache/loxiax/jax`` elsewhere)."""
    if os.environ.get("LOXIAX_CACHE_DIR"):
        return Path(os.environ["LOXIAX_CACHE_DIR"]).expanduser()
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"])
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "loxiax" / "jax"


def enable_cache(path=None, *, min_compile_time: float = 0.2) -> Path:
    """Keep compiled programs on disk, so later runs (new scripts, restarted notebooks) skip
    compilation for problems they have seen before.

    Turns on JAX's persistent compilation cache in ``path`` (default
    :func:`default_cache_dir`), for programs that took at least ``min_compile_time`` seconds
    to compile. Like :func:`enable_x64` this changes JAX's global configuration, so it only
    happens when you call it; call it once, before the first propagation. Entries are keyed
    by the program, JAX version and device, so a stale entry is never reused. Returns the
    cache folder. Delete the folder to clear the cache.
    """
    folder = Path(path).expanduser() if path is not None else default_cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(folder))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time))
    try:  # also cache small programs (option absent on old JAX)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    except (AttributeError, KeyError, ValueError):
        pass
    try:  # newer JAX keeps the cache behind a separate switch
        jax.config.update("jax_enable_compilation_cache", True)
    except (AttributeError, KeyError, ValueError):
        pass
    return folder
