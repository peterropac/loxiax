"""Optional matplotlib helpers (``pip install loxiax[plot]``)."""

import numpy as np

__all__ = ["plot_spectrum", "plot_poincare", "plot_ellipse"]


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install loxiax[plot]") from e
    return plt


def plot_spectrum(wl, values, ax=None, label=None, **kwargs):
    """Plot a quantity against wavelength (um on input, shown in nm)."""
    plt = _plt()
    ax = ax or plt.gca()
    ax.plot(np.asarray(wl) * 1e3, np.asarray(values), label=label, **kwargs)
    ax.set_xlabel("wavelength (nm)")
    if label:
        ax.legend()
    return ax


def plot_poincare(S, ax=None, **kwargs):
    """Draw Stokes vectors ``(..., 4)`` on the Poincare sphere (a trajectory if 2-D)."""
    plt = _plt()
    if ax is None:
        ax = plt.figure().add_subplot(projection="3d")
    S = np.asarray(S).reshape(-1, 4)
    s = S[:, 1:] / S[:, :1]
    u, v = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 20j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                      color="0.85", linewidth=0.5)
    ax.plot(s[:, 0], s[:, 1], s[:, 2], **kwargs)
    ax.scatter(*s[0], color="green")
    ax.scatter(*s[-1], color="red")
    ax.set_xlabel("S1")
    ax.set_ylabel("S2")
    ax.set_zlabel("S3")
    ax.set_box_aspect((1, 1, 1))
    return ax


def plot_ellipse(E, ax=None, n=200, **kwargs):
    """Draw the polarisation ellipse traced by a Jones vector ``(2,)`` over one period."""
    plt = _plt()
    ax = ax or plt.gca()
    E = np.asarray(E)
    t = np.linspace(0, 2 * np.pi, n)
    phase = np.exp(-1j * t)  # exp(i(kz - wt)) at z = 0
    ax.plot(np.real(E[0] * phase), np.real(E[1] * phase), **kwargs)
    ax.set_aspect("equal")
    ax.set_xlabel("Ex")
    ax.set_ylabel("Ey")
    return ax
