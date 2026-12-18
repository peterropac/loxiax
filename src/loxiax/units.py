"""Unit constants. loxiax works in micrometres and radians; multiply to convert.

    wl = jnp.linspace(400, 700, 301) * lx.nm      # -> um
    angle = 45 * lx.deg                            # -> rad
"""

import math

__all__ = ["um", "nm", "mm", "deg", "rad"]

um = 1.0
nm = 1e-3
mm = 1e3
rad = 1.0
deg = math.pi / 180
