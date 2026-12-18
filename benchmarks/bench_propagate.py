"""Time the propagation methods on a sliced twisted-nematic cell.

Usage: python benchmarks/bench_propagate.py [--x64]
"""

import argparse
import time

import jax
import jax.numpy as jnp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x64", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    import loxiax as lx

    print(f"backend: {jax.default_backend()}, x64: {args.x64}")
    print(f"{'slices':>7} {'wl':>5} " + " ".join(f"{s:>12}" for s in
          ["scan", "scan_vector", "tree", "associative"]) + "   (ms)")
    for n in [64, 512, 4096]:
        for n_wl in [16, 256]:
            wl = jnp.linspace(0.4, 0.7, n_wl)
            layer = lx.TwistedNematic(5.0, lx.Uniaxial(1.5, 1.6), method="slices", slices=n)
            s = lx.crossed_polarizers(layer)
            row = []
            for solver in ["scan", "scan_vector", "tree", "associative"]:
                p = lx.Propagator(solver=solver)
                E = lx.fields.horizontal() if solver == "scan_vector" else None

                def run(p=p, E=E, s=s, wl=wl):
                    r = p(s, wl, E)
                    return r.E_out if r.J is None else r.J

                run().block_until_ready()
                t0 = time.perf_counter()
                for _ in range(args.repeats):
                    run().block_until_ready()
                row.append((time.perf_counter() - t0) / args.repeats * 1e3)
            print(f"{n:>7} {n_wl:>5} " + " ".join(f"{t:>12.2f}" for t in row))


if __name__ == "__main__":
    main()
