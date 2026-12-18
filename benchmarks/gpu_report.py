"""Check loxiax on this machine's accelerator and benchmark every solver, CPU vs GPU.

Usage (from the repository root, in the environment where loxiax is installed)::

    python benchmarks/gpu_report.py            # tests + benchmarks, float32 and float64
    python benchmarks/gpu_report.py --quick    # smaller problems, skip the test suite
    python benchmarks/gpu_report.py --no-tests

Writes ``benchmarks/results/<host>-<date>.md`` and ``.json`` and prints the Markdown table.
Each precision runs in its own subprocess, because JAX's x64 flag must be set before any
array exists. Nothing here needs network access once loxiax and JAX are installed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


# ---------------------------------------------------------------------------------------
# worker: runs inside a subprocess with a fixed precision
# ---------------------------------------------------------------------------------------
PARTIAL: dict = {}  # rows finished so far, reported even if the worker dies


def worker(x64: bool, quick: bool) -> dict:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # share the GPU memory
    import jax

    jax.config.update("jax_enable_x64", x64)
    import jax.numpy as jnp

    import loxiax as lx

    devices = {"cpu": jax.devices("cpu")[0]}
    try:
        devices["gpu"] = jax.devices("gpu")[0]
    except RuntimeError:
        pass

    def timed(fn, repeats=3):
        out = fn()
        jax.block_until_ready(out)  # compile + warm up
        t0 = time.perf_counter()
        for _ in range(repeats):
            jax.block_until_ready(fn())
        return (time.perf_counter() - t0) / repeats * 1e3

    s = 0.5 if quick else 1.0
    E = lx.fields.horizontal()
    mat = lx.Uniaxial(lx.Cauchy(1.50, 0.004), lx.Cauchy(1.65, 0.010))

    def texture(n, nz):
        x = (jnp.arange(n) + 0.5) / n * 2 * jnp.pi
        X, Y = jnp.meshgrid(x, x, indexing="ij")
        z = (jnp.arange(nz) + 0.5) / nz
        tilt = 0.6 * jnp.sin(X)[None] * jnp.sin(jnp.pi * z)[:, None, None]
        twist = (jnp.pi / 2) * z[:, None, None] + 0.3 * jnp.cos(Y)[None]
        return lx.LCLayer(5.0, mat, tilt, twist)

    def tn(slices):
        return lx.crossed_polarizers(lx.TwistedNematic(5.0, mat, method="slices",
                                                       slices=slices))

    cases = []
    n_wl = int(64 * s)
    wl = jnp.linspace(0.4, 0.7, n_wl)
    for slices in [64, 1024, int(8192 * s)]:
        st = tn(slices)
        for name, solver, e in [("scan", "scan", None), ("scan_vector", "scan_vector", E),
                                ("tree", "tree", None), ("associative", "associative", None)]:
            cases.append((f"Jones {name}: TN {slices} slices x {n_wl} wl", solver, st, wl, e))
    # unroll="auto" does 8 slices per scan step on GPUs; this row shows the old behaviour
    cases.append((f"Jones scan, unroll=1: TN {int(8192 * s)} slices x {n_wl} wl",
                  lx.JonesScan(unroll=1), tn(int(8192 * s)), wl, None))
    n_px = int(128 * s)
    tex = lx.crossed_polarizers(texture(n_px, 100))
    wl8 = jnp.linspace(0.45, 0.65, 8)
    cases += [
        (f"Jones scan: texture {n_px}x{n_px}x100 x 8 wl", "scan", tex, wl8, E),
        (f"Jones scan_vector: texture {n_px}x{n_px}x100 x 8 wl", "scan_vector", tex, wl8, E),
    ]
    clc = lx.CLC(10.0, 0.35, mat, method="slices", slices=400)
    cases.append(("Berreman: CLC 400 slices x 201 wl", lx.Berreman(n_in=1.6, n_out=1.6),
                  clc, jnp.linspace(0.4, 0.8, 201), lx.fields.right_circular()))
    n_f = int(64 * s)
    small = texture(n_f, 40)
    cases += [
        (f"DTMM: texture {n_f}x{n_f}x40, 1 wl", lx.DTMM(dx=0.1), small, 0.55, E),
        (f"BPM: texture {n_f}x{n_f}x40, 1 wl", lx.BPM(dx=0.1), small, 0.55, E),
        (f"BPM, adaptive GMRES (krylov=None): texture {n_f}x{n_f}x40, 1 wl",
         lx.BPM(dx=0.1, krylov=None), small, 0.55, E),
        (f"RayTracer: texture {n_f}x{n_f}x40, 1 wl", lx.RayTracer(dx=0.1), small, 0.55, E),
    ]

    if "gpu" in devices:  # laptops idle at low clocks: run ~2 s of work before timing
        with jax.default_device(devices["gpu"]):
            x = jnp.ones((2048, 2048), jnp.float32)
            spin = jax.jit(lambda a: jnp.tanh(a @ a * 1e-3))
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 2.0:
                x = jax.block_until_ready(spin(x))
    PARTIAL["gpu_state"] = _nvidia_smi(STATE_QUERY)

    rows = PARTIAL.setdefault("rows", [])
    for title, solver, structure, w, e in cases:
        prop = lx.Propagator(solver)
        row = {"case": title}
        for dev_name, dev in devices.items():
            try:
                with jax.default_device(dev):
                    ms = timed(lambda prop=prop, st=structure, w=w, e=e: jax.tree_util.tree_leaves(
                        prop(st, w, e))[0])
                row[dev_name] = round(ms, 2)
            except Exception as exc:  # noqa: BLE001 - report, don't stop the run
                row[dev_name] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
        rows.append(row)

    # the microscope batches illumination directions into each solve, so the GPU gets
    # more work per kernel launch than a single propagation
    microscopes = [
        (f"Microscope (DTMM): texture {n_px}x{n_px}x8, 7 directions x 16 wl",
         lx.Microscope(lx.DTMM(dx=0.25), condenser_na=0.2, condenser_rings=1,
                       objective_na=0.4), texture(n_px, 8), jnp.linspace(0.4, 0.7, 16)),
        (f"Microscope (BPM): texture {n_f // 2}x{n_f // 2}x20, 7 directions x 2 wl",
         lx.Microscope(lx.BPM(dx=0.2), condenser_na=0.2, condenser_rings=1),
         texture(n_f // 2, 20), jnp.array([0.5, 0.6])),
    ]
    for title, mic, structure, w in microscopes:
        row = {"case": title}
        for dev_name, dev in devices.items():
            try:
                with jax.default_device(dev):
                    ms = timed(lambda mic=mic, st=structure, w=w: mic(st, w).intensity)
                row[dev_name] = round(ms, 2)
            except Exception as exc:  # noqa: BLE001
                row[dev_name] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
        rows.append(row)

    # gradient of a pixel-scale loss
    def loss(scale):
        layer = texture(n_px, 100)
        layer = lx.replace(layer, tilt=layer.tilt * scale)
        r = lx.Propagator("scan_vector")(lx.crossed_polarizers(layer), wl8, E)
        return jnp.mean(r.intensity)

    row = {"case": f"grad: texture {n_px}x{n_px}x100 x 8 wl (scan_vector)"}
    for dev_name, dev in devices.items():
        try:
            with jax.default_device(dev):
                g = jax.jit(jax.grad(loss))
                row[dev_name] = round(timed(lambda g=g: g(1.0)), 2)
        except Exception as exc:  # noqa: BLE001
            row[dev_name] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    rows.append(row)

    # cross-device agreement (GPU result vs CPU result)
    agreement = None
    if "gpu" in devices:
        outs = {}
        for dev_name, dev in devices.items():
            with jax.default_device(dev):
                outs[dev_name] = jnp.asarray(
                    lx.Propagator("scan")(tex, wl8, E).intensity, dtype=jnp.float64
                    if x64 else jnp.float32)
        agreement = float(jnp.max(jnp.abs(jax.device_put(outs["gpu"], devices["cpu"])
                                          - outs["cpu"])))

    gpu = devices.get("gpu")
    return {
        "x64": x64,
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "gpu": None if gpu is None else getattr(gpu, "device_kind", str(gpu)),
        "rows": rows,
        "max_abs_diff_gpu_vs_cpu": agreement,
        "gpu_state": PARTIAL.get("gpu_state"),
    }


def run_tests(x64: bool) -> dict:
    """Run the suite one test file per process, so a GPU fault (e.g. CUDA_ERROR_ILLEGAL_ADDRESS,
    which poisons the whole process) is pinned to its file instead of failing everything
    after it."""
    env = {**os.environ, "LOXIAX_X64": "1" if x64 else "0",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    t0 = time.perf_counter()
    totals: dict[str, int] = {}
    failed, files, returncode = [], {}, 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                               "-rfE", str(path)], capture_output=True, text=True, env=env,
                              cwd=ROOT)
        returncode = returncode or proc.returncode
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        summary = lines[-1] if lines else (proc.stderr.strip().splitlines() or ["no output"])[-1]
        files[path.name] = summary
        for n, word in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary):
            totals[word] = totals.get(word, 0) + int(n)
        failed += [ln for ln in lines if ln.startswith(("FAILED", "ERROR"))]
        if proc.returncode not in (0, 1, 5):  # crashed (segfault, abort): keep the tail
            failed.append(f"CRASH {path.name} (exit {proc.returncode}): "
                          f"{(proc.stderr or proc.stdout)[-300:]}")
    summary = ", ".join(f"{totals[k]} {k}" for k in ("failed", "passed", "skipped", "error",
                                                     "errors") if k in totals)
    cuda = [f for f in failed if "CUDA" in f or "ILLEGAL" in f.upper()]
    return {"x64": x64, "returncode": returncode, "summary": summary, "failed": failed[:60],
            "cuda_errors": cuda[:10], "files": files,
            "seconds": round(time.perf_counter() - t0, 1)}


# ---------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="smaller problems, no test suite")
    ap.add_argument("--no-tests", action="store_true", help="skip the test suite")
    ap.add_argument("--worker", choices=["32", "64"], help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        try:
            out = worker(args.worker == "64", args.quick)
        except Exception:  # noqa: BLE001
            out = {"x64": args.worker == "64", "fatal": traceback.format_exc(),
                   "rows": PARTIAL.get("rows", []), "jax": None, "backend": None,
                   "gpu": "unknown"}
        print("@@RESULT@@" + json.dumps(out))
        return

    report = {
        "host": socket.gethostname(),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "nvidia_smi": _nvidia_smi(),
        "benchmarks": [],
        "tests": [],
    }
    for prec in ("32", "64"):
        print(f"benchmarking, float{prec} ...", flush=True)
        cmd = [sys.executable, __file__, "--worker", prec] + (["--quick"] if args.quick else [])
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        payload = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@RESULT@@")]
        if payload:
            report["benchmarks"].append(json.loads(payload[-1][len("@@RESULT@@"):]))
        else:
            report["benchmarks"].append({"x64": prec == "64",
                                         "fatal": (proc.stderr or proc.stdout)[-3000:]})
    if not (args.quick or args.no_tests):
        for x64 in (True, False):
            print(f"running the test suite, {'float64' if x64 else 'float32'} ...", flush=True)
            report["tests"].append(run_tests(x64))

    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"{report['host']}-{dt.date.today().isoformat()}"
    (RESULTS / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = to_markdown(report)
    (RESULTS / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nwritten: {RESULTS / (stem + '.md')}")


STATE_QUERY = "pstate,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu"


def _nvidia_smi(query: str = "name,driver_version,memory.total") -> str:
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={query}",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi not found"


def to_markdown(r: dict) -> str:
    out = [f"# loxiax GPU report: {r['host']}, {r['date']}", "",
           f"- Python {r['python']}, {r['platform']}", f"- nvidia-smi: {r['nvidia_smi']}"]
    for b in r["benchmarks"]:
        prec = "float64" if b.get("x64") else "float32"
        out += ["", f"## Benchmarks, {prec}", ""]
        if "fatal" in b:
            out += ["Worker died; the error can surface after the case that caused it "
                    "(GPU errors are asynchronous). Rerun with CUDA_LAUNCH_BLOCKING=1 to "
                    "pin it to the faulting case.", "", "```", b["fatal"], "```", ""]
            if not b.get("rows"):
                continue
        else:
            out += [f"JAX {b['jax']}, default backend `{b['backend']}`, GPU: {b['gpu']}", ""]
            if b.get("gpu_state"):
                out += [f"GPU state after warm-up ({STATE_QUERY}): {b['gpu_state']}. A laptop "
                        "on battery or in a power-saving mode runs everything several times "
                        "slower; plug it in and pick a performance power mode.", ""]
        has_gpu = b["gpu"] is not None
        out.append("| case | CPU (ms) |" + (" GPU (ms) | speed-up |" if has_gpu else ""))
        out.append("|---|---|" + ("---|---|" if has_gpu else ""))
        for row in b["rows"]:
            cpu, gpu = row.get("cpu"), row.get("gpu")
            line = f"| {row['case']} | {cpu} |"
            if has_gpu:
                both = isinstance(cpu, float) and isinstance(gpu, float) and gpu > 0
                line += f" {gpu} | {cpu / gpu:.1f}x |" if both else f" {gpu} | |"
            out.append(line)
        if b.get("max_abs_diff_gpu_vs_cpu") is not None:
            out += ["", f"Max |T_gpu - T_cpu| on the texture case: "
                        f"{b['max_abs_diff_gpu_vs_cpu']:.2e}"]
    if r["tests"]:
        out += ["", "## Test suite", ""]
        for t in r["tests"]:
            prec = "float64" if t["x64"] else "float32"
            out.append(f"- {prec}: {t['summary']} ({t['seconds']} s)")
            out += [f"  - {f}" for f in t["failed"]]
            if t.get("cuda_errors"):
                out.append(f"  - first GPU error in: {t['cuda_errors'][0][:160]}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
