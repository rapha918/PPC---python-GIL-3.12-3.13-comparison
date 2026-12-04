#!/usr/bin/env python3
"""Harness: runs bench.py for every (interpreter, thread count) and writes a CSV.

Interpreters (resolved with `uv python find`):
  3.10         CPython 3.10 (standard build)
  3.12         CPython 3.12 (standard build)
  3.13         CPython 3.13 (standard build, GIL)
  3.13t-gil1   free-threaded build with PYTHON_GIL=1 (GIL forced on, same binary)
  3.13t-gil0   free-threaded build with PYTHON_GIL=0 (no GIL)
  current      the interpreter running this script (smoke tests only)

Each (interpreter, N) runs in its own process: `--warmup` discarded reps, then
`--reps` timed reps. The whole grid is repeated `--blocks` times in a shuffled
order, so slow drift (thermal, background load) is spread across configurations
instead of biasing one of them. Total samples per configuration = reps * blocks.

Example:
  python run_experiments.py --labels 3.12 3.13t-gil1 3.13t-gil0 \
      --threads 1 8 --reps 5 --blocks 2 --cpus 0-15 --out results/smoke.csv
"""
import argparse
import csv
import itertools
import json
import os
import platform
import random
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# label -> (uv python request, extra environment)
INTERPS = {
    "3.10": ("3.10", {}),
    "3.12": ("3.12", {}),
    "3.13": ("3.13", {}),
    "3.13t-gil1": ("3.13t", {"PYTHON_GIL": "1"}),
    "3.13t-gil0": ("3.13t", {"PYTHON_GIL": "0"}),
    "current": (None, {}),
}

FIELDS = ["label", "block", "threads", "size", "rep", "seconds",
          "checksum", "gil_enabled", "py_version", "cpus", "private_data", "timing",
          "seconds_main", "cpu_seconds", "cpu_utilization_pct", "workload", "params"]


def same_checksum(a, b):
    """Integer checksums must match exactly. Float checksums are compared with a relative
    tolerance, because Python 3.12 made float sum() more accurate (compensated summation),
    so 3.10/3.11 and 3.12+ differ in the last digits for the same data."""
    try:
        return int(a) == int(b)
    except ValueError:
        x, y = float(a), float(b)
        return abs(x - y) <= 1e-9 * max(1.0, abs(y))


def resolve(request):
    if request is None:
        return sys.executable
    if shutil.which("uv"):
        r = subprocess.run(["uv", "python", "find", request], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    sys.exit(f"Could not find Python '{request}'. Try: uv python install {request}")


def run_config(exe, env_extra, threads, args, cpus=None):
    cmd = [exe, str(HERE / args.bench), "--threads", str(threads),
           "--reps", str(args.reps), "--warmup", str(args.warmup)]
    if args.size is not None:
        cmd += ["--size", str(args.size)]
    if args.bench_args:
        cmd += shlex.split(args.bench_args)
    if cpus:  # bench.py pins itself (Linux and Windows)
        cmd += ["--cpus", cpus]
    if args.private_data:
        cmd.append("--private-data")
    env = {**os.environ, **env_extra}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"Run failed: {' '.join(cmd)}\n{r.stderr}")
    return [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]


def write_meta(path, exes):
    meta = {
        "platform": platform.platform(),
        "uname": " ".join(platform.uname()),
        "interpreters": {},
    }
    for label, exe in exes.items():
        v = subprocess.run([exe, "-c", "import sys; print(sys.version)"],
                           capture_output=True, text=True).stdout.strip()
        meta["interpreters"][label] = {"path": exe, "version": v}
    if shutil.which("lscpu"):
        meta["lscpu"] = subprocess.run(["lscpu", "-e"], capture_output=True, text=True).stdout
    if os.name == "nt":
        meta["cpu_name"] = platform.processor()
        r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
        meta["powercfg_active_scheme"] = r.stdout.strip()
    path.write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=["3.12", "3.13t-gil1", "3.13t-gil0"],
                    choices=list(INTERPS))
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8, 16, 24])
    ap.add_argument("--size", type=int, default=None,
                    help="workload size (default: the benchmark script's own default)")
    ap.add_argument("--reps", type=int, default=5, help="timed reps per process")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--blocks", type=int, default=2, help="repeats of the whole grid")
    ap.add_argument("--cpus", default=None,
                    help="logical CPUs to pin each run to, e.g. 0-15 or 0,2,4 "
                         "(works on Linux and Windows; verify with probe_cpus.py)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the run-order shuffle")
    ap.add_argument("--private-data", action="store_true",
                    help="diagnostic: each thread works on private copies of the matrices")
    ap.add_argument("--bench-args", default="",
                    help='extra arguments for the benchmark script, as one quoted string, '
                         'e.g. "--workload lock --work 20"')
    ap.add_argument("--bench", default="bench.py",
                    help="benchmark script to run (bench_v1.py = earlier main-thread timing, for A/B checks)")
    ap.add_argument("--cooldown", type=float, default=0.0,
                    help="seconds to sleep after every run (lets the CPU cool / power budget recover)")
    ap.add_argument("--canary", default=None, choices=list(INTERPS),
                    help="label of a fixed single-thread 'canary' run, repeated during the grid "
                         "to detect drift (thermal / power throttling, background load)")
    ap.add_argument("--canary-every", type=int, default=10,
                    help="run the canary before every K-th configuration (and once at the end)")
    ap.add_argument("--canary-cpus", default="0", help="CPUs the canary is pinned to")
    ap.add_argument("--out", default="results/results.csv")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    exes = {lab: resolve(INTERPS[lab][0]) for lab in args.labels}
    if args.canary and args.canary not in exes:
        exes[args.canary] = resolve(INTERPS[args.canary][0])
    write_meta(out.with_suffix(".meta.json"), exes)

    rng = random.Random(args.seed)
    reference = {}  # checksum must agree across all configs for the same size

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()

        def execute(label, n, cpus, block, row_label):
            rows = run_config(exes[label], INTERPS[label][1], n, args, cpus)
            for row in rows:
                ref = reference.setdefault((row.get("workload"), row["size"]), row["checksum"])
                if not same_checksum(row["checksum"], ref):
                    sys.exit(f"Checksum mismatch for {label} N={n}: wrong result!")
                w.writerow({"label": row_label, "block": block,
                            **{k: row[k] for k in row if k in FIELDS}})
            f.flush()
            if args.cooldown:
                time.sleep(args.cooldown)

        def canary(block):
            print(f"[canary] {args.canary} N=1 on CPUs {args.canary_cpus}", flush=True)
            execute(args.canary, 1, args.canary_cpus, block, f"canary-{args.canary}")

        count = 0
        for block in range(args.blocks):
            grid = list(itertools.product(args.labels, args.threads))
            rng.shuffle(grid)
            for label, n in grid:
                if args.canary and count % args.canary_every == 0:
                    canary(block)
                print(f"[block {block + 1}/{args.blocks}] {label} N={n}", flush=True)
                execute(label, n, args.cpus, block, label)
                count += 1
        if args.canary:
            canary(args.blocks - 1)
    print(f"Done. Results: {out}  Metadata: {out.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
