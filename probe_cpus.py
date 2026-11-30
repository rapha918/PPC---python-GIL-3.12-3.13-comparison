#!/usr/bin/env python3
"""Find out which logical CPUs are fast (P-cores) and which share a physical core.

Works on Linux and on native Windows (bench.py pins itself to the requested CPUs).

Mode 1 (default): run bench.py with ONE thread pinned to each logical CPU in turn.
  On a hybrid CPU, P-cores should be clearly faster than E-cores.

Mode 2 (--pairs "0,1;0,2;16,17;16,18"): run bench.py with TWO threads pinned to
  each CPU set. Needs a no-GIL interpreter, so add --nogil with a 3.13t build.
  Two threads on SMT siblings are slower than two threads on different cores.

Mode 3 (--all-at-once): launch one pinned single-thread process on EVERY CPU at the
  same time, for --rounds rounds, and print a median per CPU per round. With every
  logical processor busy, E-cores cannot hide: if the same CPUs are slower in every
  round, the CPU numbering maps to physical cores.

Always confirm the mapping with an independent tool (HWiNFO / CPU-Z on Windows,
lscpu on Linux); timing alone is evidence, not proof.

Examples (PowerShell):
  uv run --no-project python probe_cpus.py --python (uv python find 3.12)
  uv run --no-project python probe_cpus.py --python (uv python find 3.12) --all-at-once --rounds 3
  uv run --no-project python probe_cpus.py --python (uv python find 3.13t) --nogil --pairs "0,1;0,2;16,17;16,18"
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bench_cmd(exe, cpus, threads, size, reps):
    return [exe, str(HERE / "bench.py"), "--threads", str(threads), "--size", str(size),
            "--reps", str(reps), "--warmup", "1", "--cpus", cpus]


def parse(text):
    return statistics.median(json.loads(l)["seconds"] for l in text.splitlines()
                             if l.startswith("{"))


def run(exe, cpus, threads, size, reps, env):
    r = subprocess.run(bench_cmd(exe, cpus, threads, size, reps),
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"Failed on CPUs {cpus}:\n{r.stderr}")
    return parse(r.stdout)


def run_all(exe, cpus, size, reps, env):
    procs = [(c, subprocess.Popen(bench_cmd(exe, str(c), 1, size, reps),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env=env)) for c in cpus]
    out = {}
    for c, p in procs:
        text, err = p.communicate()
        if p.returncode != 0:
            sys.exit(f"Failed on CPU {c}:\n{err}")
        out[c] = parse(text)
    return out


def logical_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--size", type=int, default=120)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pairs", default=None, help='e.g. "0,1;0,2;16,17"')
    ap.add_argument("--nogil", action="store_true", help="set PYTHON_GIL=0 for the children")
    ap.add_argument("--all-at-once", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    env = dict(os.environ)
    if args.nogil:
        env["PYTHON_GIL"] = "0"

    if args.all_at_once:
        cpus = logical_cpus()
        size = args.size if args.size != 120 else 200
        reps = args.reps if args.reps != 5 else 10
        rounds = [run_all(args.python, cpus, size, reps, env) for _ in range(args.rounds)]
        print("CPU  " + "  ".join(f"round{r + 1}" for r in range(args.rounds)))
        for c in cpus:
            print(f"{c:>3}  " + "  ".join(f"{rd[c]:.4f}" for rd in rounds))
    elif args.pairs:
        for pair in args.pairs.split(";"):
            n = len(pair.split(","))
            t = run(args.python, pair, n, args.size, args.reps, env)
            print(f"CPUs {pair:>8} ({n} threads): median {t:.4f} s")
    else:
        for c in logical_cpus():
            print(f"CPU {c:>2}: median {run(args.python, str(c), 1, args.size, args.reps, env):.4f} s",
                  flush=True)


if __name__ == "__main__":
    main()
