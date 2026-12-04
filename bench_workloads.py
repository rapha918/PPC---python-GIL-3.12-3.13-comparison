#!/usr/bin/env python3
"""Second family of workloads (bench.py stays frozen). Same CLI and JSON output.

--workload fib
    Function-call-heavy, tiny short-lived objects: `tasks` independent naive fib(size)
    computations split evenly over N threads (static partition, like bench.py).
    shared mode : every thread calls the same module-level function (shared function
                  object and shared globals dict).
    --private-data : every thread calls its own copy of the function with its own
                  globals dict (same bytecode shape and LOAD_GLOBAL, nothing shared).

--workload lock
    Synchronization cost: `size` items are split evenly over N threads. Each item does
    `work` iterations of integer arithmetic, then updates a shared dict of 64 counters.
    shared mode : the dict is shared and every update happens under one threading.Lock.
    --private-data : each thread counts in its own dict, merged by the main thread after
                  the timed region (no lock at all).
    `work` sets the contention level: small work = lock is taken very often.

Defaults: fib -> size=22 (fib argument), tasks=192;  lock -> size=200000 items, work=20.
The checksum must be identical for every N, interpreter and mode.

Timing is taken by the workers themselves (first start to last end), as in bench.py,
and the main-thread timing is kept as `seconds_main`.
"""
import argparse
import gc
import json
import sys
import threading
import time
import types

from bench import set_affinity  # same affinity code as bench.py (Linux + Windows)

KEYS = 64


# ------------------------------------------------------------------ fib
def fib_shared(n):
    return n if n < 2 else fib_shared(n - 1) + fib_shared(n - 2)


def make_private_fib():
    """A private copy: own function object and own globals dict, same code and same
    LOAD_GLOBAL-based recursion as fib_shared."""
    g = {}
    f = types.FunctionType(fib_shared.__code__, g, "fib_shared")
    g["fib_shared"] = f
    return f


def worker_fib(n, count, private, barrier, stamps, results, idx):
    fn = make_private_fib() if private else fib_shared  # built before the barrier
    barrier.wait()
    t0 = time.perf_counter()
    total = 0
    for _ in range(count):
        total += fn(n)
    results[idx] = total
    stamps[idx] = (t0, time.perf_counter())


# ------------------------------------------------------------------ lock
def worker_lock(lo, hi, work, private, lock, counts, barrier, stamps, results, idx):
    local = {}
    barrier.wait()
    t0 = time.perf_counter()
    if private:
        for i in range(lo, hi):
            x = i
            for _ in range(work):
                x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            key = (x + i) % KEYS
            local[key] = local.get(key, 0) + 1
    else:
        for i in range(lo, hi):
            x = i
            for _ in range(work):
                x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            key = (x + i) % KEYS
            with lock:
                counts[key] = counts.get(key, 0) + 1
    stamps[idx] = (t0, time.perf_counter())
    results[idx] = local


# ------------------------------------------------------------------ driver
def run_once(a, n_threads, cpu_capacity):
    barrier = threading.Barrier(n_threads + 1)
    stamps = [None] * n_threads
    results = [None] * n_threads
    if a.workload == "fib":
        counts_per = [a.tasks * (t + 1) // n_threads - a.tasks * t // n_threads
                      for t in range(n_threads)]
        threads = [threading.Thread(target=worker_fib,
                                    args=(a.size, counts_per[t], a.private_data,
                                          barrier, stamps, results, t))
                   for t in range(n_threads)]
    else:
        lock = threading.Lock()
        counts = {}
        bounds = [a.size * t // n_threads for t in range(n_threads + 1)]
        threads = [threading.Thread(target=worker_lock,
                                    args=(bounds[t], bounds[t + 1], a.work, a.private_data,
                                          lock, counts, barrier, stamps, results, t))
                   for t in range(n_threads)]
    for t in threads:
        t.start()
    gc.collect()
    barrier.wait()
    cpu_t0 = time.process_time()
    t0_main = time.perf_counter()
    for t in threads:
        t.join()
    t1_main = time.perf_counter()
    cpu_t1 = time.process_time()
    elapsed = max(s[1] for s in stamps) - min(s[0] for s in stamps)
    cpu_seconds = cpu_t1 - cpu_t0
    cpu_utilization_pct = (cpu_seconds / (elapsed * cpu_capacity) * 100.0
                           if elapsed > 0 and cpu_capacity > 0 else 0.0)

    if a.workload == "fib":
        checksum = sum(results)
    else:
        if a.private_data:  # merge outside the timed region
            for local in results:
                for k, v in local.items():
                    counts[k] = counts.get(k, 0) + v
        if sum(counts.values()) != a.size:
            raise RuntimeError("lost updates: counter total does not match item count")
        checksum = sum(k * v for k, v in counts.items())
    return elapsed, checksum, t1_main - t0_main, cpu_seconds, cpu_utilization_pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", choices=["fib", "lock"], required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--size", type=int, default=None,
                    help="fib: argument n (default 22); lock: number of items (default 200000)")
    ap.add_argument("--tasks", type=int, default=192, help="fib: number of fib(n) computations")
    ap.add_argument("--work", type=int, default=20, help="lock: arithmetic iterations per item")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42, help="unused; kept for CLI compatibility")
    ap.add_argument("--private-data", action="store_true")
    ap.add_argument("--cpus", default=None)
    a = ap.parse_args()
    if a.size is None:
        a.size = 22 if a.workload == "fib" else 200000

    cpus = set_affinity(a.cpus) if a.cpus else None  # before any thread exists
    cpu_capacity = len(cpus) if cpus else a.threads  # before any thread exists

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    params = f"n={a.size},tasks={a.tasks}" if a.workload == "fib" else f"items={a.size},work={a.work}"
    meta = {
        "py_version": sys.version.split()[0],
        "gil_enabled": bool(gil_enabled),
        "threads": a.threads,
        "size": a.size,
        "cpus": ";".join(map(str, cpus)) if cpus else "",
        "private_data": bool(a.private_data),
        "timing": "worker",
        "workload": a.workload,
        "params": params,
    }
    for _ in range(a.warmup):
        run_once(a, a.threads, cpu_capacity)
    for rep in range(a.reps):
        seconds, checksum, seconds_main, cpu_seconds, cpu_utilization_pct = run_once(
            a, a.threads, cpu_capacity)
        print(json.dumps({**meta, "rep": rep, "seconds": seconds,
                          "seconds_main": seconds_main,
                          "cpu_seconds": cpu_seconds,
                          "cpu_utilization_pct": cpu_utilization_pct,
                          "checksum": repr(checksum)}),
              flush=True)


if __name__ == "__main__":
    main()
