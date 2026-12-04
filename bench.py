#!/usr/bin/env python3
"""CPU-bound benchmark: pure-Python matrix multiplication split across N threads.

Runs ONE configuration (one interpreter, one thread count) inside ONE process.
Warm-up repetitions are executed first and discarded, then `--reps` timed
repetitions are printed as JSON lines on stdout (one line per repetition).

Design notes
- Total work is fixed (strong scaling): the n rows of C are split among N threads.
- Pure Python on purpose: NumPy releases the GIL and would hide the effect under study.
- N=1 still uses one worker thread, so thread-management overhead is the same
  structure for every N.
- A Barrier starts all workers together; the timer covers only the parallel region.
- The checksum must be identical for every N / interpreter (row order is fixed).
"""
import argparse
import gc
import json
import os
import random
import sys
import threading
import time


def parse_cpus(spec):
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]"""
    cpus = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    return sorted(cpus)


def set_affinity(spec):
    """Pin this process to the given logical CPUs and return the CPUs actually in
    effect (read back from the OS). Works on Linux and on native Windows, with no
    third-party packages, so it also works on free-threaded builds."""
    wanted = parse_cpus(spec)
    if hasattr(os, "sched_setaffinity"):  # Linux
        os.sched_setaffinity(0, set(wanted))
        got = sorted(os.sched_getaffinity(0))
    else:  # Windows
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
                                               ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t)]
        k32.GetProcessAffinityMask.restype = ctypes.c_int
        h = k32.GetCurrentProcess()
        if not k32.SetProcessAffinityMask(h, sum(1 << c for c in wanted)):
            raise OSError(f"SetProcessAffinityMask failed (error {ctypes.get_last_error()})")
        proc, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not k32.GetProcessAffinityMask(h, ctypes.byref(proc), ctypes.byref(system)):
            raise OSError(f"GetProcessAffinityMask failed (error {ctypes.get_last_error()})")
        got = [i for i in range(system.value.bit_length()) if (proc.value >> i) & 1]
    if got != wanted:
        raise RuntimeError(f"Affinity not applied: wanted {wanted}, got {got}")
    return got


def make_matrix(n, seed):
    rnd = random.Random(seed)
    return [[rnd.random() for _ in range(n)] for _ in range(n)]


def worker(A, BT, lo, hi, out, barrier, private=False, stamps=None, idx=0):
    n = len(BT)
    if private:
        # Give this thread its own copy of every object it reads. x + 0.0 builds a
        # new float object (copy.deepcopy would reuse the same floats). Done before
        # the barrier, so the copy is not timed. Used to test whether threads slow
        # each other by touching the same shared objects (reference counts).
        BT = [[x + 0.0 for x in row] for row in BT]
        A = {i: [x + 0.0 for x in A[i]] for i in range(lo, hi)}
    barrier.wait()
    t_start = time.perf_counter()  # timed by the worker itself, not by the main thread
    for i in range(lo, hi):
        Ai = A[i]
        row = []
        for j in range(n):
            Bj = BT[j]
            s = 0.0
            for k in range(n):  # explicit loop: keeps the work interpreter-bound
                s += Ai[k] * Bj[k]
            row.append(s)
        out[i] = row
    stamps[idx] = (t_start, time.perf_counter())


def run_once(A, BT, n_threads, private=False, cpu_capacity=1):
    n = len(A)
    out = [None] * n
    bounds = [n * t // n_threads for t in range(n_threads + 1)]
    barrier = threading.Barrier(n_threads + 1)  # workers + main
    stamps = [None] * n_threads
    threads = [
        threading.Thread(target=worker,
                         args=(A, BT, bounds[t], bounds[t + 1], out, barrier, private, stamps, t))
        for t in range(n_threads)
    ]
    for t in threads:
        t.start()
    gc.collect()
    barrier.wait()
    cpu_t0 = time.process_time()
    t0_main = time.perf_counter()  # kept only as a diagnostic (seconds_main)
    for t in threads:
        t.join()
    t1_main = time.perf_counter()
    cpu_t1 = time.process_time()
    # Elapsed = from the first worker's start to the last worker's end. Timing from the
    # main thread is unreliable when the main thread is slow to wake up (e.g. waiting for
    # the GIL), because workers may already have done part of the work.
    elapsed = max(s[1] for s in stamps) - min(s[0] for s in stamps)
    cpu_seconds = cpu_t1 - cpu_t0
    cpu_utilization_pct = (cpu_seconds / (elapsed * cpu_capacity) * 100.0
                           if elapsed > 0 and cpu_capacity > 0 else 0.0)
    checksum = sum(sum(r) for r in out)
    return elapsed, checksum, t1_main - t0_main, cpu_seconds, cpu_utilization_pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--size", type=int, default=240, help="matrix dimension n")
    ap.add_argument("--reps", type=int, default=5, help="timed repetitions")
    ap.add_argument("--warmup", type=int, default=2, help="discarded repetitions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--private-data", action="store_true",
                    help="each thread works on its own copy of the matrices (diagnostic)")
    ap.add_argument("--cpus", default=None,
                    help="pin the process to these logical CPUs, e.g. 0-15 or 0,2,4")
    args = ap.parse_args()

    cpus = set_affinity(args.cpus) if args.cpus else None  # before any thread exists
    cpu_capacity = len(cpus) if cpus else args.threads

    A = make_matrix(args.size, args.seed)
    B = make_matrix(args.size, args.seed + 1)
    BT = [list(col) for col in zip(*B)]  # transpose once, outside the timed region

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    meta = {
        "py_version": sys.version.split()[0],
        "gil_enabled": bool(gil_enabled),
        "threads": args.threads,
        "size": args.size,
        "cpus": ";".join(map(str, cpus)) if cpus else "",
        "private_data": bool(args.private_data),
        "timing": "worker",
    }

    for _ in range(args.warmup):
        run_once(A, BT, args.threads, args.private_data, cpu_capacity)

    for rep in range(args.reps):
        seconds, checksum, seconds_main, cpu_seconds, cpu_utilization_pct = run_once(
            A, BT, args.threads, args.private_data, cpu_capacity)
        print(json.dumps({**meta, "rep": rep, "seconds": seconds, "seconds_main": seconds_main,
                          "cpu_seconds": cpu_seconds,
                          "cpu_utilization_pct": cpu_utilization_pct,
                          "checksum": repr(checksum)}),
              flush=True)


if __name__ == "__main__":
    main()
