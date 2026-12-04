#!/usr/bin/env python3
"""Write numbers.tex (LaTeX macros) from the final stats and summary CSVs, so every number in
paper.tex comes from the data and can be refreshed after a rerun.

Usage (from the project folder):
  python paper\\make_paper_numbers.py --stats results\\final\\stats\\stats_results.csv ^
         --summary results\\final\\compare\\summary_all.csv --out paper\\numbers.tex
Needs only pandas and numpy.
"""
import argparse
import numpy as np
import pandas as pd

P = "0;2;4;6;8;10;12;14"
E = "16;17;18;19;20;21;22;23"
MAT, FIB = "n=240", "n=22,tasks=192"
FIBM = "shared"  # fib comparisons use the plain program (all threads call the same function)
NAMES = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 24: "TwentyFour"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="results/final/stats/stats_results.csv")
    ap.add_argument("--summary", default="results/final/compare/summary_all.csv")
    ap.add_argument("--out", default="paper/numbers.tex")
    a = ap.parse_args()
    r = pd.read_csv(a.stats, keep_default_na=False)
    s = pd.read_csv(a.summary, keep_default_na=False)
    for c in ["ratio", "ci_lo", "ci_hi", "p", "p_holm", "cliffs_delta", "threads", "n_x", "n_y"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    for c in ["median", "std", "iqr", "speedup", "efficiency", "threads", "n_proc"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    out, missing = [], []

    def emit(name, value, fmt="{:.2f}"):
        out.append(f"\\newcommand{{\\{name}}}{{{fmt.format(value)}}}")

    def stat(wl, params, cpus, mode, comp, n):
        x = r[(r.workload == wl) & (r.params == params) & (r.cpus == cpus) & (r["mode"] == mode)
              & (r.comparison == comp) & (r.threads == n)]
        return x.iloc[0] if len(x) else None

    def put(prefix, row, fmt="{:.2f}", ci=True, p=False):
        if row is None:
            missing.append(prefix)
            return
        emit(prefix, row.ratio, fmt)
        if ci:
            emit(prefix + "Lo", row.ci_lo, fmt)
            emit(prefix + "Hi", row.ci_hi, fmt)
        if p:
            emit(prefix + "P", row.p_holm, "{:.3f}")

    def med(src, label, n):
        x = s[(s.source == src) & (s.label == label) & (s.threads == n)]
        return None if x.empty else x.iloc[0]

    lab = {"10": "3.10", "Twelve": "3.12", "Thirteen": "3.13", "T": "3.13t-gil0", "G": "3.13t-gil1"}

    # ---- matmul, P-cores, private data: single-thread penalty and baselines ----
    for key, base in [("Ten", "3.10"), ("Twelve", "3.12"), ("Thirteen", "3.13")]:
        put(f"MatPen{key}", stat("matmul", MAT, P, "private", f"3.13t-gil0 vs {base} (time ratio)", 1), p=True)
    put("MatGilOnOff", stat("matmul", MAT, P, "private", "3.13t-gil1 vs 3.13t-gil0 (time ratio)", 1), fmt="{:.3f}", p=True)
    put("MatTwelveVsTen", stat("matmul", MAT, P, "private", "3.12 vs 3.10 (time ratio)", 1), fmt="{:.3f}")
    put("MatThirteenVsTwelve", stat("matmul", MAT, P, "private", "3.13 vs 3.12 (time ratio)", 1), fmt="{:.3f}")
    put("MatThirteenVsTen", stat("matmul", MAT, P, "private", "3.13 vs 3.10 (time ratio)", 1), fmt="{:.3f}")
    for n in (2, 8):
        for key, base in [("Ten", "3.10"), ("Twelve", "3.12"), ("Thirteen", "3.13")]:
            put(f"MatAt{NAMES[n]}Vs{key}", stat("matmul", MAT, P, "private", f"3.13t-gil0 vs {base} (time ratio)", n), ci=True)
    for mode, tag in [("private", "Priv"), ("shared", "Shared")]:
        for n in (2, 4, 8):
            put(f"MatSpd{tag}{NAMES[n]}", stat("matmul", MAT, P, mode, "speedup 3.13t-gil0 (N=1 vs N)", n), p=True)
    for base, key in [("3.10", "Ten"), ("3.12", "Twelve"), ("3.13", "Thirteen"), ("3.13t-gil1", "Gil")]:
        for n in (2, 4, 8):
            x = stat("matmul", MAT, P, "private", f"speedup {base} (N=1 vs N)", n)
            if x is not None and n == 8:
                emit(f"MatSpd{key}Eight", x.ratio, "{:.2f}")
    # ---- medians N=1 (seconds), private P ----
    for label, key in [("3.10", "Ten"), ("3.12", "Twelve"), ("3.13", "Thirteen"), ("3.13t-gil1", "Gil"), ("3.13t-gil0", "T")]:
        for n in (1, 8):
            x = med("matmul_private_P", label, n)
            if x is not None:
                emit(f"MatMed{key}{NAMES[n]}", x["median"], "{:.3f}")
    # ---- data sharing: shared/private ----
    for label, key in [("3.13t-gil0", "T"), ("3.13t-gil1", "G"), ("3.10", "Ten"), ("3.12", "Twelve"), ("3.13", "Thirteen")]:
        for n in (1, 2, 4, 8):
            put(f"Share{key}{NAMES[n]}", stat("matmul", MAT, P, "shared vs private", f"{label}: shared / private (time ratio)", n), fmt="{:.2f}", p=True)
    # ---- SMT and unpinned ----
    x, y = med("matmul_private_SMT", "3.13t-gil0", 16), med("matmul_private_P", "3.13t-gil0", 8)
    if x is not None and y is not None:
        emit("SmtMedT", x["median"], "{:.4f}"); emit("PEightMedT", y["median"], "{:.4f}")
    for n in (8, 16, 24):
        x = med("matmul_private_default", "3.13t-gil0", n)
        if x is not None:
            emit(f"DefMed{NAMES[n]}", x["median"], "{:.4f}"); emit(f"DefSpd{NAMES[n]}", x.speedup, "{:.2f}")
        put(f"DefSpdCi{NAMES[n]}", stat("matmul", MAT, "", "private", "speedup 3.13t-gil0 (N=1 vs N)", n), ci=True)
    # ---- E-cores ----
    for n in (2, 4, 8):
        put(f"EcoreSpd{NAMES[n]}", stat("matmul", MAT, E, "private", "speedup 3.13t-gil0 (N=1 vs N)", n))
    for key, base in [("Ten", "3.10"), ("Twelve", "3.12"), ("Thirteen", "3.13")]:
        put(f"EcorePen{key}", stat("matmul", MAT, E, "private", f"3.13t-gil0 vs {base} (time ratio)", 1))
    e, p_ = med("matmul_private_E", "3.13t-gil0", 1), med("matmul_private_P", "3.13t-gil0", 1)
    if e is not None and p_ is not None:
        emit("EOverPT", e["median"] / p_["median"], "{:.2f}")
    ratios = []
    for label in ["3.10", "3.12", "3.13", "3.13t-gil0", "3.13t-gil1"]:
        e, p_ = med("matmul_private_E", label, 1), med("matmul_private_P", label, 1)
        if e is not None and p_ is not None:
            ratios.append(e["median"] / p_["median"])
    if ratios:
        emit("EOverPMin", min(ratios), "{:.1f}"); emit("EOverPMax", max(ratios), "{:.1f}")
    # ---- fib ----
    for key, base in [("Ten", "3.10"), ("Twelve", "3.12"), ("Thirteen", "3.13")]:
        put(f"FibPen{key}", stat("fib", FIB, P, FIBM, f"3.13t-gil0 vs {base} (time ratio)", 1))
    put("FibTwelveVsTen", stat("fib", FIB, P, FIBM, "3.12 vs 3.10 (time ratio)", 1))
    put("FibThirteenVsTwelve", stat("fib", FIB, P, FIBM, "3.13 vs 3.12 (time ratio)", 1))
    for n in (2, 4, 8):
        put(f"FibSpd{NAMES[n]}", stat("fib", FIB, P, FIBM, "speedup 3.13t-gil0 (N=1 vs N)", n))
    put("FibPrivThirteenVsTwelve", stat("fib", FIB, P, "private", "3.13 vs 3.12 (time ratio)", 1), fmt="{:.2f}")
    for label, key in [("3.13t-gil0", "T"), ("3.13", "Thirteen"), ("3.12", "Twelve"), ("3.10", "Ten")]:
        put(f"FibShare{key}One", stat("fib", FIB, P, "shared vs private", f"{label}: shared / private (time ratio)", 1), fmt="{:.3f}")
    for n in (4, 8):
        x = med("fib_shared_P", "3.13t-gil0", n)
        if x is not None:
            emit(f"FibCv{NAMES[n]}", 100 * x["std"] / x["median"], "{:.0f}")
    x = med("matmul_private_P", "3.13t-gil0", 8)
    if x is not None:
        emit("MatCvEight", 100 * x["std"] / x["median"], "{:.0f}")
    # ---- sample sizes ----
    for src, key in [("matmul_private_P", "NprocMat"), ("matmul_shared_P", "NprocMatShared"),
                     ("fib_private_P", "NprocFib"),
                     ("matmul_private_E", "NprocE"), ("matmul_private_SMT", "NprocSmt"),
                     ("matmul_private_default", "NprocDef")]:
        x = s[s.source == src]
        if len(x):
            emit(key, int(x.n_proc.min()), "{}")
    open(a.out, "w").write("% generated by make_paper_numbers.py - do not edit\n" + "\n".join(out) + "\n")
    print(f"wrote {len(out)} macros to {a.out}")
    if missing:
        print("WARNING: not found in the stats file:", ", ".join(missing))


if __name__ == "__main__":
    main()
