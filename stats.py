#!/usr/bin/env python3
"""Statistical comparisons for the paper, using the PROCESS as the unit of analysis.

Usage:
  python stats.py results\\final\\*.csv [--outdir results\\final\\stats] [--cpus-mask 0;2;4;6;8;10;12;14]

Why per-process medians: repetitions inside one process share state (caches, thread placement),
so they are not independent. Each cell (workload, params, data mode, CPU mask, interpreter, N)
is reduced to one median per process (= per block), and tests use those values, so n = number of
blocks. With n processes per group the smallest possible two-sided exact Mann-Whitney p-value is
2 / C(2n, n): 0.10 for n=3, 0.008 for n=5, 0.0002 for n=8. Column `min_possible_p` shows it.

Comparisons (inside one workload/params/mode/mask):
  * "A vs B": time of A over time of B at every N (ratio < 1 means A is faster)
  * "speedup": time at N=1 over time at N, per interpreter (the speedup itself, with a CI)
  * "shared vs private": same interpreter and N, time with shared data over time with private data
For every comparison: median ratio with a 95% bootstrap CI (resampling processes), Mann-Whitney U,
exact two-sided p, Cliff's delta as effect size (-1..1; +/-1 = complete separation), and a
Holm-adjusted p computed WITHIN each experiment (workload, params, data mode, CPU mask), i.e. one
family of tests per grid. `family_size` is the number of tests in that family. A correction over
more tests needs smaller p: with n processes per group the smallest Holm-adjusted p is
family_size * 2 / C(2n, n). If that is >= 0.05 the corrected test cannot be significant, so for
that experiment rely on the ratio and its bootstrap CI (the main evidence) and Cliff's delta.

Outputs: stats_results.csv, stats_table.tex (main rows for the chosen mask), printed summary.
"""
import argparse
import glob
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu



def load(paths):
    """Read result CSVs (old and new column layouts), drop canary rows, add helper columns.
    Same logic as compare.load, copied here so stats.py does not need matplotlib."""
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        d["source"] = Path(p).stem
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[~d.label.str.startswith("canary")].copy()
    for col, default in [("workload", None), ("params", None), ("cpus", ""), ("private_data", False)]:
        if col not in d:
            d[col] = default
    d["workload"] = d.workload.fillna("matmul")
    d["params"] = d.params.fillna("n=" + d["size"].astype(str))
    d.loc[d.workload == "matmul", "params"] = "n=" + d["size"].astype(str)
    d["cpus"] = d.cpus.fillna("").astype(str)
    d["private"] = d.private_data.astype(str).str.lower().eq("true")
    return d

RNG = np.random.default_rng(0)
NBOOT = 10000
PAIRS = [("3.13t-gil0", "3.10"), ("3.13t-gil0", "3.12"), ("3.13t-gil0", "3.13"),
         ("3.13t-gil1", "3.13t-gil0"), ("3.12", "3.10"), ("3.13", "3.12"), ("3.13", "3.10")]


def compare_arrays(x, y):
    res = mannwhitneyu(x, y, alternative="two-sided")
    bx = RNG.integers(0, len(x), (NBOOT, len(x)))
    by = RNG.integers(0, len(y), (NBOOT, len(y)))
    ratios = np.median(x[bx], axis=1) / np.median(y[by], axis=1)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {
        "n_x": len(x), "n_y": len(y),
        "median_x": float(np.median(x)), "median_y": float(np.median(y)),
        "ratio": float(np.median(x) / np.median(y)), "ci_lo": float(lo), "ci_hi": float(hi),
        "U": float(res.statistic), "p": float(res.pvalue),
        "cliffs_delta": float(2 * res.statistic / (len(x) * len(y)) - 1),
        "min_possible_p": 2 / comb(len(x) + len(y), len(x)),
    }


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def build_cells(d):
    pm = (d.groupby(["workload", "params", "private", "cpus", "label", "threads", "source", "block"])
           .seconds.median().rename("t").reset_index())
    cells = {}
    for (wl, params, priv, cpus, label, n), g in pm.groupby(
            ["workload", "params", "private", "cpus", "label", "threads"]):
        cells[(wl, params, bool(priv), cpus, label, int(n))] = g.t.to_numpy()
        if g.source.nunique() > 1:
            print(f"note: {wl} {params} private={priv} {label} N={n} pools {g.source.nunique()} files")
    return cells


def all_rows(cells):
    rows = []
    groups = sorted({k[:4] for k in cells})
    for wl, params, priv, cpus in groups:
        base = {"workload": wl, "params": params, "cpus": cpus}
        labels = sorted({k[4] for k in cells if k[:4] == (wl, params, priv, cpus)})
        threads = sorted({k[5] for k in cells if k[:4] == (wl, params, priv, cpus)})
        get = lambda lab, n, pv=priv: cells.get((wl, params, pv, cpus, lab, n))
        mode = "private" if priv else "shared"
        for n in threads:
            for a, b in PAIRS:
                x, y = get(a, n), get(b, n)
                if x is not None and y is not None and len(x) > 1 and len(y) > 1:
                    rows.append({**base, "mode": mode, "comparison": f"{a} vs {b} (time ratio)",
                                 "threads": n, **compare_arrays(x, y)})
        for lab in labels:
            x1 = get(lab, 1)
            for n in threads:
                xn = get(lab, n)
                if n > 1 and x1 is not None and xn is not None and len(x1) > 1 and len(xn) > 1:
                    rows.append({**base, "mode": mode, "comparison": f"speedup {lab} (N=1 vs N)",
                                 "threads": n, **compare_arrays(x1, xn)})
        if priv:  # sharing effect: shared over private, same interpreter and N
            for lab in labels:
                for n in threads:
                    xs, yp = get(lab, n, False), get(lab, n, True)
                    if xs is not None and yp is not None and len(xs) > 1 and len(yp) > 1:
                        rows.append({**base, "mode": "shared vs private",
                                     "comparison": f"{lab}: shared / private (time ratio)",
                                     "threads": n, **compare_arrays(xs, yp)})
    return rows


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_latex(res, mask, path):
    sel = res[(res["cpus"] == mask) & (res["mode"] == "private") & (res["workload"] == "matmul")]  # res.mode is a DataFrame method
    pen = sel[sel.comparison.str.startswith("3.13t-gil0 vs") & (sel.threads == 1)]
    top = sel.threads.max() if len(sel) else 1
    spd = sel[sel.comparison.str.startswith("speedup 3.13t-gil0") & (sel.threads == top)]
    lines = [r"\begin{tabular}{@{}llrcrr@{}}", r"\toprule",
             r"Comparison & N & ratio & 95\% CI & Cliff's $\delta$ & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for _, r in pd.concat([pen, spd]).iterrows():
        name = r.comparison.replace(" (time ratio)", "").replace(" (N=1 vs N)", "")
        lines.append(f"{name} & {int(r.threads)} & {r.ratio:.2f} & [{r.ci_lo:.2f}, {r.ci_hi:.2f}] & "
                     f"{r.cliffs_delta:+.2f} & {fmt_p(r.p_holm)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--outdir", default="results/stats")
    ap.add_argument("--cpus-mask", default="0;2;4;6;8;10;12;14",
                    help="CPU mask (as stored in the CSV) used for the LaTeX table")
    a = ap.parse_args()
    paths = []
    for pat in a.csv:  # PowerShell does not expand wildcards for native programs
        paths += sorted(glob.glob(pat)) or [pat]
    d = load(paths)
    cells = build_cells(d)
    res = pd.DataFrame(all_rows(cells))
    if res.empty:
        raise SystemExit("No comparable cells found (need at least 2 processes per cell).")
    fam = ["workload", "params", "cpus", "mode"]
    res["family_size"] = res.groupby(fam).p.transform("size")
    res["p_holm"] = res.groupby(fam).p.transform(lambda s: pd.Series(holm(s.to_numpy()), index=s.index))
    res["holm_can_be_significant"] = res.min_possible_p * res.family_size < 0.05
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    res.round(6).to_csv(out / "stats_results.csv", index=False)
    write_latex(res, a.cpus_mask, out / "stats_table.tex")

    blocked = res[~res.holm_can_be_significant].groupby(fam).size()
    if len(blocked):
        print("NOTE: after Holm correction no test can be significant in these experiments "
              "(too few processes for the number of tests); use the ratio CIs and Cliff's delta there:")
        print(blocked.rename("tests").to_string())
    small = sorted({(r.n_x, r.n_y) for r in res.itertuples() if min(r.n_x, r.n_y) < 5})
    print(f"{len(res)} tests from {d.source.nunique()} files.")
    if small:
        print(f"WARNING: groups with fewer than 5 processes {small}: p < 0.05 may be impossible "
              f"there (see min_possible_p). Collect more blocks for those cells.")
    show = res[(res.threads == res.threads.max()) | (res.threads == 1)]
    cols = ["workload", "params", "mode", "comparison", "threads", "n_x", "ratio", "ci_lo", "ci_hi",
            "cliffs_delta", "p", "p_holm"]
    print(show[cols].round(4).to_string(index=False, max_rows=60))
    print(f"\nWrote {out}/stats_results.csv and stats_table.tex")


if __name__ == "__main__":
    main()
