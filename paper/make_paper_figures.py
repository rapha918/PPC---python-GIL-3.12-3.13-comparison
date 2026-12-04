#!/usr/bin/env python3
"""Make the paper figures (PDF, vector) from the final stats and summary CSVs.

Usage (from the project folder):
  python paper\\make_paper_figures.py --stats results\\final\\stats\\stats_results.csv ^
         --summary results\\final\\compare\\summary_all.csv --outdir paper\\figures
Needs pandas, numpy and matplotlib.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P = "0;2;4;6;8;10;12;14"
E = "16;17;18;19;20;21;22;23"
MAT, FIB = "n=240", "n=22,tasks=192"
COL = {"3.10": "tab:purple", "3.12": "tab:orange", "3.13": "tab:green",
       "3.13t-gil1": "tab:blue", "3.13t-gil0": "tab:red"}
NAME = {"3.10": "3.10", "3.12": "3.12", "3.13": "3.13", "3.13t-gil1": "3.13t (GIL on)",
        "3.13t-gil0": "3.13t (GIL off)"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42})


def load(a):
    r = pd.read_csv(a.stats, keep_default_na=False)
    s = pd.read_csv(a.summary, keep_default_na=False)
    for c in ["ratio", "ci_lo", "ci_hi", "threads"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    for c in ["median", "speedup", "threads", "std"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    return r, s


def curve(s, src, label):
    x = s[(s.source == src) & (s.label == label)].sort_values("threads")
    return x.threads.to_numpy(), x.speedup.to_numpy()


def spd_ci(r, wl, params, cpus, mode, n):
    x = r[(r.workload == wl) & (r.params == params) & (r.cpus == cpus) & (r["mode"] == mode)
          & (r.comparison == "speedup 3.13t-gil0 (N=1 vs N)") & (r.threads == n)]
    return None if x.empty else (x.iloc[0].ratio, x.iloc[0].ci_lo, x.iloc[0].ci_hi)


def fig_scaling(r, s, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.55))
    for lab in ["3.10", "3.12", "3.13", "3.13t-gil1", "3.13t-gil0"]:
        n, sp = curve(s, "matmul_private_P", lab)
        ax[0].plot(n, sp, marker="o", ms=3, lw=1.2, color=COL[lab], label=NAME[lab])
    ax[0].plot([1, 8], [1, 8], "k:", lw=0.8, label="ideal")
    ax[0].set(xlabel="threads N", ylabel="speedup vs own N=1", title="(a) matmul, P-cores, private data")
    ax[0].set_xticks([1, 2, 4, 8]); ax[0].legend(loc="upper left"); ax[0].grid(alpha=0.3)

    series = [("matmul_private_P", "3.13t-gil0", "P-cores, private", "tab:red", "-", "o"),
              ("matmul_shared_P", "3.13t-gil0", "P-cores, shared", "tab:red", "--", "s"),
              ("matmul_private_E", "3.13t-gil0", "E-cores, private", "tab:brown", "-", "^"),
              ("matmul_private_default", "3.13t-gil0", "unpinned, private", "tab:gray", "-", "D")]
    for src, lab, name, col, ls, mk in series:
        n, sp = curve(s, src, lab)
        ax[1].plot(n, sp, marker=mk, ms=3, lw=1.2, color=col, ls=ls, label=name)
    ax[1].plot([1, 24], [1, 24], "k:", lw=0.8, label="ideal")
    ax[1].set(xlabel="threads N", title="(b) 3.13t (GIL off): sharing and hybrid CPU")
    ax[1].set_xticks([1, 2, 4, 8, 16, 24]); ax[1].legend(loc="upper left"); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_scaling.pdf")
    plt.close(fig)


def fig_sharing(r, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for lab in ["3.10", "3.12", "3.13", "3.13t-gil1", "3.13t-gil0"]:
        x = r[(r.workload == "matmul") & (r.cpus == P) & (r["mode"] == "shared vs private")
              & (r.comparison == f"{lab}: shared / private (time ratio)")].sort_values("threads")
        if x.empty:
            continue
        ax.plot(x.threads, x.ratio, marker="o", ms=3, lw=1.2, color=COL[lab], label=NAME[lab])
        ax.fill_between(x.threads, x.ci_lo, x.ci_hi, color=COL[lab], alpha=0.2, lw=0)
    ax.axhline(1, color="k", lw=0.8)
    ax.set(xlabel="threads N", ylabel="time shared / time private",
           title="Cost of sharing the matrices (matmul)")
    ax.set_xticks([1, 2, 4, 8]); ax.grid(alpha=0.3); ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_sharing.pdf")
    plt.close(fig)


def fig_single(s, out):
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=False)
    for a, (src, title) in zip(ax, [("matmul_private_P", "matmul"), ("fib_shared_P", "fib")]):
        labs = ["3.10", "3.12", "3.13", "3.13t-gil1", "3.13t-gil0"]
        v = []
        for lab in labs:
            x = s[(s.source == src) & (s.label == lab) & (s.threads == 1)]
            v.append(float(x["median"].iloc[0]) if len(x) else np.nan)
        a.bar(range(len(labs)), v, color=[COL[l] for l in labs])
        for i, t in enumerate(v):
            a.text(i, t, f"{t:.2f}", ha="center", va="bottom", fontsize=5.5)
        a.set_xticks(range(len(labs)))
        a.set_xticklabels(["3.10", "3.12", "3.13", "3.13t\non", "3.13t\noff"], fontsize=5.5)
        a.set_title(title); a.set_ylim(0, np.nanmax(v) * 1.15); a.grid(alpha=0.3, axis="y")
    ax[0].set_ylabel("single-thread time (s)")
    fig.tight_layout()
    fig.savefig(out / "fig_single.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="results/final/stats/stats_results.csv")
    ap.add_argument("--summary", default="results/final/compare/summary_all.csv")
    ap.add_argument("--outdir", default="paper/figures")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    r, s = load(a)
    fig_scaling(r, s, out)
    fig_sharing(r, out)
    fig_single(s, out)
    print("wrote fig_scaling.pdf, fig_sharing.pdf, fig_single.pdf to", out)


if __name__ == "__main__":
    main()
