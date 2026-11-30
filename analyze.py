#!/usr/bin/env python3
"""Analysis of a run_experiments.py CSV.

Usage: python3 analyze.py results/grid1.csv [--outdir results/analysis]

Outputs (in --outdir):
  summary.csv        per (label, N): n, n_processes, median, IQR, mean, std, speedup, efficiency
  comparisons.csv    pairwise tests (Mann-Whitney U, Cliff's delta, ratio of medians + bootstrap CI)
  fig_speedup.png    self-baseline speedup vs N (with ideal line) + efficiency
  fig_boxplots.png   time distributions per N, one panel per configuration
  fig_abs_time.png   median wall-clock time vs N for every configuration

Important: repetitions inside one process share state (caches, scheduling luck),
so they are not fully independent. `n_processes` (= number of blocks) is the
number of truly independent runs. Use many blocks for the final study.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

RNG = np.random.default_rng(0)


def cliffs_delta(x, y):
    """P(x > y) - P(x < y); in [-1, 1]. Equals the rank-biserial correlation."""
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def boot_ratio_ci(x, y, n_boot=10000, alpha=0.05):
    """Ratio median(x)/median(y) with a percentile bootstrap CI."""
    x, y = np.asarray(x), np.asarray(y)
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        ratios[b] = (np.median(RNG.choice(x, len(x))) /
                     np.median(RNG.choice(y, len(y))))
    lo, hi = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return np.median(x) / np.median(y), lo, hi


def compare(df, a, b, label_a, label_b, n):
    x = df[(df.label == label_a) & (df.threads == n)].seconds.to_numpy()
    y = df[(df.label == label_b) & (df.threads == n)].seconds.to_numpy()
    res = mannwhitneyu(x, y, alternative="two-sided")
    ratio, lo, hi = boot_ratio_ci(x, y)
    return {
        "question": f"{label_a} vs {label_b}", "threads": n,
        "n_a": len(x), "n_b": len(y),
        "median_a_s": np.median(x), "median_b_s": np.median(y),
        "ratio_a_over_b": ratio, "ratio_ci95_lo": lo, "ratio_ci95_hi": hi,
        "mannwhitney_U": res.statistic, "p_value": res.pvalue,
        "cliffs_delta": cliffs_delta(x, y),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--outdir", default="results/analysis")
    ap.add_argument("--baseline", default="3.12",
                    help="label whose N=1 median is the 'practical' reference")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    is_canary = df.label.str.startswith("canary-")
    canary = df[is_canary].copy()
    df = df[~is_canary].copy()
    labels = list(dict.fromkeys(df.label))  # keep file order
    threads = sorted(df.threads.unique())

    # ---- summary table --------------------------------------------------
    g = df.groupby(["label", "threads"]).seconds
    s = g.agg(n="count", median="median", mean="mean", std="std").reset_index()
    s["iqr"] = (g.quantile(0.75) - g.quantile(0.25)).to_numpy()
    s["n_processes"] = df.groupby(["label", "threads"]).block.nunique().to_numpy()
    t1 = s[s.threads == 1].set_index("label")["median"]
    s["speedup"] = s.apply(lambda r: t1[r.label] / r["median"], axis=1)
    s["efficiency"] = s.speedup / s.threads
    if args.baseline in t1.index:
        s["speedup_vs_" + args.baseline + "_N1"] = t1[args.baseline] / s["median"]
    s.round(5).to_csv(out / "summary.csv", index=False)
    print(s.round(4).to_string(index=False))

    # ---- pairwise comparisons ------------------------------------------
    rows = []
    pairs = [("3.13t-gil0", "3.13"), ("3.13t-gil0", "3.12"), ("3.13t-gil0", "3.10"),
             ("3.13t-gil1", "3.13t-gil0"), ("3.13", "3.12"), ("3.12", "3.10"), ("3.13", "3.10")]
    for la, lb in pairs:
        if la in labels and lb in labels:
            for n in threads:
                rows.append(compare(df, None, None, la, lb, n))
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparisons.csv", index=False)

    # ---- figures ---------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for lab in labels:
        d = s[s.label == lab]
        ax[0].plot(d.threads, d.speedup, marker="o", label=lab)
        ax[1].plot(d.threads, d.efficiency, marker="o", label=lab)
    ax[0].plot(threads, threads, "k--", lw=1, label="ideal")
    ax[0].set(xlabel="threads N", ylabel="speedup  T(1)/T(N)", title="Speedup (own N=1 baseline)")
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[1].set(xlabel="threads N", ylabel="efficiency  S/N", title="Parallel efficiency")
    for a in ax:
        a.set_xticks(threads)
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "fig_speedup.png", dpi=150)

    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for a, lab in zip(axes, labels):
        data = [df[(df.label == lab) & (df.threads == n)].seconds for n in threads]
        a.boxplot(data, tick_labels=[str(n) for n in threads])
        a.set(title=lab, xlabel="threads N")
        a.set_yscale("log")
        a.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("wall-clock time (s, log)")
    fig.tight_layout()
    fig.savefig(out / "fig_boxplots.png", dpi=150)

    fig, a = plt.subplots(figsize=(6, 4))
    for lab in labels:
        d = s[s.label == lab]
        a.plot(d.threads, d["median"], marker="o", label=lab)
    a.set(xlabel="threads N", ylabel="median wall-clock time (s, log)", title="Absolute time")
    a.set_xticks(threads)
    a.set_yscale("log")
    a.grid(alpha=0.3, which="both")
    a.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_abs_time.png", dpi=150)

    if len(comp):
        print("\nComparisons (N=1 shown; full table in comparisons.csv):")
        print(comp[comp.threads == 1].round(5).to_string(index=False))
    if len(canary):
        canary["run"] = (canary.rep == 0).cumsum()  # one run = consecutive reps from rep 0
        runs = canary.groupby("run").seconds.median()
        runs.to_csv(out / "canary.csv")
        fig, a = plt.subplots(figsize=(6, 3.5))
        a.plot(runs.index, runs.values, marker="o")
        a.set(xlabel="canary run (chronological)", ylabel="median time (s)",
              title="Canary: drift of the environment during the grid")
        a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_canary.png", dpi=150)
        print(f"\nCanary: {len(runs)} runs, first {runs.iloc[0]:.4f}s, last {runs.iloc[-1]:.4f}s, "
              f"max/min = {runs.max() / runs.min():.2f}  (>1.05 suggests the environment drifted)")

    print(f"\nWrote results to {out}/")


if __name__ == "__main__":
    main()
