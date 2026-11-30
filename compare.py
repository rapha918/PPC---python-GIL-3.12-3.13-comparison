#!/usr/bin/env python3
"""Compare many result CSVs (several workloads, shared vs private data, contention levels).

Usage:
  python compare.py results\\p_cores.csv results\\p_cores_private_all.csv results\\fib_shared.csv ...
                    [--outdir results\\compare] [--cpus-mask 0;2;4;6;8;10;12;14]

Each CSV is one `run_experiments.py` invocation. Workload, parameters, data mode (shared or
private) and CPU mask are read from the CSV columns (older files without them are treated
as the matmul workload, shared data unless private_data says otherwise). Canary rows are
ignored. Cells are medians over all repetitions; `n_proc` is the number of independent
processes (blocks) behind a cell, which is the honest sample size.

Outputs (in --outdir):
  summary_all.csv       one row per (source, workload, params, mode, mask, label, N)
  fig_speedup.png       speedup vs N per workload, shared (dashed) vs private (solid)
  fig_contention.png    lock workload: time(with lock)/time(private) vs work per item
  fig_penalty.png       single-thread slowdown of free-threaded 3.13 per workload
"""
import argparse
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS = ["source", "workload", "params", "private", "cpus", "label"]
COLORS = {"3.10": "tab:purple", "3.12": "tab:orange", "3.13": "tab:green",
          "3.13t-gil1": "tab:blue", "3.13t-gil0": "tab:red"}


def load(paths):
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


def summarize(d):
    g = d.groupby(KEYS + ["threads"]).agg(
        n=("seconds", "count"), n_proc=("block", "nunique"),
        median=("seconds", "median"), std=("seconds", "std"),
        q1=("seconds", lambda x: x.quantile(0.25)), q3=("seconds", lambda x: x.quantile(0.75)),
    ).reset_index()
    g["iqr"] = g.q3 - g.q1
    g = g.drop(columns=["q1", "q3"])
    t1 = g[g.threads == 1].set_index(KEYS)["median"]
    g["speedup"] = [t1.get(tuple(r[k] for k in KEYS), np.nan) / r["median"] for _, r in g.iterrows()]
    g["efficiency"] = g.speedup / g.threads
    return g


def panel_order(p):
    wl, params = p
    m = re.search(r"work=(\d+)", params)
    return (["matmul", "fib", "lock"].index(wl) if wl in ["matmul", "fib", "lock"] else 9,
            int(m.group(1)) if m else 0)


def fig_speedup(s, outdir, mask):
    s = s[(s.cpus == mask) | (mask == "any")]
    panels = sorted({(w, p) for w, p in zip(s.workload, s.params)}, key=panel_order)
    if not panels:
        print("fig_speedup: no data for this CPU mask")
        return
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (wl, params) in zip(axes.flat, panels):
        d = s[(s.workload == wl) & (s.params == params)]
        multi = d.groupby(["label", "private"]).source.nunique().max() > 1  # only tag if ambiguous
        for (src, label, priv), g in d.groupby(["source", "label", "private"]):
            if label not in ("3.10", "3.12", "3.13t-gil0"):
                continue
            g = g.sort_values("threads")
            name = f"{label}, {'private' if priv else 'shared'}" + (f" [{src}]" if multi else "")
            ax.plot(g.threads, g.speedup, marker="o", color=COLORS[label],
                    ls="-" if priv else "--", label=name)
        mx = d.threads.max()
        ax.plot([1, mx], [1, mx], "k:", lw=1, label="ideal")
        ax.set(title=f"{wl} ({params})", xlabel="threads N", ylabel="speedup vs own N=1")
        ax.set_xticks(sorted(d.threads.unique()))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "fig_speedup.png", dpi=150)


def fig_contention(s, outdir, mask):
    s = s[((s.cpus == mask) | (mask == "any")) & (s.workload == "lock")].copy()
    if s.empty:
        print("fig_contention: no lock data for this CPU mask")
        return
    s["work"] = s.params.str.extract(r"work=(\d+)")[0].astype(int)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, n, style in [("3.13t-gil0", 2, ":"), ("3.13t-gil0", 4, "-."), ("3.13t-gil0", 8, "-"),
                            ("3.12", 8, "--"), ("3.10", 8, "-.")]:
        pts = []
        for work, g in s[(s.label == label) & (s.threads == n)].groupby("work"):
            sh = g[~g.private]["median"]
            pr = g[g.private]["median"]
            if len(sh) and len(pr):
                pts.append((work, sh.iloc[0] / pr.iloc[0]))
        if pts:
            pts.sort()
            ax.plot(*zip(*pts), marker="o", color=COLORS[label], ls=style, label=f"{label}, N={n}")
    ax.axhline(1, color="k", lw=1)
    ax.set(xscale="log", yscale="log", xlabel="work per item (arithmetic iterations)",
           ylabel="time with lock / time without lock",
           title="Cost of the shared lock vs how often it is taken")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig_contention.png", dpi=150)


def short_label(wl, params):
    m = re.search(r"work=(\d+)", params)
    return f"{wl}\nwork={m.group(1)}" if m else wl


def fig_penalty(s, outdir, mask):
    s = s[(s.cpus == mask) | (mask == "any")]
    s1 = s[s.threads == 1]
    rows = []
    for (wl, params), d in s1.groupby(["workload", "params"]):
        for src, e in d.groupby("source"):
            mode_priv = e[e.private] if e.private.any() else e  # no-sharing mode if available
            med = mode_priv.set_index("label")["median"]
            if "3.13t-gil0" in med and "3.10" in med:
                rows.append((wl, params, "vs 3.10", med["3.13t-gil0"] / med["3.10"]))
            if "3.13t-gil0" in med and "3.12" in med:
                rows.append((wl, params, "vs 3.12", med["3.13t-gil0"] / med["3.12"]))
            if "3.13t-gil0" in med and "3.13" in med:
                rows.append((wl, params, "vs 3.13", med["3.13t-gil0"] / med["3.13"]))
    if not rows:
        print("fig_penalty: no pairs found")
        return
    t = pd.DataFrame(rows, columns=["wl", "params", "ref", "ratio"])
    t = t.groupby(["wl", "params", "ref"]).ratio.median().unstack()
    t = t.loc[sorted(t.index, key=panel_order)]
    t.index = [short_label(w, p) for w, p in t.index]
    colors = {"vs 3.10": "tab:purple", "vs 3.12": "tab:orange", "vs 3.13": "tab:green"}
    ax = t.plot.bar(figsize=(max(6, 1.3 * len(t) + 2), 4), rot=0, color=[colors[c] for c in t.columns])
    ax.axhline(1, color="k", lw=1)
    ax.set(ylabel="single-thread time: free-threaded 3.13 / reference",
           title="Single-thread slowdown of the free-threaded build (no-sharing mode)", xlabel="")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(title="reference")
    plt.tight_layout()
    plt.savefig(outdir / "fig_penalty.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--outdir", default="results/compare")
    ap.add_argument("--cpus-mask", default="0;2;4;6;8;10;12;14",
                    help="only use runs pinned to this mask, as stored in the CSV ('any' = all)")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for pat in a.csv:  # PowerShell does not expand wildcards for native programs, so do it here
        paths += sorted(glob.glob(pat)) or [pat]
    d = load(paths)
    s = summarize(d)
    s.round(5).to_csv(out / "summary_all.csv", index=False)
    fig_speedup(s, out, a.cpus_mask)
    fig_contention(s, out, a.cpus_mask)
    fig_penalty(s, out, a.cpus_mask)
    print(f"{len(d)} samples from {d.source.nunique()} files; cells with n_proc < 3: "
          f"{int((s.n_proc < 3).sum())}")
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()
