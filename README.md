# CPython 3.13 Free-Threaded Benchmark

Programação Paralela e Concorrente FCUL
Rafael Matias 61847


Empirical comparison of CPython 3.10, 3.12, 3.13 and free-threaded CPython 3.13
with the GIL enabled and disabled. The study measures pure-Python CPU workloads
on an Intel Core i7-13700 under Windows 11.

## Requirements

- Windows 11
- PowerShell
- [uv](https://docs.astral.sh/uv/)
- Python packages required for analysis: `numpy`, `pandas`, `scipy`, `matplotlib`
- A LaTeX distribution if regenerating `paper/paper.pdf`

Install the tested Python interpreters:

```powershell
uv python install 3.10 3.12 3.13 3.13t
```

Install analysis dependencies as a `uv` temporary environment:

```powershell
uv run --no-project --with numpy --with pandas --with scipy --with matplotlib python -V
```

## Run the benchmarks

Run the final collection script from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_final.ps1
```

Useful options:

```powershell
# Half the benchmark blocks
powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Scale 0.5

# Core P-core, thread-count and single-thread grids only
powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Tier 1

# Core grids plus hybrid-core and Fibonacci grids
powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Tier 2
```

The script resumes completed grids using `results\final\*.csv.done`.

## Analyse results

Generate summary files and plots:

```powershell
uv run --no-project --with pandas --with matplotlib python compare.py results\final\*.csv --outdir results\final\compare
```

Generate statistical comparisons and the LaTeX table:

```powershell
uv run --no-project --with pandas --with scipy --with numpy python stats.py results\final\*.csv --outdir results\final\stats
```

## Build the paper

From the `paper` directory:

```powershell
cd paper
python make_paper_numbers.py
python make_paper_figures.py
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

## Repository layout

- `bench.py`: pure-Python matrix-multiplication workload.
- `bench_workloads.py`: Fibonacci and lock-contention workloads.
- `run_experiments.py`: shuffled experiment grid and CSV output.
- `run_final.ps1`: resumable final data collection.
- `compare.py`: descriptive summaries and plots.
- `stats.py`: bootstrap confidence intervals and hypothesis tests.
- `paper/`: LaTeX source and generated paper artifacts.
- `results/final/`: raw samples, metadata and final analyses.
