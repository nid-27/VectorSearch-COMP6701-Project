"""Figures for the exact-search and k-means results (reads results/*.csv, writes figures/*.png|pdf).

Run the benchmark scripts first:
    python -m scripts.bench_exact
    python -m scripts.bench_kmeans
    python -m scripts.plot_results
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Palette: first two categorical slots of a validated colour-blind-safe palette, plus
# neutral inks. Series are also distinguished by marker shape / line style (not colour alone).
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {
    "float32": dict(color=BLUE, marker="o", ls="-"),
    "float64": dict(color=ORANGE, marker="s", ls="--"),
    "k-means++": dict(color=BLUE, ls="-"),
    "random": dict(color=ORANGE, ls="--"),
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "lines.linewidth": 1.6, "lines.markersize": 5.5,
    })


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):  # PNG for slides, PDF (vector) for the LaTeX report
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


def end_label(ax, x, y, text) -> None:
    """Direct label at the end of a line (text in ink colour; the marker carries identity)."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)


def plot_exact(results: Path, out: Path) -> None:
    rows = read_csv(results / "exact_timing.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for dtype in ("float32", "float64"):
        r = sorted((x for x in rows if x["dtype"] == dtype), key=lambda x: int(x["N"]))
        if not r:
            continue
        n = np.array([int(x["N"]) for x in r])
        nq = np.array([int(x["n_queries"]) for x in r])
        med = np.array([float(x["query_median_s"]) for x in r]) / nq * 1e6
        q25 = np.array([float(x["query_q25_s"]) for x in r]) / nq * 1e6
        q75 = np.array([float(x["query_q75_s"]) for x in r]) / nq * 1e6
        st = STYLE[dtype]
        ax.errorbar(n, med, yerr=[med - q25, q75 - med], color=st["color"], marker=st["marker"],
                    ls=st["ls"], capsize=3, elinewidth=1, label=f"exact, {dtype}")
        end_label(ax, n[-1], med[-1], dtype)
    reps = rows[0]["repeats"]
    ax.set_xlabel("database size N (vectors)")
    ax.set_ylabel("query time per query (µs)")
    ax.set_title("Exact k-NN query time vs database size")
    ax.set_xlim(0, max(int(x["N"]) for x in rows) * 1.15)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    ax.text(0.99, 0.02, f"median of {reps} runs, bars = IQR; 100 queries, k={rows[0]['k']}",
            transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    save(fig, out, "exact_query_time_vs_N")


def plot_curves(results: Path, out: Path) -> None:
    rows = read_csv(results / "kmeans_curves.csv")
    runs = defaultdict(list)
    for r in rows:
        runs[(r["init"], int(r["seed"]))].append((int(r["iteration"]), float(r["mse_per_vector"])))
    k, n, sub = rows[0]["k"], rows[0]["n"], rows[0]["subspace"]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for ax, zoom in zip(axes, (False, True)):
        for init in ("k-means++", "random"):
            curves = [np.array(v) for (i, _), v in sorted(runs.items()) if i == init]
            st = STYLE[init]
            for j, c in enumerate(curves):
                ax.plot(c[:, 0], c[:, 1], color=st["color"], ls=st["ls"], lw=1.0, alpha=0.8,
                        label=f"{init} init ({len(curves)} seeds)" if j == 0 else None)
        ax.set_xlabel("iteration (0 = after initialisation)")
        ax.set_ylabel("inertia / n  (mean squared error)")
        if zoom:
            ax.set_xlim(5, None)
            tail = [v for c in runs.values() for it, v in c if it >= 5]
            ax.set_ylim(min(tail) * 0.995, max(tail) * 1.005)
            ax.set_title("Zoom: iteration ≥ 5")
        else:
            ax.set_title(f"Inertia per iteration (k={k}, n={n}, sub-space {sub})")
            ax.legend(loc="upper right")
    save(fig, out, "kmeans_inertia_vs_iter")


def plot_kmeans_time(results: Path, out: Path) -> None:
    rows = read_csv(results / "kmeans_timing.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for ax, (exp, key, xlabel) in zip(axes, (("time_vs_k", "k", "number of centroids k"),
                                             ("time_vs_n", "n", "training vectors n"))):
        r = sorted((x for x in rows if x["experiment"] == exp), key=lambda x: int(x[key]))
        xs = np.array([int(x[key]) for x in r])
        med = np.array([float(x["median_s"]) for x in r]) * 1e3
        q25 = np.array([float(x["q25_s"]) for x in r]) * 1e3
        q75 = np.array([float(x["q75_s"]) for x in r]) * 1e3
        ax.errorbar(xs, med, yerr=[med - q25, q75 - med], color=BLUE, marker="o", capsize=3,
                    elinewidth=1)
        for xv, yv, x in zip(xs, med, r):
            ax.annotate(f"{x['n_iter_run']} it", (xv, yv), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7, color=INK2)
        fixed = (f"n={r[0]['n']}, d={r[0]['dim']}" if key == "k"
                 else f"k={r[0]['k']}, d={r[0]['dim']}")
        ax.set_title(f"Training time vs {key} ({fixed})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("training time (ms)")
        ax.set_xlim(0, xs.max() * 1.1)
        ax.set_ylim(0, med.max() * 1.2)
    fig.suptitle("k-means training time (one 16-dim sub-space of SIFT10K)",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.text(0.99, -0.04, f"median of {rows[0]['repeats']} runs (bars = IQR); k-means++ init, "
             f"max {rows[0]['max_iter']} iterations, tol={rows[0]['tol']}; label = iterations run",
             ha="right", fontsize=7, color=INK2)
    save(fig, out, "kmeans_time")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args(argv)
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_exact(results, out)
    plot_curves(results, out)
    plot_kmeans_time(results, out)


if __name__ == "__main__":
    main()
