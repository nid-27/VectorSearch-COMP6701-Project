"""Generate PQ accuracy, speed, and memory comparison plots.

Usage:
    python -m scripts.plot_pq_results
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_FILE = Path("results/pq_comparison.csv")
FIGURES_DIR = Path("figures")


def load_results(path: Path) -> list[dict]:
    """Load benchmark results from CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The benchmark CSV contains no results.")

    numeric_fields = [
        "N",
        "m",
        "recall_at_k",
        "pq_index_median_s",
        "pq_query_median_s",
        "pq_per_query_median_us",
        "pq_total_bytes",
        "exact_index_median_s",
        "exact_query_median_s",
        "exact_per_query_median_us",
        "exact_total_bytes",
    ]

    for row in rows:
        for field in numeric_fields:
            row[field] = float(row[field])

    return sorted(rows, key=lambda r: (r["N"], r["m"]))


def save_plot(fig, filename: str) -> None:
    """Save a figure in PNG and PDF formats."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{filename}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{filename}.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {filename}.png and {filename}.pdf")


def plot_recall_vs_n(rows: list[dict]) -> None:
    """Plot Recall@10 against database size for each m."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ms = sorted({r["m"] for r in rows})

    for m in ms:
        data = [r for r in rows if r["m"] == m]
        ax.plot(
            [r["N"] for r in data],
            [r["recall_at_k"] for r in data],
            marker="o",
            linewidth=2,
            label=f"m = {int(m)}",
        )

    ax.set_title("Recall@10 vs Database Size")
    ax.set_xlabel("Database size (N)")
    ax.set_ylabel("Recall@10")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Subquantizers")

    save_plot(fig, "pq_recall_vs_database_size")


def plot_recall_vs_m(rows: list[dict]) -> None:
    """Plot Recall@10 against number of subquantizers for each N."""
    fig, ax = plt.subplots(figsize=(8, 5))

    sizes = sorted({r["N"] for r in rows})

    for n in sizes:
        data = sorted(
            [r for r in rows if r["N"] == n],
            key=lambda r: r["m"],
        )
        ax.plot(
            [r["m"] for r in data],
            [r["recall_at_k"] for r in data],
            marker="o",
            linewidth=2,
            label=f"N = {int(n):,}",
        )

    ax.set_title("Recall@10 vs Number of Subquantizers")
    ax.set_xlabel("Number of subquantizers (m)")
    ax.set_ylabel("Recall@10")
    ax.set_ylim(0, 1)
    ax.set_xticks(sorted({r["m"] for r in rows}))
    ax.grid(True, alpha=0.3)
    ax.legend(title="Database size")

    save_plot(fig, "pq_recall_vs_subquantizers")


def plot_query_time(rows: list[dict]) -> None:
    """Compare exact and PQ query time."""
    fig, ax = plt.subplots(figsize=(9, 5))

    ns = sorted({r["N"] for r in rows})
    ms = sorted({r["m"] for r in rows})

    exact = [
        next(r for r in rows if r["N"] == n)["exact_per_query_median_us"] for n in ns
    ]

    ax.plot(
        ns,
        exact,
        marker="o",
        linewidth=2.5,
        label="Exact search",
    )

    for m in ms:
        data = sorted(
            [r for r in rows if r["m"] == m],
            key=lambda r: r["N"],
        )
        ax.plot(
            [r["N"] for r in data],
            [r["pq_per_query_median_us"] for r in data],
            marker="s",
            linewidth=2,
            label=f"PQ (m={int(m)})",
        )

    ax.set_title("Query Time: Exact vs Product Quantization")
    ax.set_xlabel("Database size (N)")
    ax.set_ylabel("Median query time (microseconds/query)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_plot(fig, "pq_query_time_comparison")


def plot_indexing_time(rows: list[dict]) -> None:
    """Compare exact and PQ indexing time."""
    fig, ax = plt.subplots(figsize=(9, 5))

    ns = sorted({r["N"] for r in rows})
    ms = sorted({r["m"] for r in rows})

    exact = [next(r for r in rows if r["N"] == n)["exact_index_median_s"] for n in ns]

    ax.plot(
        ns,
        exact,
        marker="o",
        linewidth=2.5,
        label="Exact indexing",
    )

    for m in ms:
        data = sorted(
            [r for r in rows if r["m"] == m],
            key=lambda r: r["N"],
        )
        ax.plot(
            [r["N"] for r in data],
            [r["pq_index_median_s"] for r in data],
            marker="s",
            linewidth=2,
            label=f"PQ (m={int(m)})",
        )

    ax.set_title("Indexing Time: Exact vs Product Quantization")
    ax.set_xlabel("Database size (N)")
    ax.set_ylabel("Median indexing time (seconds)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_plot(fig, "pq_indexing_time_comparison")


def plot_memory(rows: list[dict]) -> None:
    """Compare exact and PQ persistent index storage."""
    fig, ax = plt.subplots(figsize=(9, 5))

    ns = sorted({r["N"] for r in rows})
    ms = sorted({r["m"] for r in rows})

    exact = [
        next(r for r in rows if r["N"] == n)["exact_total_bytes"] / (1024**2)
        for n in ns
    ]

    ax.plot(
        ns,
        exact,
        marker="o",
        linewidth=2.5,
        label="Exact index",
    )

    for m in ms:
        data = sorted(
            [r for r in rows if r["m"] == m],
            key=lambda r: r["N"],
        )
        ax.plot(
            [r["N"] for r in data],
            [r["pq_total_bytes"] / (1024**2) for r in data],
            marker="s",
            linewidth=2,
            label=f"PQ (m={int(m)})",
        )

    ax.set_title("Stored Index Memory: Exact vs Product Quantization")
    ax.set_xlabel("Database size (N)")
    ax.set_ylabel("Stored memory (MiB)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_plot(fig, "pq_memory_comparison")


def plot_recall_vs_memory(rows: list[dict]) -> None:
    """Show the accuracy-memory trade-off for every configuration."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ms = sorted({r["m"] for r in rows})

    for m in ms:
        data = [r for r in rows if r["m"] == m]
        ax.scatter(
            [r["pq_total_bytes"] / 1024 for r in data],
            [r["recall_at_k"] for r in data],
            s=65,
            label=f"m = {int(m)}",
        )

        for r in data:
            ax.annotate(
                f"N={int(r['N']):,}",
                (
                    r["pq_total_bytes"] / 1024,
                    r["recall_at_k"],
                ),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )

    ax.set_title("Accuracy-Memory Trade-off")
    ax.set_xlabel("PQ index memory (KiB)")
    ax.set_ylabel("Recall@10")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Subquantizers")

    save_plot(fig, "pq_accuracy_memory_tradeoff")


def main() -> None:
    rows = load_results(RESULTS_FILE)

    expected = 16
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} configurations, found {len(rows)}.")

    print(f"Loaded {len(rows)} benchmark configurations.")

    plot_recall_vs_n(rows)
    plot_recall_vs_m(rows)
    plot_query_time(rows)
    plot_indexing_time(rows)
    plot_memory(rows)
    plot_recall_vs_memory(rows)

    print(f"\nAll graphs saved in: {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    main()
