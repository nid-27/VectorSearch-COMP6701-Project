"""Generate report-ready visualizations for the current PQ benchmark results.

Run from the repository root:
    python -m scripts.visualize_pq

The script reads results/k16/pq_comparison.csv, results/k64/pq_comparison.csv,
and results/k256/pq_comparison.csv when available. If those files are absent,
it falls back to results/pq_comparison.csv.
It writes five PNG and PDF figures into figures/ by default.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {
    "N",
    "m",
    "n_centroids",
    "recall_at_k",
    "pq_index_median_s",
    "pq_per_query_median_us",
    "pq_total_bytes",
    "exact_per_query_median_us",
}


def read_rows(results_dir: Path) -> list[dict]:
    """Read per-centroid CSVs, or the aggregate CSV as a fallback."""
    per_k_files = [
        results_dir / f"k{k}" / "pq_comparison.csv" for k in (16, 64, 256)
    ]
    available = [path for path in per_k_files if path.is_file()]
    files = available or [results_dir / "pq_comparison.csv"]

    rows: list[dict] = []
    for path in files:
        if not path.is_file():
            continue
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{path} is missing required columns: {', '.join(sorted(missing))}"
                )
            for row in reader:
                try:
                    item = {
                        "N": int(row["N"]),
                        "M": int(row["m"]),
                        "centroids": int(row["n_centroids"]),
                        "recall": float(row["recall_at_k"]),
                        "build_s": float(row["pq_index_median_s"]),
                        "query_us": float(row["pq_per_query_median_us"]),
                        "storage_bytes": int(row["pq_total_bytes"]),
                        "exact_query_us": float(row["exact_per_query_median_us"]),
                    }
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"Invalid data row in {path}: {row}") from exc

                if item["M"] <= 0 or item["N"] <= 0 or item["centroids"] <= 0:
                    raise ValueError(f"N, M and n_centroids must be positive: {row}")
                if not 0.0 <= item["recall"] <= 1.0:
                    raise ValueError(f"Recall must be between 0 and 1: {row}")
                if item["query_us"] <= 0 or item["exact_query_us"] <= 0:
                    raise ValueError(f"Query times must be positive: {row}")
                rows.append(item)

    if not rows:
        expected = ", ".join(str(path) for path in files)
        raise FileNotFoundError(f"No PQ benchmark rows found. Checked: {expected}")

    # Avoid accidentally plotting duplicate configurations if source files overlap.
    unique: dict[tuple[int, int, int], dict] = {}
    for row in rows:
        key = (row["N"], row["M"], row["centroids"])
        if key in unique:
            raise ValueError(f"Duplicate PQ configuration found: N, M, K={key}")
        unique[key] = row
    return list(unique.values())


def save_figure(fig, output_dir: Path, filename: str) -> None:
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"{filename}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}.png and {filename}.pdf")


def plot_metric(
    rows: list[dict],
    output_dir: Path,
    *,
    metric: str,
    ylabel: str,
    filename: str,
    title: str,
    log_y: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sizes = sorted({row["N"] for row in rows})
    centroid_counts = sorted({row["centroids"] for row in rows})
    markers = {16: "o", 64: "s", 256: "^"}
    linestyles = {16: "-", 64: "--", 256: ":"}

    for n in sizes:
        for centroid_count in centroid_counts:
            group = sorted(
                (
                    row
                    for row in rows
                    if row["N"] == n and row["centroids"] == centroid_count
                ),
                key=lambda row: row["M"],
            )
            if not group:
                continue
            ax.plot(
                [row["M"] for row in group],
                [row[metric] for row in group],
                marker=markers.get(centroid_count, "o"),
                linestyle=linestyles.get(centroid_count, "-"),
                linewidth=1.7,
                markersize=5,
                label=f"N={n:,}, K={centroid_count}",
            )

    ax.set_xlabel("Number of subquantizers (M)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted({row["M"] for row in rows}))
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, output_dir, filename)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", default=str(ROOT / "figures"))
    args = parser.parse_args(argv)

    results_dir = Path(args.results)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(results_dir)

    plot_metric(
        rows,
        output_dir,
        metric="recall",
        ylabel="Recall@10",
        filename="pq_recall_at_10",
        title="PQ/ADC retrieval accuracy across configurations",
    )
    plot_metric(
        rows,
        output_dir,
        metric="query_us",
        ylabel="ADC query time (µs/query)",
        filename="pq_query_time",
        title="PQ/ADC query time across configurations",
        log_y=True,
    )
    plot_metric(
        rows,
        output_dir,
        metric="storage_bytes",
        ylabel="PQ index storage (bytes)",
        filename="pq_storage",
        title="PQ index storage across configurations",
        log_y=True,
    )
    plot_metric(
        rows,
        output_dir,
        metric="build_s",
        ylabel="PQ index build time (seconds)",
        filename="pq_build_time",
        title="PQ index build time across configurations",
        log_y=True,
    )

    speedup_rows = []
    for row in rows:
        speedup_row = dict(row)
        speedup_row["speedup"] = row["exact_query_us"] / row["query_us"]
        speedup_rows.append(speedup_row)
    plot_metric(
        speedup_rows,
        output_dir,
        metric="speedup",
        ylabel="Query speedup (exact time / PQ time)",
        filename="pq_speedup",
        title="PQ/ADC query speedup over exact search",
    )

    print(f"\nVisualized {len(rows)} PQ configurations from {results_dir}")
    print(f"Figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
