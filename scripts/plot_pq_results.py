"""Create report-ready PQ plots from results/pq_evaluation.csv."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(ROOT / "results" / "pq_evaluation.csv"))
    p.add_argument("--output-dir", default=str(ROOT / "figures"))
    args = p.parse_args()
    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("Input CSV contains no experiment rows")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    sizes = sorted({int(r["N"]) for r in rows})
    ms = sorted({int(r["M"]) for r in rows})
    ks = sorted({int(r["K"]) for r in rows})
    plots = [
        ("recall_at_10", "Recall@10", "pq_recall_at_10", False),
        ("pq_query_time_per_query_ms", "ADC query time (ms/query)", "pq_query_time", True),
        ("total_bytes", "Stored PQ index size (bytes)", "pq_storage", True),
        ("pq_build_time_s", "PQ index build time (seconds)", "pq_build_time", True),
    ]
    for column, ylabel, filename, log_y in plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        for n in sizes:
            for k in ks:
                group = sorted((r for r in rows if int(r["N"]) == n and int(r["K"]) == k),
                               key=lambda r: int(r["M"]))
                if group:
                    ax.plot([int(r["M"]) for r in group], [float(r[column]) for r in group],
                            marker="o", label=f"N={n}, K={k}")
        ax.set_xlabel("Number of subquantizers (M)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " across PQ configurations")
        ax.set_xticks(ms)
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(out / f"{filename}.png", dpi=180)
        fig.savefig(out / f"{filename}.pdf")
        plt.close(fig)
        print(f"Saved {filename}.png and {filename}.pdf")

    # Query speedup over exact brute-force search, shown as a separate figure.
    fig, ax = plt.subplots(figsize=(8, 5))
    for n in sizes:
        group = sorted((r for r in rows if int(r["N"]) == n and int(r["K"]) == max(ks)),
                       key=lambda r: int(r["M"]))
        if group:
            ax.plot([int(r["M"]) for r in group], [float(r["speedup_vs_exact"]) for r in group],
                    marker="o", label=f"N={n}, K={max(ks)}")
    ax.axhline(1.0, linestyle="--", linewidth=1, label="Equal to exact search")
    ax.set_xlabel("Number of subquantizers (M)")
    ax.set_ylabel("Query speedup (exact time / PQ time)")
    ax.set_title("PQ/ADC query speedup over exact search (largest K)")
    ax.set_xticks(ms); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "pq_speedup.png", dpi=180); fig.savefig(out / "pq_speedup.pdf")
    plt.close(fig)
    print("Saved pq_speedup.png and pq_speedup.pdf")

if __name__ == "__main__":
    main()
