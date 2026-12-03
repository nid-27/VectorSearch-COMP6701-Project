"""Compare product quantization with exact search on SIFT10K.

Usage (from the repo root):
    python -m scripts.bench_pq
    python -m scripts.bench_pq --sizes 1000 5000 10000 --subquantizers 4 8 16 32
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts._common import environment, summarize, time_repeats
from vecsearch.data import DEFAULT_SIFT_ROOT, load_sift, subset
from vecsearch.exact import ExactIndex
from vecsearch.pq import PQIndex


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("no benchmark rows to write")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def recall_at_k(predicted: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Mean fraction of exact top-k IDs recovered by an approximate result."""
    return float(
        np.mean(
            [
                len(set(predicted[row, :k]) & set(truth[row, :k])) / k
                for row in range(len(truth))
            ]
        )
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", default=DEFAULT_SIFT_ROOT)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1000, 2000, 5000, 10000]
    )
    parser.add_argument("--subquantizers", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--n-centroids", type=int, default=256)
    parser.add_argument("--n-iter", type=int, default=25)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0, help="subset and codebook seed")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--retain-originals",
        action="store_true",
        help="retain float32 database vectors in each PQ index",
    )
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--repeats must be positive and --warmup non-negative")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    data = load_sift(args.data_root)
    base, queries = data["base"], data["query"]
    rows = []

    for n in args.sizes:
        db, _ = subset(base, n, args.seed)
        truth_k = min(args.k, n)

        def build_exact() -> ExactIndex:
            index = ExactIndex(db.shape[1])
            index.add(db)
            return index

        exact_build = summarize(time_repeats(build_exact, args.repeats, args.warmup))
        exact = build_exact()
        exact_query = summarize(
            time_repeats(
                lambda: exact.search(queries, k=truth_k), args.repeats, args.warmup
            )
        )
        _, truth = exact.search(queries, k=truth_k)
        exact_memory = exact.nbytes() + exact.norms_nbytes()

        for m in args.subquantizers:

            def build() -> PQIndex:
                return PQIndex(
                    dim=db.shape[1],
                    m=m,
                    n_centroids=args.n_centroids,
                    n_iter=args.n_iter,
                    seed=args.seed,
                    retain_vectors=args.retain_originals,
                ).fit(db)

            pq_build = summarize(time_repeats(build, args.repeats, args.warmup))
            index = build()
            pq_query = summarize(
                time_repeats(
                    lambda: index.search(queries, k=truth_k), args.repeats, args.warmup
                )
            )
            _, predicted = index.search(queries, k=truth_k)
            memory = index.memory_bytes()
            row = {
                "N": n,
                "dim": db.shape[1],
                "n_queries": len(queries),
                "k": truth_k,
                "m": m,
                "n_centroids": args.n_centroids,
                "n_iter": args.n_iter,
                "seed": args.seed,
                "recall_at_k": recall_at_k(predicted, truth, truth_k),
                "pq_index_median_s": pq_build["median_s"],
                "pq_query_median_s": pq_query["median_s"],
                "pq_per_query_median_us": pq_query["median_s"] / len(queries) * 1e6,
                "pq_codebooks_bytes": memory["codebooks_bytes"],
                "pq_codes_bytes": memory["codes_bytes"],
                "pq_original_vectors_bytes": memory["original_vectors_bytes"],
                "pq_total_bytes": memory["total_bytes"],
                "exact_index_median_s": exact_build["median_s"],
                "exact_query_median_s": exact_query["median_s"],
                "exact_per_query_median_us": exact_query["median_s"]
                / len(queries)
                * 1e6,
                "exact_total_bytes": exact_memory,
                "compression_ratio": exact_memory / memory["total_bytes"],
                "cpu": env["cpu"],
                "logical_cores": env["logical_cores"],
                "numpy": env["numpy"],
                "scipy": env["scipy"],
                "blas": env["blas"],
            }
            rows.append(row)
            print(
                f"N={n:>5} m={m:>2}: recall@{truth_k}={row['recall_at_k']:.3f} | "
                f"PQ {row['pq_per_query_median_us']:.1f} us/query, "
                f"{pq_build['median_s']:.3f} s build, {memory['total_bytes']:,} B | "
                f"exact {row['exact_per_query_median_us']:.1f} us/query, "
                f"{exact_memory:,} B"
            )

    write_csv(out / "pq_comparison.csv", rows)
    with open(out / "pq_comparison_meta.json", "w") as f:
        json.dump(
            {
                "settings": vars(args),
                "environment": env,
                "memory_accounting": (
                    "PQ total includes uint8 vector codes, float32 codebooks, and retained "
                    "float32 originals when requested. Exact total includes float32 vectors "
                    "and cached squared norms."
                ),
                "training_data": "database subset; query vectors are never used for training",
            },
            f,
            indent=2,
        )
    print(f"wrote {out / 'pq_comparison.csv'} and {out / 'pq_comparison_meta.json'}")


if __name__ == "__main__":
    main()
