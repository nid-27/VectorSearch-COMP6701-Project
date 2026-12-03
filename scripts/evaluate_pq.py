"""Run reproducible PQ/ADC recall, timing, and storage experiments on SIFT10K."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vecsearch.data import load_sift, subset
from vecsearch.evaluation import pq_storage_bytes, recall_at_k, validate_pq_configuration
from vecsearch.exact import knn
from vecsearch.pq import PQIndex
from scripts._common import environment, time_repeats


def _ints(values: str) -> list[int]:
    return [int(v.strip()) for v in values.split(",") if v.strip()]


def run(args: argparse.Namespace) -> list[dict]:
    data = load_sift(args.data_root)
    base_all, queries = data["base"], data["query"]
    rows: list[dict] = []
    for n in args.sizes:
        base, original_indices = subset(base_all, n, args.seed)
        _, gt_ids = knn(queries, base, k=min(args.recall_k, n))
        for m in args.m_values:
            for k_centroids in args.centroids:
                validate_pq_configuration(base.shape[1], len(base), m, k_centroids)
                index = PQIndex(dim=base.shape[1], m=m, n_centroids=k_centroids,
                                n_iter=args.n_iter, seed=args.seed)
                import time
                t0 = time.perf_counter()
                index.fit(base)
                build_s = time.perf_counter() - t0
                # Warm-up and repeated complete-query-set timings; report median latency/query.
                query_times = time_repeats(lambda: index.search(queries, k=args.recall_k),
                                           repeats=args.repeats, warmup=1)
                pred_dist, pred_ids = index.search(queries, k=args.recall_k)
                recall = recall_at_k(pred_ids, gt_ids, args.recall_k)
                storage = pq_storage_bytes(index, base if args.retain_original else None)
                exact_times = time_repeats(lambda: knn(queries, base, k=args.recall_k),
                                           repeats=args.repeats, warmup=1)
                exact_median = float(np.median(exact_times))
                pq_median = float(np.median(query_times))
                rows.append({
                    "N": n, "D": base.shape[1], "M": m, "K": k_centroids,
                    "n_iter": args.n_iter, "seed": args.seed, "n_queries": len(queries),
                    "recall_at_10": recall, "pq_build_time_s": build_s,
                    "pq_query_time_total_s": pq_median,
                    "pq_query_time_per_query_ms": pq_median / len(queries) * 1000,
                    "exact_query_time_total_s": exact_median,
                    "exact_query_time_per_query_ms": exact_median / len(queries) * 1000,
                    "speedup_vs_exact": exact_median / pq_median if pq_median > 0 else float("inf"),
                    **storage,
                    "compression_ratio_vs_float32": (n * base.shape[1] * 4 / storage["total_bytes"]),
                    "retains_original_vectors": bool(args.retain_original),
                })
                print(f"N={n:5d} M={m:2d} K={k_centroids:3d} "
                      f"Recall@10={recall:.4f} build={build_s:.3f}s "
                      f"query={pq_median / len(queries) * 1000:.3f}ms/query "
                      f"storage={storage['total_bytes']:,}B")
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / args.output
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "environment": environment(), "dataset": "ANN_SIFT10K siftsmall",
        "data_root": str(Path(args.data_root)), "sizes": args.sizes,
        "m_values": args.m_values, "centroids": args.centroids,
        "n_iter": args.n_iter, "seed": args.seed, "recall_k": args.recall_k,
        "repeats": args.repeats, "warmup": 1,
        "storage_definition": "encoded uint8 codes + float32 codebooks; optional retained float32 originals",
        "ground_truth": "exact squared-L2 top-k from vecsearch.exact.knn, query vectors excluded from PQ training",
        "output_csv": str(csv_path.relative_to(ROOT)),
    }
    (out_dir / "pq_evaluation_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved {len(rows)} configurations to {csv_path}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=str(ROOT / "data" / "sift"))
    p.add_argument("--sizes", type=_ints, default=[1000, 2000, 5000, 10000])
    p.add_argument("--m-values", type=_ints, default=[4, 8, 16, 32])
    p.add_argument("--centroids", type=_ints, default=[16, 64])
    p.add_argument("--n-iter", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recall-k", type=int, default=10)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--retain-original", action="store_true",
                   help="include a retained copy of the original database in storage accounting")
    p.add_argument("--output", default="pq_evaluation.csv")
    args = p.parse_args()
    if args.recall_k < 1 or args.n_iter < 0 or args.repeats < 1:
        p.error("recall-k and repeats must be positive; n-iter must be non-negative")
    if not args.sizes or not args.m_values or not args.centroids:
        p.error("sizes, m-values, and centroids must not be empty")
    run(args)


if __name__ == "__main__":
    main()
