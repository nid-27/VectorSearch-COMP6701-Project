"""Benchmark exact search: query time, indexing time and stored bytes vs database size N.

Usage (from the repo root):
    python -m scripts.bench_exact
    python -m scripts.bench_exact --sizes 1000 2000 5000 10000 --repeats 30 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts._common import environment, summarize, time_repeats
from vecsearch.data import DEFAULT_SIFT_ROOT, load_sift, subset
from vecsearch.exact import ExactIndex, knn


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_SIFT_ROOT)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000, 10000])
    ap.add_argument("--seed", type=int, default=0, help="seed of the database subset")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="queries per block (default: automatic, 256 MB budget)")
    ap.add_argument("--dtypes", nargs="+", default=["float32", "float64"],
                    choices=["float32", "float64"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    data = load_sift(args.data_root)
    base, query = data["base"], data["query"]
    n_q, dim = query.shape

    rows = []
    for n in args.sizes:
        db, _ = subset(base, n, args.seed)
        for dtype_name in args.dtypes:
            dtype = np.dtype(dtype_name)

            def build():
                idx = ExactIndex(dim, dtype=dtype)
                idx.add(db)
                return idx

            t_index = summarize(time_repeats(build, args.repeats, args.warmup))
            index = build()
            t_query = summarize(time_repeats(
                lambda: index.search(query, k=args.k, batch_size=args.batch_size),
                args.repeats, args.warmup))

            # Sanity check: the benchmarked index returns the float64 ground-truth neighbours.
            _, got = index.search(query, k=args.k, batch_size=args.batch_size)
            _, ref = knn(query, db, k=args.k, dtype=np.float64)
            matches_gt = bool(np.array_equal(got, ref))

            row = {
                "N": n, "dtype": dtype_name, "n_queries": n_q, "dim": dim, "k": args.k,
                "seed": args.seed, "batch_size": args.batch_size if args.batch_size else "auto",
                "repeats": args.repeats, "warmup": args.warmup,
                "query_median_s": t_query["median_s"], "query_q25_s": t_query["q25_s"],
                "query_q75_s": t_query["q75_s"], "query_min_s": t_query["min_s"],
                "query_max_s": t_query["max_s"],
                "per_query_median_us": t_query["median_s"] / n_q * 1e6,
                "index_median_s": t_index["median_s"], "index_q25_s": t_index["q25_s"],
                "index_q75_s": t_index["q75_s"],
                "stored_bytes": index.nbytes(), "norms_bytes": index.norms_nbytes(),
                "bytes_per_vector": index.nbytes() / n,
                "matches_float64_gt": matches_gt,
                "cpu": env["cpu"], "logical_cores": env["logical_cores"],
                "numpy": env["numpy"], "blas": env["blas"],
            }
            rows.append(row)
            print(f"N={n:>6} {dtype_name}: query {t_query['median_s'] * 1e3:8.3f} ms "
                  f"(IQR {t_query['q25_s'] * 1e3:.3f}-{t_query['q75_s'] * 1e3:.3f}) "
                  f"= {row['per_query_median_us']:7.1f} us/query | index "
                  f"{t_index['median_s'] * 1e3:7.3f} ms | stored {index.nbytes():>9,} B "
                  f"(+ norms {index.norms_nbytes():,} B) | matches GT: {matches_gt}")

    with open(out / "exact_timing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "exact_timing_meta.json", "w") as f:
        json.dump({"settings": vars(args), "environment": env}, f, indent=2)
    print(f"wrote {out / 'exact_timing.csv'} and {out / 'exact_timing_meta.json'}")


if __name__ == "__main__":
    main()
