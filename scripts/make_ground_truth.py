"""Exact top-k ground truth for each database size, used to evaluate recall@k of approximate search.

Usage (from the repo root):
    python -m scripts.make_ground_truth
    python -m scripts.make_ground_truth --sizes 1000 2000 5000 10000 --seed 0 --k 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts._common import environment
from vecsearch.data import DEFAULT_SIFT_ROOT, load_sift, subset
from vecsearch.exact import knn


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_SIFT_ROOT)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000, 10000])
    ap.add_argument("--seed", type=int, default=0, help="seed of the database subset")
    ap.add_argument("--k", type=int, default=100, help="neighbours stored per query")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_sift(args.data_root)
    base, query = data["base"], data["query"]

    manifest = {
        "description": "Exact top-k ground truth (squared L2, float64, ties -> smaller index). "
                       "gt ids index the subset; subset_*.npy maps them to siftsmall_base rows.",
        "settings": {"data_root": args.data_root, "sizes": args.sizes, "seed": args.seed,
                     "k": args.k, "n_queries": int(len(query)), "dtype": "float64",
                     "subset_rule": "sorted(first N of default_rng(seed).permutation(10000)); nested"},
        "environment": environment(),
        "files": {},
    }
    prev_ids = None
    for n in args.sizes:
        db, ids = subset(base, n, args.seed)
        dist, nn = knn(query, db, k=args.k, dtype=np.float64)
        stem = f"N{n}_seed{args.seed}"
        np.save(out / f"gt_{stem}.npy", nn)
        np.save(out / f"gt_{stem}_dist.npy", dist)
        np.save(out / f"subset_{stem}.npy", ids)
        nested = None if prev_ids is None else bool(np.isin(prev_ids, ids).all())
        prev_ids = ids
        # Ties at the 10th / k-th boundary would make recall ill-defined; count them.
        d_more, _ = knn(query, db, k=min(args.k + 1, n), dtype=np.float64)
        ties10 = int((d_more[:, 9] == d_more[:, 10]).sum()) if n > 10 else None
        tiesk = int((d_more[:, args.k - 1] == d_more[:, args.k]).sum()) if n > args.k else None
        manifest["files"][stem] = {
            "gt": f"gt_{stem}.npy", "gt_dist": f"gt_{stem}_dist.npy",
            "subset": f"subset_{stem}.npy", "shape": list(nn.shape),
            "nested_in_previous_size": nested,
            "queries_with_tie_at_rank10": ties10, f"queries_with_tie_at_rank{args.k}": tiesk,
            "mean_nn1_sq_dist": float(dist[:, 0].mean()),
        }
        print(f"N={n:>6}: saved gt {nn.shape}, nested_in_previous={nested}, "
              f"ties@10={ties10}, ties@{args.k}={tiesk}, mean 1-NN sq.dist={dist[:, 0].mean():.1f}")

    with open(out / f"gt_manifest_seed{args.seed}.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {out / f'gt_manifest_seed{args.seed}.json'}")


if __name__ == "__main__":
    main()
