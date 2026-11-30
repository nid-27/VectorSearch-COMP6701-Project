"""k-means experiments on sub-spaces of the SIFT10K base (training data = base, never queries).

Usage (from the repo root):
    python -m scripts.bench_kmeans
    python -m scripts.bench_kmeans --k 256 --ks 16 64 256 --seeds 0 1 2 3 4 --repeats 5
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts._common import environment, summarize, time_repeats
from vecsearch.data import DEFAULT_SIFT_ROOT, load_sift, subset
from vecsearch.kmeans import kmeans


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_SIFT_ROOT)
    ap.add_argument("--m", type=int, default=8, help="number of sub-spaces (dim 128/m each)")
    ap.add_argument("--subspace", type=int, default=0, help="which sub-space for curves/timings")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--ks", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--ns", type=int, nargs="+", default=[1000, 2000, 5000, 10000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="k-means seeds for the inertia curves")
    ap.add_argument("--subset-seed", type=int, default=0, help="seed of the training subsets")
    ap.add_argument("--seed", type=int, default=0, help="k-means seed for the timing runs")
    ap.add_argument("--curve-iters", type=int, default=50)
    ap.add_argument("--n-iter", type=int, default=25, help="max iterations for timing runs")
    ap.add_argument("--tol", type=float, default=1e-4, help="tol for timing runs")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    base = load_sift(args.data_root)["base"].astype(np.float64)
    dsub = base.shape[1] // args.m
    lo, hi = args.subspace * dsub, (args.subspace + 1) * dsub
    x = base[:, lo:hi]
    n_all = len(x)
    print(f"training data: base vectors, sub-space {args.subspace} = dims [{lo}, {hi}), "
          f"shape {x.shape}")

    # ---- curves -------------------------------------------------------------------------------
    curve_rows, run_rows = [], []
    for init in ("k-means++", "random"):
        for s in args.seeds:
            r = kmeans(x, args.k, n_iter=args.curve_iters, tol=0.0, init=init, seed=s)
            for it, j in enumerate(r.inertia_history):
                curve_rows.append({"init": init, "seed": s, "iteration": it, "inertia": j,
                                   "mse_per_vector": j / n_all, "k": args.k, "n": n_all,
                                   "subspace": args.subspace, "dsub": dsub})
            run_rows.append({"init": init, "seed": s, "k": args.k, "n": n_all,
                             "initial_inertia": r.inertia_history[0], "final_inertia": r.inertia,
                             "n_iter": r.n_iter, "stop_reason": r.stop_reason,
                             "n_empty_reseeds": r.n_empty_reseeds})
            print(f"curve {init:>9} seed {s}: J0={r.inertia_history[0]:.4e} -> "
                  f"J={r.inertia:.4e} after {r.n_iter} it ({r.stop_reason}), "
                  f"re-seeds={r.n_empty_reseeds}")
    write_csv(out / "kmeans_curves.csv", curve_rows)
    write_csv(out / "kmeans_curve_runs.csv", run_rows)

    # ---- timings --------------------------------------------------------------------------------
    timing_rows = []

    def timed(experiment: str, data: np.ndarray, k: int) -> dict:
        t = summarize(time_repeats(
            lambda: kmeans(data, k, n_iter=args.n_iter, tol=args.tol, seed=args.seed),
            args.repeats, args.warmup))
        r = kmeans(data, k, n_iter=args.n_iter, tol=args.tol, seed=args.seed)
        row = {"experiment": experiment, "n": len(data), "dim": data.shape[1], "k": k,
               "seed": args.seed, "init": "k-means++", "max_iter": args.n_iter, "tol": args.tol,
               "repeats": args.repeats, "warmup": args.warmup,
               "median_s": t["median_s"], "q25_s": t["q25_s"], "q75_s": t["q75_s"],
               "min_s": t["min_s"], "max_s": t["max_s"],
               "n_iter_run": r.n_iter, "stop_reason": r.stop_reason,
               "s_per_iter": t["median_s"] / max(r.n_iter, 1),
               "final_mse_per_vector": r.inertia / len(data),
               "n_empty_reseeds": r.n_empty_reseeds,
               "min_cluster_size": int(np.bincount(r.labels, minlength=k).min()),
               "points_per_centroid": len(data) / k,
               "cpu": env["cpu"], "numpy": env["numpy"], "scipy": env["scipy"]}
        timing_rows.append(row)
        print(f"{experiment:>9}: n={len(data):>6} k={k:>4}: {t['median_s'] * 1e3:8.1f} ms "
              f"(IQR {t['q25_s'] * 1e3:.1f}-{t['q75_s'] * 1e3:.1f}), {r.n_iter} it "
              f"({r.stop_reason}), {row['s_per_iter'] * 1e3:.2f} ms/it, "
              f"re-seeds={r.n_empty_reseeds}, smallest cluster={row['min_cluster_size']}")
        return row

    for k in args.ks:
        timed("time_vs_k", x, k)
    for n in args.ns:
        xs, _ = subset(x, n, args.subset_seed)
        timed("time_vs_n", xs, args.k)

    # Codebook training: one k-means per sub-space (training only; nothing is encoded).
    def train_all():
        return [kmeans(base[:, j * dsub:(j + 1) * dsub], args.k, n_iter=args.n_iter,
                       tol=args.tol, seed=args.seed) for j in range(args.m)]
    t = summarize(time_repeats(train_all, max(1, args.repeats // 2), args.warmup))
    results = train_all()
    timing_rows.append({
        "experiment": "codebook_train", "n": n_all, "dim": dsub, "k": args.k, "seed": args.seed,
        "init": "k-means++", "max_iter": args.n_iter, "tol": args.tol,
        "repeats": max(1, args.repeats // 2), "warmup": args.warmup,
        "median_s": t["median_s"], "q25_s": t["q25_s"], "q75_s": t["q75_s"],
        "min_s": t["min_s"], "max_s": t["max_s"],
        "n_iter_run": sum(r.n_iter for r in results),
        "stop_reason": ";".join(r.stop_reason for r in results),
        "s_per_iter": t["median_s"] / max(sum(r.n_iter for r in results), 1),
        "final_mse_per_vector": sum(r.inertia for r in results) / n_all,
        "n_empty_reseeds": sum(r.n_empty_reseeds for r in results),
        "min_cluster_size": int(min(np.bincount(r.labels, minlength=args.k).min() for r in results)),
        "points_per_centroid": n_all / args.k,
        "cpu": env["cpu"], "numpy": env["numpy"], "scipy": env["scipy"]})
    print(f"codebook_train: {args.m} sub-spaces x k={args.k}, n={n_all}: {t['median_s']:.2f} s "
          f"(min {t['min_s']:.2f}, max {t['max_s']:.2f}); iterations per sub-space: "
          f"{[r.n_iter for r in results]}; total quantization MSE per vector: "
          f"{sum(r.inertia for r in results) / n_all:.1f}")

    write_csv(out / "kmeans_timing.csv", timing_rows)
    with open(out / "kmeans_meta.json", "w") as f:
        json.dump({"settings": vars(args), "environment": env,
                   "training_data": "siftsmall_base (never the queries)"}, f, indent=2)
    print(f"wrote kmeans_curves.csv, kmeans_curve_runs.csv, kmeans_timing.csv, kmeans_meta.json "
          f"to {out}/")


if __name__ == "__main__":
    main()
