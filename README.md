# VectorSearch-COMP6701-Project

## Dataset loading

Use `load_sift_dataset` from `src.load_dataset`:

```python
from src.load_dataset import load_sift_dataset

database, queries = load_sift_dataset(
    "data",
    num_database_vectors=10000,
    num_query_vectors=100,
    random_seed=42,
)
```

Expected directory layout:

```text
data/sift/
  siftsmall_base.fvecs
  siftsmall_query.fvecs
```

The loader also recognizes `sift_base.fvecs` and `sift_query.fvecs`, NumPy
`.npy`/`.npz` files, `.bvecs`, and headerless `.csv`/`.txt` files. `.fvecs`
uses the standard SIFT format: each vector is stored as a little-endian int32
dimension followed by that many little-endian float32 values. Every file must
contain 128-dimensional vectors.

The returned arrays are `float32` with shapes `(N, 128)` and `(Q, 128)`.
No synthetic vectors are generated, and missing or malformed files raise
errors.

---

## Exact search + k-means (`vecsearch/`)

Package with the exact nearest-neighbour baseline / ground truth (`vecsearch/exact.py`),
k-means from scratch (`vecsearch/kmeans.py`) and the SIFT10K loader (`vecsearch/data.py`).
Only Python 3.10+, NumPy, SciPy and Matplotlib are used.

### Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Data

We use **ANN_SIFT10K ("siftsmall")** from the TEXMEX corpus (<http://corpus-texmex.irisa.fr/>,
file `siftsmall.tar.gz`). Only two of its files are used, placed here:

```text
data/sift/siftsmall_base.fvecs    10,000 x 128 float32 (database; also k-means training data)
data/sift/siftsmall_query.fvecs      100 x 128 float32 (queries; never used for training)
```

Ground truth is
computed by our own exact search for every database size. Another folder can be passed with
`--data-root` to every script. The loader checks shapes, dtype float32, finiteness and
non-negativity.

### Run the tests

All commands are run from the repository root.

```bash
python -m unittest discover tests -v
```

### Regenerate every result and figure

| Command | Output |
|---|---|
| `python -m scripts.make_ground_truth` | `results/gt_N{N}_seed0.npy` (exact top-100 ids, indexing the subset), `results/gt_N{N}_seed0_dist.npy`, `results/subset_N{N}_seed0.npy` (base rows of the subset), `results/gt_manifest_seed0.json`, for N in {1000, 2000, 5000, 10000} |
| `python -m scripts.bench_exact` | `results/exact_timing.csv`, `results/exact_timing_meta.json` |
| `python -m scripts.bench_kmeans` | `results/kmeans_curves.csv`, `results/kmeans_curve_runs.csv`, `results/kmeans_timing.csv`, `results/kmeans_meta.json` |
| `python -m scripts.plot_results` | `figures/exact_query_time_vs_N.{png,pdf}`, `figures/kmeans_inertia_vs_iter.{png,pdf}`, `figures/kmeans_time.{png,pdf}` |

Every script takes `--help`; seeds, sizes and repeat counts are arguments, and are saved
with the results together with the CPU, core count, BLAS and library versions.

### Using the ground truth (for PQ / recall experiments)

```python
import numpy as np
from vecsearch.data import load_sift, subset

data = load_sift()
db, ids = subset(data["base"], 5000, seed=0)      # identical to results/subset_N5000_seed0.npy
gt = np.load("results/gt_N5000_seed0.npy")        # (100, 100): row q = exact neighbours of query q
# pred: (100, >=10) neighbour ids returned by your method on `db`
recall_at_10 = np.mean([len(set(pred[q, :10]) & set(gt[q, :10])) / 10 for q in range(100)])
```

Subsets are nested for a fixed seed (the N=1000 subset is inside the N=2000 subset, ...),
and N=10000 is the full base in its original order.

### API reference

```python
from vecsearch.exact import knn, ExactIndex
dist, idx = knn(queries, base, k=10)              # squared L2, ascending, ties -> smaller index

from vecsearch.kmeans import kmeans, assign
res = kmeans(x_sub, 256, n_iter=25, seed=0)       # res.centroids (k, d) float64, res.labels, ...
codes, _ = assign(x_sub, res.centroids)           # nearest-centroid ids (PQ encoding)
```
