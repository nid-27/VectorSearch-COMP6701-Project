# VectorSearch-COMP6701-Project

## Exact search + k-means (`vecsearch/`)

Package with the exact nearest-neighbour baseline / ground truth (`vecsearch/exact.py`),
k-means from scratch (`vecsearch/kmeans.py`), product-quantized search
(`vecsearch/pq.py`) and the SIFT10K loader (`vecsearch/data.py`).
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

### Product quantization and ADC

`PQIndex` trains a separate k-means codebook for each of `m` equal-width vector
sub-spaces, stores one uint8 centroid ID per sub-space, then ranks vectors using
asymmetric squared-L2 lookup tables. `m` controls the code size (`m` bytes/vector
with up to 256 centroids); the codebooks are float32.

```python
from vecsearch.pq import PQIndex

index = PQIndex(dim=128, m=8, n_centroids=256, n_iter=25, seed=0).fit(db)
approx_dist, pred = index.search(query, k=10)
```

### API reference

```python
from vecsearch.exact import knn, ExactIndex
dist, idx = knn(queries, base, k=10)              # squared L2, ascending, ties -> smaller index

from vecsearch.kmeans import kmeans, assign
res = kmeans(x_sub, 256, n_iter=25, seed=0)       # res.centroids (k, d) float64, res.labels, ...
codes, _ = assign(x_sub, res.centroids)           # nearest-centroid ids (PQ encoding)

from vecsearch.pq import PQIndex
pq = PQIndex(dim=128, m=8, n_centroids=256).fit(base)
approx_dist, approx_idx = pq.search(queries, k=10) # lookup-table approximate squared L2
```
