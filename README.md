# VectorSearch-COMP6701-Project

## Exact search + k-means (`vecsearch/`)

Package with the exact nearest-neighbour baseline / ground truth (`vecsearch/exact.py`), k-means from scratch (`vecsearch/kmeans.py`), product-quantized search (`vecsearch/pq.py`) and the SIFT10K loader (`vecsearch/data.py`).

Only Python 3.10+, NumPy, SciPy and Matplotlib are used.

### Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Data

We use **ANN_SIFT10K ("siftsmall")** from the TEXMEX corpus (<http://corpus-texmex.irisa.fr/>, file `siftsmall.tar.gz`). Only two of its files are used, placed here:

```text
data/sift/siftsmall_base.fvecs    10,000 x 128 float32 (database; also k-means training data)
data/sift/siftsmall_query.fvecs      100 x 128 float32 (queries; never used for training)
```

Ground truth is computed by our own exact search for every database size. Another folder can be passed with `--data-root` to every script. The loader checks shapes, dtype float32, finiteness and non-negativity.

### Run the tests

All commands are run from the repository root.

```bash
python -m unittest discover tests -v
```

### Regenerate existing results and figures

| Command | Output |
|---|---|
| `python -m scripts.make_ground_truth` | `results/gt_N{N}_seed0.npy` (exact top-100 IDs, indexing the subset), `results/gt_N{N}_seed0_dist.npy`, `results/subset_N{N}_seed0.npy` (base rows of the subset), `results/gt_manifest_seed0.json`, for N in {1000, 2000, 5000, 10000} |
| `python -m scripts.bench_exact` | `results/exact_timing.csv`, `results/exact_timing_meta.json` |
| `python -m scripts.bench_kmeans` | `results/kmeans_curves.csv`, `results/kmeans_curve_runs.csv`, `results/kmeans_timing.csv`, `results/kmeans_meta.json` |
| `python -m scripts.plot_results` | `figures/exact_query_time_vs_N.{png,pdf}`, `figures/kmeans_inertia_vs_iter.{png,pdf}`, `figures/kmeans_time.{png,pdf}` |

Every script takes `--help`; seeds, sizes and repeat counts are arguments, and are saved with the results together with the CPU, core count, BLAS and library versions.

### Product quantization and ADC

`PQIndex` trains a separate k-means codebook for each of `m` equal-width vector subspaces, stores one uint8 centroid ID per subspace, then ranks vectors using asymmetric squared-L2 lookup tables. `m` controls the code size (`m` bytes/vector with up to 256 centroids); the codebooks are float32.

```python
from vecsearch.pq import PQIndex

index = PQIndex(dim=128, m=8, n_centroids=256, n_iter=25, seed=0).fit(db)
approx_dist, pred = index.search(query, k=10)
```

### PQ benchmarking and experiments

The PQ benchmark compares approximate nearest-neighbour search against the exact-search baseline. It measures:

- Recall@10 against exact nearest-neighbour results.
- PQ indexing/build time.
- PQ query time and per-query latency.
- PQ storage, including encoded vector codes, float32 codebooks and optionally retained original vectors.
- Exact-search indexing time, query time and storage.
- Compression ratio relative to exact storage.

The benchmark uses the SIFT10K database and query vectors. Query vectors are not used to train the PQ codebooks.

#### Experimental configuration

The experiments vary the following parameters:

| Parameter | Values |
|---|---|
| Database size (`--sizes`) | 1,000; 2,000; 5,000; 10,000 |
| Number of subquantizers (`--subquantizers`) | 4; 8; 16; 32 |
| Number of centroids per subquantizer (`--n-centroids`) | 16; 64; 256 |
| K-means iterations (`--n-iter`) | 25 |
| Recall evaluation (`--k`) | 10 |
| Random seed (`--seed`) | 0 |
| Timing repetitions (`--repeats`) | 5 |
| Warmup runs (`--warmup`) | 1 |

Each experiment evaluates four database sizes and four subquantizer configurations for a fixed centroid count.

#### Run the PQ benchmark

Run all commands from the repository root.

To run the 16-centroid experiment:

```bash
python -m scripts.bench_pq --sizes 1000 2000 5000 10000 --subquantizers 4 8 16 32 --n-centroids 16 --n-iter 25 --repeats 5 --warmup 1 --out results/k16
```

To run the 64-centroid experiment:

```bash
python -m scripts.bench_pq --sizes 1000 2000 5000 10000 --subquantizers 4 8 16 32 --n-centroids 64 --n-iter 25 --repeats 5 --warmup 1 --out results/k64
```

To run the 256-centroid experiment:

```bash
python -m scripts.bench_pq --sizes 1000 2000 5000 10000 --subquantizers 4 8 16 32 --n-centroids 256 --n-iter 25 --repeats 5 --warmup 1 --out results/k256
```

A smaller benchmark can also be run for a quick check:

```bash
python -m scripts.bench_pq --sizes 1000 --subquantizers 4 8 --n-centroids 64 --n-iter 5 --repeats 2 --warmup 1
```

#### Benchmark output

Each benchmark run produces:

| File | Description |
|---|---|
| `pq_comparison.csv` | PQ and exact-search measurements for each configuration |
| `pq_comparison_meta.json` | Experimental settings, environment information and memory-accounting description |

The centroid experiments are stored separately:

```text
results/
├── k16/
│   ├── pq_comparison.csv
│   └── pq_comparison_meta.json
├── k64/
│   ├── pq_comparison.csv
│   └── pq_comparison_meta.json
└── k256/
    ├── pq_comparison.csv
    └── pq_comparison_meta.json
```

The CSV records recall, indexing time, query time, per-query latency, PQ codebook bytes, encoded-vector bytes, optional original-vector bytes, total PQ storage, exact storage and compression ratio.

PQ memory accounting includes the float32 codebooks and uint8 vector codes. When original-vector retention is enabled, the retained float32 vectors are also included. Exact storage includes the float32 database vectors and cached squared norms.

The metadata records the benchmark settings, Python and library versions, platform, CPU, logical core count and BLAS information to support reproducibility.

### API reference

```python
from vecsearch.exact import knn, ExactIndex
dist, idx = knn(queries, base, k=10)  # squared L2, ascending, ties -> smaller index

from vecsearch.kmeans import kmeans, assign
res = kmeans(x_sub, 256, n_iter=25, seed=0)  # res.centroids (k, d) float64, res.labels, ...
codes, _ = assign(x_sub, res.centroids)  # nearest-centroid IDs (PQ encoding)

from vecsearch.pq import PQIndex
pq = PQIndex(dim=128, m=8, n_centroids=256).fit(base)
approx_dist, approx_idx = pq.search(queries, k=10)  # lookup-table approximate squared L2
```