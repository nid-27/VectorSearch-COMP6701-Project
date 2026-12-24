# Vector Search COMP6701 project

## Exact search, k-means and product quantisation

This contains code for an exact nearest neighbour baseline/ground truth (vecsearch/exact.py), k-means (vecsearch/kmeans.py), product-quantised search (vecsearch/pq.py) and a SIFT10K data loader (vecsearch/data.py) as well as Recall@K evaluation functions (vecsearch/evaluation.py).

Python 3.10+, NumPy, SciPy and Matplotlib are used.

### Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Data

We use the ANN_SIFT10K (‘siftsmall’) data from the TEXMEX collection (http://corpus-texmex.irisa.fr/ – file siftsmall.tar.gz). Just two files are used and are stored at:

```text
data/sift/siftsmall_base.fvecs    10,000 x 128 float32 (database; also k-means training data)
data/sift/siftsmall_query.fvecs      100 x 128 float32 (queries; never used for training)
```

Ground-truth is produced using our own exact search approach for each database size. An alternative data directory may be specified using --data-root for each script that loads SIFT data. The data loader verifies that data has correct shape, is of type float32 and is both finite and non-negative.

### Running tests

From within the project root directory, run:

```bash
python -m unittest discover tests -v
```
Tests cover data loading, exact search, k-means, product-quantised search and Recall@K.

### Reproducing results and plots

The following commands produce:
- `python -m scripts.make_ground_truth` — `results/gt_N{N}_seed0.npy` (exact top-100 nearest neighbour IDs – for a sub-set), `results/gt_N{N}_seed0_dist.npy` and `results/subset_N{N}_seed0.npy` (base set of subset rows). Also produced is `results/gt_manifest_seed0.json`. For N = 1000, 2000, 5000 and 10000.
- `python -m scripts.bench_exact` — `results/exact_timing.csv` and `results/exact_timing_meta.json`.
- `python -m scripts.bench_kmeans` — `results/kmeans_curves.csv`, `results/kmeans_curve_runs.csv`, `results/kmeans_timing.csv` and `results/kmeans_meta.json`.
- `python -m scripts.plot_results` — `figures/exact_query_time_vs_N.{png,pdf}`, `figures/kmeans_inertia_vs_iter.{png,pdf}` and `figures/kmeans_time.{png,pdf}`.

Scripts with command-line options accept --help. Seeds, database sizes and number of repeats can be supplied where applicable. Benchmark settings are saved along with machine, number of cores, BLAS and library version information.

### Product quantisation and ADC

For m equally-sized subspaces of vectors, a k-means code-book is learnt for each. For each vector, one uint8 code identifies which code-book centre it belongs to. Vectors are then ranked using asymmetric L2 distance look-up tables. The code-length is m bytes per vector (with up to 256 centres) and code-books are stored as float32.

```python
from vecsearch.pq import PQIndex
index = PQIndex(dim=128, m=8, n_centroids=256, n_iter=25, seed=0).fit(db)
approx_dist, pred = index.search(query, k=10)
```
### PQ testing and experiments

An approximate nearest neighbour search is compared with the exact search baseline. The following are measured:

- Recall@10 – compared with exact search.
- Time taken to construct a PQ index.
- Time and per-query time taken to perform PQ searches.
- PQ memory usage (for both codes and code-books) plus (optionally) original vectors.
- Exact search index and query times and memory usage.
- Compression factor compared with exact memory usage.

Both the database and query sets are used for these tests. However, query vectors are not used to learn the PQ code-books.

### Experimental parameters

The following parameters are varied in the experiments:

- Database size (`--sizes`) 1,000 2,000 5,000 10,000
- Number of sub-quantisers (`--subquantizers`) 4 8 16 32
- Number of centres per sub-quantiser (`--n-centroids`) 16 64 256
- Maximum number of k-means iterations (`--n-iter`) 25
- Recall (`--k`) 10
- Random seed (`--seed`) 0
- Number of times to repeat tests (`--repeats`) 5
- Number of ‘warm-up’ runs to ignore (`--warmup`) 1

For each fixed number of centres, four different database sizes and four sub-quantiser options are tested – giving 16 different PQ options per centre count and 48 different PQ options across all three centre counts.

### Computer resources
The experiments were run in a single local CPU process using Windows 11, an AMD Ryzen 9 270 w/ Radeon 780M Graphics, 16 logical cores, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1 and SciPy-OpenBLAS 0.3.34.237.2. No GPU compute was used.

As indicated by the median build and query durations, the three PQ scans take around 5 minutes (including 5 repeated scans, plus one pre-scanning phase and the last indexing and querying phases) on this computer. As mentioned above, this may differ across computers.

Neither physical and nor process memory was monitored and therefore we cannot provide information regarding how much memory was used. However, both an exact index and a PQ index took up at most 5,200,000 and 451,072 bytes respectively for these tests. Again, these are not maximum process memory utilisation values.

### Running the PQ tests

Again, all commands are executed from within the project root.
For the 16-centre case:
```bash
python -m scripts.bench_pq --sizes 1000 2000 5000 10000 --subquantizers 4 8 16 32 --n-centroids 16 --n-iter 25 --repeats 5 --warmup 1 --out results/k16
```
For the 64-centre case:
```bash
python -m scripts.bench_pq --sizes 1000 2000 5000 10000 --subquantizers 4 8 16 32 --n-centroids 64 --n-iter 25 --repeats 5 --warmup 1 --out results/k64
```
For the 256-centre case:
```bash
python -m scripts.bench_pq --sizes 1000 2000 5000 10000 --subquantizers 4 8 16 32 --n-centroids 256 --n-iter 25 --repeats 5 --warmup 1 --out results/k256
```
A limited test may also be executed to provide a fast initial check:
```bash
python -m scripts.bench_pq --sizes 1000 --subquantizers 4 8 --n-centroids 64 --n-iter 5 --repeats 2 --warmup 1
```
### Test results

For each test the following files are produced:

- `pq_comparison.csv` – PQ and exact test results for different options.
- `pq_comparison_meta.json` – test parameters, machine details and information about index-memory accounting.

Separately, the centre tests produce:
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
Recall, index and query times are provided along with both the PQ code-book and encoded memory (and optionally original vectors). Both PQ and exact memories are also given together with the compression factor.
As mentioned above, PQ memory comprises code-books (float32) and codes (uint8). If original vectors are kept then these (as float32) are also counted. Exact memory comprises database vectors (float32) plus pre-computed squared vector norms.
Metadata includes test parameters, Python and library versions, machine details, CPU information, number of logical CPU cores and BLAS information to assist in reproducing tests.

### Testing and verification

Recall@K is evaluated using functions in vecsearch/evaluation.py. For each query, predicted and exact neighbour IDs are compared and mean Recall@K across all queries is determined.
To verify the PQ test results:
```bash
python -m scripts.validate_pq_results
```
This script verifies all 48 test options (and required options) and confirms that valid Recall@K values have been obtained.
### Producing PQ plots

To create five PNG and PDF plots of PQ test results:
```bash
python -m scripts.visualize_pq
```
Plots are saved in the figures directory as:

- `pq_recall_at_10`
- `pq_query_time`
- `pq_storage`
- `pq_build_time`
- `pq_speedup`

### API
```python
from vecsearch.exact import knn, ExactIndex
dist, idx = knn(queries, base, k=10)  # squared L2, ascending, ties -> smaller index
from vecsearch.kmeans import kmeans, assign
res = kmeans(x_sub, 256, n_iter=25, seed=0)  # res.centroids (k, d) float64, res.labels, ...
codes, _ = assign(x_sub, res.centroids)  # nearest-centroid IDs (PQ encoding)
from vecsearch.pq import PQIndex
pq = PQIndex(dim=128, m=8, n_centroids=256).fit(base)
approx_dist, approx_idx = pq.search(queries, k=10)  # lookup-table approximate squared L2
from vecsearch.evaluation import recall_at_k
recall = recall_at_k(pred, ground_truth, k=10)
```