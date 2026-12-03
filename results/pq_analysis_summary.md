# PQ/ADC experiment analysis

## Experimental setup

- Dataset: ANN_SIFT10K (siftsmall), 10,000 base vectors, 100 held-out query vectors, 128 dimensions.
- Database sizes: 1,000; 2,000; 5,000; 10,000 (nested seeded subsets, seed 0).
- PQ subquantizers M: 4, 8, 16, 32; centroids per subquantizer K: 16, 64.
- K-means training budget: 15 Lloyd iterations; one fixed seed (0).
- Ground truth: exact squared-L2 top-10 from `vecsearch.exact.knn`.
- Recall@10: average per-query set overlap between the approximate and exact top-10 IDs.
- Storage: uint8 encoded codes + float32 codebooks. Original vectors are not retained by default.

## Best Recall@10 configuration at each database size

| N | M | K | Recall@10 | PQ query (ms/query) | PQ index bytes | Compression vs float32 base |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 32 | 64 | 0.811 | 0.152 | 64,768 | 7.9x |
| 2000 | 32 | 64 | 0.795 | 0.300 | 96,768 | 10.6x |
| 5000 | 32 | 64 | 0.783 | 0.724 | 192,768 | 13.3x |
| 10000 | 32 | 64 | 0.767 | 1.413 | 352,768 | 14.5x |

## Interpretation

- Increasing M improves recall in this sweep because each subvector is represented at a finer granularity (more subquantizers). Increasing K also improves recall by providing a larger codebook per subspace.
- The best tested setting is M=32, K=64. Recall@10 is 0.811 at N=1,000 and 0.767 at N=10,000. The decline with N indicates that the fixed PQ capacity/training budget does not preserve the same neighbour fidelity as the database grows.
- More M increases the per-vector code length (M bytes) and therefore total storage. K increases codebook storage. The index remains substantially smaller than storing all original float32 vectors: the best-recall configurations use approximately 7.9x to 14.5x less storage across the tested N values.
- In this implementation and on this small SIFT10K workload, measured ADC query speedup is below 1 for every tested configuration (range: 0.10x to 0.54x). Thus PQ reduces memory and provides tunable recall, but this particular NumPy ADC implementation did not outperform the optimized exact-search baseline in query latency. This is an important negative result; do not claim a query-speed win from these measurements.
- Timing is hardware-, BLAS-, and implementation-dependent. Only one seed was used; report the fixed seed and avoid claiming statistical significance. Larger databases, more repetitions/seeds, and optimized ADC kernels are useful follow-up work.

## Reproduction

```bash
python -m unittest discover -s tests -v
python -m scripts.evaluate_pq
python -m scripts.plot_pq_results
```

Raw configuration-level measurements and environment details are in `pq_evaluation.csv` and `pq_evaluation_meta.json`.
