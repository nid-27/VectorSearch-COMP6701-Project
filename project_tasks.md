# Vector Search Project Tracker

Update the **Status** column as work progresses. “Done” items cover implementation and
the recorded SIFT10K experiment; pending items are the remaining analysis and submission
deliverables.

| ID | Workstream | Task | Status | Notes / evidence | Depends on |
|---|---|---|---|---|---|
| IMP-01 | Implementation | Exact nearest-neighbor baseline | Done | Squared-L2 exact search with deterministic tie handling. [Implementation](./vecsearch/exact.py) | — |
| IMP-02 | Implementation | K-means clustering | Done | Lloyd algorithm used to train each PQ subspace codebook. [Implementation](./vecsearch/kmeans.py) | — |
| IMP-03 | Implementation | Product quantization and ADC lookup search | Done | Subspace codebooks, uint8 codes, asymmetric query-to-codebook distance tables. [Implementation](./vecsearch/pq.py) | — |
| EXP-01 | Experiments | SIFT10K sweep across database sizes and compression levels | Done | N=1000/2000/5000/10000; m=4/8/16/32; K=64; 8 iterations; seed=0; 2 timed repeats. [Results](./results/pq_comparison.csv), [metadata](./results/pq_comparison_meta.json) | — |
| EXP-02 | Experiments | Recall@10 against exact neighbors | Done | At N=10000, recall ranges from 0.300 to 0.754. [Results](./results/pq_comparison.csv) | — |
| EXP-03 | Experiments | Index/query timing and total stored-byte accounting | Done | Includes PQ codebooks, codes, and optional retained originals; the recorded sweep retained no originals. [Results](./results/pq_comparison.csv), [metadata](./results/pq_comparison_meta.json) | — |
| VAL-01 | Validation | Correctness tests and reproducibility instructions | Done | Full test suite passed: 62 tests. Commands and settings are in the [README](./README.md). | — |
| SUB-01 | Analysis | State the research question and interpret recall-speed-memory results | Pending | Suggested question: how do m and N affect recall@10, build/query time, and total bytes versus exact search? Discuss slower PQ queries observed at N=10000. | — |
| SUB-02 | Analysis | Create report-ready PQ comparison plots | Pending | Plot recall, index/query time, and total bytes against m and N from the recorded CSV. | EXP-01 |
| SUB-03 | Report | Write and compile the four-page LaTeX report | Pending | Include methods, controlled settings, results, limitations/negative result, reproducibility, and contributions. | SUB-01, SUB-02, SUB-04 |
| SUB-04 | Team | Document participant contributions | Pending | Collect participant names and actual work completed, then add a contribution statement to the report. | — |
| SUB-05 | Presentation | Record the short project presentation | Pending | Present the question, method, measured trade-offs, limitations, and conclusion. | SUB-01, SUB-03 |
| SUB-06 | Version control | Review and commit final deliverables | Pending | Current worktree contains uncommitted changes; commit after report and presentation are ready. | SUB-03, SUB-05 |
| COND-01 | Conditional | Identify reproduced paper figures or claims | Conditional | Needed only if the report claims a paper reproduction; otherwise describe this as an implementation project. | — |
| OPT-01 | Optional | Try coarse clustering or rerank a small candidate set | Optional | Optional extension; do only after required implementation and experiments are complete. | SUB-03 |
