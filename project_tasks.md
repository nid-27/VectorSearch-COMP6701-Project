# Vector Search Project Tracker

Update the **Status** column as work progresses. The PQ/ADC index implementation is done;
the evaluation and submission items assigned to Jane and Vedant remain pending.

| ID | Workstream | Task | Status | Notes / evidence | Depends on |
|---|---|---|---|---|---|
| IMP-01 | Implementation | Exact nearest-neighbor baseline | Done | Squared-L2 exact search with deterministic tie handling. [Implementation](./vecsearch/exact.py) | — |
| IMP-02 | Implementation | K-means clustering | Done | Lloyd algorithm used to train each PQ subspace codebook. [Implementation](./vecsearch/kmeans.py) | — |
| IMP-03 | Implementation | Product quantization and ADC lookup search | Done | Subspace codebooks, uint8 codes, asymmetric query-to-codebook distance tables. [Implementation](./vecsearch/pq.py) | — |
| EXP-01 | Experiments | SIFT10K sweep across database sizes and compression levels | Pending | Jane and Vedant to run controlled N and m/K configurations with fixed seeds and documented training budget. | — |
| EXP-02 | Experiments | Recall@10 against exact neighbors | Pending | Jane to implement/evaluate recall@10 against exact top-10 IDs. | — |
| EXP-03 | Experiments | Index/query timing and total stored-byte accounting | Pending | Vedant to measure indexing/query times and account for codes, codebooks, and any retained originals. | — |
| VAL-01 | Validation | PQ/ADC correctness tests and configuration validation | Pending | Jane to add direct lookup-distance checks and validate results across configurations. | — |
| SUB-01 | Analysis | State the research question and interpret recall-speed-memory results | Pending | Interpret measured recall, build/query time, and storage once the evaluation is complete. | EXP-01, EXP-02, EXP-03 |
| SUB-02 | Analysis | Create report-ready PQ comparison plots | Pending | Plot recall, index/query time, and total bytes against m and N from the recorded CSV. | EXP-01 |
| SUB-03 | Report | Write and compile the four-page LaTeX report | Pending | Include methods, controlled settings, results, limitations/negative result, reproducibility, and contributions. | SUB-01, SUB-02, SUB-04 |
| SUB-04 | Team | Document participant contributions | Pending | Collect participant names and actual work completed, then add a contribution statement to the report. | — |
| SUB-05 | Presentation | Record the short project presentation | Pending | Present the question, method, measured trade-offs, limitations, and conclusion. | SUB-01, SUB-03 |
| SUB-06 | Version control | Review and commit final deliverables | Pending | Current worktree contains uncommitted changes; commit after report and presentation are ready. | SUB-03, SUB-05 |
| COND-01 | Conditional | Identify reproduced paper figures or claims | Conditional | Needed only if the report claims a paper reproduction; otherwise describe this as an implementation project. | — |
| OPT-01 | Optional | Try coarse clustering or rerank a small candidate set | Optional | Optional extension; do only after required implementation and experiments are complete. | SUB-03 |
