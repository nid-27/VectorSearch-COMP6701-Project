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
data/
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
