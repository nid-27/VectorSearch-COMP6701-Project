"""Exact (brute-force) k-nearest-neighbour search under squared Euclidean distance."""

from __future__ import annotations

import numpy as np

# Keep each (batch x N) distance matrix (plus one temporary of the same size from the matrix
# product) under roughly this many bytes.
DEFAULT_MEMORY_BUDGET_BYTES = 256 * 2**20


def _check_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return int(k)


def _topk_rows(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise k smallest entries of ``dist`` (b x N), ascending, ties -> smaller column index."""
    b, n = dist.shape
    if k == 1:
        # argmin returns the first (= smallest-index) minimum: deterministic by definition.
        idx = np.argmin(dist, axis=1)[:, None]
        return np.take_along_axis(dist, idx, axis=1), idx.astype(np.int64)

    if k >= n:
        idx = np.argsort(dist, axis=1, kind="stable")
        return np.take_along_axis(dist, idx, axis=1), idx.astype(np.int64)

    part = np.argpartition(dist, k - 1, axis=1)[:, :k]
    part_d = np.take_along_axis(dist, part, axis=1)
    kth = part_d.max(axis=1)

    # Sort the k selected entries by distance, then by index (lexsort: last key is primary).
    order = np.lexsort((part, part_d), axis=-1)
    idx = np.take_along_axis(part, order, axis=1)
    out_d = np.take_along_axis(part_d, order, axis=1)

    ambiguous = np.flatnonzero((dist <= kth[:, None]).sum(axis=1) > k)
    if ambiguous.size:
        full = np.argsort(dist[ambiguous], axis=1, kind="stable")[:, :k]
        idx[ambiguous] = full
        out_d[ambiguous] = np.take_along_axis(dist[ambiguous], full, axis=1)
    return out_d, idx.astype(np.int64)


def sq_norms(x: np.ndarray, dtype=np.float64) -> np.ndarray:
    """Row-wise squared L2 norms ``||x_i||^2`` computed in ``dtype``."""
    x = np.asarray(x, dtype=dtype)
    return np.einsum("ij,ij->i", x, x)


def knn(
    queries: np.ndarray,
    base: np.ndarray,
    k: int = 10,
    batch_size: int | None = None,
    dtype=np.float64,
    base_sq_norms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact k nearest neighbours of each query in ``base`` (squared L2)."""
    k = _check_k(k)
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise ValueError(f"dtype must be float32 or float64, got {dtype}")

    q = np.asarray(queries)
    single = q.ndim == 1
    if single:
        q = q[None, :]
    xb = np.asarray(base, dtype=dtype)
    if q.ndim != 2 or xb.ndim != 2:
        raise ValueError(f"queries and base must be 2-D, got {q.shape} and {xb.shape}")
    if q.shape[1] != xb.shape[1]:
        raise ValueError(
            f"dimension mismatch: queries D={q.shape[1]}, base D={xb.shape[1]}"
        )
    n_base = xb.shape[0]
    if n_base == 0:
        raise ValueError("base is empty")
    kk = min(k, n_base)

    xb_norm = (
        sq_norms(xb, dtype)
        if base_sq_norms is None
        else np.asarray(base_sq_norms, dtype)
    )
    if xb_norm.shape != (n_base,):
        raise ValueError(
            f"base_sq_norms must have shape ({n_base},), got {xb_norm.shape}"
        )

    n_q = q.shape[0]
    if batch_size is None:
        per_row = 2 * n_base * dtype.itemsize  # distance matrix + matmul temporary
        batch_size = max(1, DEFAULT_MEMORY_BUDGET_BYTES // per_row)
    elif batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    out_d = np.empty((n_q, kk), dtype=dtype)
    out_i = np.empty((n_q, kk), dtype=np.int64)
    for start in range(0, n_q, batch_size):
        stop = min(start + batch_size, n_q)
        qb = q[start:stop].astype(dtype, copy=False)
        # ||q||^2 - 2 q.x + ||x||^2, written to reuse one (b x N) buffer.
        dist = qb @ xb.T
        dist *= -2.0
        dist += sq_norms(qb, dtype)[:, None]
        dist += xb_norm[None, :]
        np.maximum(dist, 0.0, out=dist)  # clamp tiny negatives from cancellation
        out_d[start:stop], out_i[start:stop] = _topk_rows(dist, kk)
        roundoff = (
            4
            * np.finfo(dtype).eps
            * xb.shape[1]
            * (sq_norms(qb, dtype) + xb_norm.max())
        )
        rescore = np.flatnonzero(out_d[start:stop, 0] <= roundoff)
        # Re-score near-zero candidates directly so norm-expansion cancellation does not
        # report a non-zero distance for an exact match.
        for row in rescore:
            ids = out_i[start + row]
            delta = qb[row] - xb[ids]
            direct = np.einsum("ij,ij->i", delta, delta)
            order = np.lexsort((ids, direct))
            out_i[start + row] = ids[order]
            out_d[start + row] = direct[order]

    if single:
        return out_d[0], out_i[0]
    return out_d, out_i


class ExactIndex:
    """Flat (brute-force) index: stores the original float32 vectors and scans them all."""

    def __init__(self, dim: int, dtype=np.float64):
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = int(dim)
        self.dtype = np.dtype(dtype)  # compute precision used by search()
        self._x = np.empty((0, self.dim), dtype=np.float32)
        self._norms = np.empty((0,), dtype=self.dtype)

    @property
    def ntotal(self) -> int:
        """Number of stored vectors."""
        return self._x.shape[0]

    def add(self, x: np.ndarray) -> None:
        """Append vectors ``x`` (n, dim); they get indices ntotal .. ntotal + n - 1."""
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {x.shape}")
        x32 = np.ascontiguousarray(x, dtype=np.float32)
        self._x = np.concatenate([self._x, x32]) if self.ntotal else x32.copy()
        self._norms = np.concatenate([self._norms, sq_norms(x32, self.dtype)])

    def search(self, queries: np.ndarray, k: int = 10, batch_size: int | None = None):
        """Exact k-NN of ``queries`` among the stored vectors; see ``knn`` for the outputs."""
        if self.ntotal == 0:
            raise ValueError("index is empty; call add() first")
        return knn(
            queries,
            self._x,
            k=k,
            batch_size=batch_size,
            dtype=self.dtype,
            base_sq_norms=self._norms,
        )

    def nbytes(self) -> int:
        """Bytes of stored original vectors: ntotal x dim x 4 (float32)."""
        return int(self._x.nbytes)

    def norms_nbytes(self) -> int:
        """Bytes of the cached squared norms (reported separately from ``nbytes``)."""
        return int(self._norms.nbytes)
