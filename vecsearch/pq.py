"""Product-quantized approximate nearest-neighbour search."""

from __future__ import annotations

import numpy as np

from vecsearch.exact import _check_k, _topk_rows
from vecsearch.kmeans import assign, kmeans


class PQIndex:
    """Product-quantized index using asymmetric squared-L2 distance tables.

    The vector dimension must be divisible by ``m``. Each sub-space has its own
    ``n_centroids``-entry codebook, and one uint8 code is stored per sub-space.
    """

    def __init__(
        self,
        dim: int,
        m: int = 8,
        n_centroids: int = 256,
        n_iter: int = 25,
        seed: int = 0,
        retain_vectors: bool = False,
    ):
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
            raise ValueError(f"m must be a positive integer, got {m!r}")
        if dim % m:
            raise ValueError(f"dim={dim} must be divisible by m={m}")
        if (
            isinstance(n_centroids, bool)
            or not isinstance(n_centroids, (int, np.integer))
            or not 1 <= n_centroids <= 256
        ):
            raise ValueError(
                f"n_centroids must be an integer in [1, 256], got {n_centroids!r}"
            )
        if (
            isinstance(n_iter, bool)
            or not isinstance(n_iter, (int, np.integer))
            or n_iter < 0
        ):
            raise ValueError(f"n_iter must be a non-negative integer, got {n_iter!r}")
        if not isinstance(retain_vectors, (bool, np.bool_)):
            raise ValueError("retain_vectors must be a boolean")

        self.dim = int(dim)
        self.m = int(m)
        self.n_centroids = int(n_centroids)
        self.n_iter = int(n_iter)
        self.seed = int(seed)
        self.retain_vectors = bool(retain_vectors)
        self.subdim = self.dim // self.m
        self.codebooks_: np.ndarray | None = None
        self.codes_: np.ndarray | None = None
        self._vectors: np.ndarray | None = None

    @property
    def ntotal(self) -> int:
        return 0 if self.codes_ is None else self.codes_.shape[0]

    def fit(self, x: np.ndarray) -> PQIndex:
        """Train one codebook per sub-space and encode all rows in ``x``."""
        vectors = np.asarray(x)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {vectors.shape}")
        if vectors.shape[0] < self.n_centroids:
            raise ValueError(
                f"need at least n_centroids={self.n_centroids} training vectors, "
                f"got {vectors.shape[0]}"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("x contains NaN or infinity")

        vectors32 = np.ascontiguousarray(vectors, dtype=np.float32)
        codebooks = np.empty((self.m, self.n_centroids, self.subdim), dtype=np.float32)
        codes = np.empty((len(vectors32), self.m), dtype=np.uint8)
        for j in range(self.m):
            lo, hi = j * self.subdim, (j + 1) * self.subdim
            result = kmeans(
                vectors32[:, lo:hi],
                self.n_centroids,
                n_iter=self.n_iter,
                seed=self.seed + j,
            )
            codebooks[j] = result.centroids.astype(np.float32)
            labels, _ = assign(vectors32[:, lo:hi], codebooks[j])
            codes[:, j] = labels.astype(np.uint8)

        self.codebooks_ = codebooks
        self.codes_ = codes
        self._vectors = vectors32.copy() if self.retain_vectors else None
        return self

    def approximate_distances(
        self, queries: np.ndarray, batch_size: int = 64
    ) -> np.ndarray:
        """Return asymmetric PQ squared-L2 distances to every indexed vector."""
        self._require_fitted()
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError(
                f"batch_size must be a positive integer, got {batch_size!r}"
            )
        q = np.asarray(queries)
        single = q.ndim == 1
        if single:
            q = q[None, :]
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"expected query shape (n, {self.dim}), got {q.shape}")
        if not np.isfinite(q).all():
            raise ValueError("queries contain NaN or infinity")

        q64 = np.asarray(q, dtype=np.float64)
        codebooks = self.codebooks_.astype(np.float64, copy=False)
        # One contiguous row of codes per sub-space (a temporary copy; the stored
        # codes_ keep their (n, m) uint8 layout and memory accounting).
        codes_by_subspace = np.ascontiguousarray(self.codes_.T)
        distances = np.zeros((len(q64), self.ntotal), dtype=np.float64)
        for start in range(0, len(q64), batch_size):
            stop = min(start + batch_size, len(q64))
            q_sub = q64[start:stop].reshape(-1, self.m, self.subdim)
            delta = q_sub[:, :, None, :] - codebooks[None, :, :, :]
            table = np.einsum("qmkd,qmkd->qmk", delta, delta, optimize=True)
            # (m, batch, K): each sub-space's table is contiguous, so the gathers below
            # read memory sequentially instead of striding across all m tables.
            table = np.ascontiguousarray(table.transpose(1, 0, 2))
            block = np.zeros((stop - start, self.ntotal), dtype=np.float64)
            for j in range(self.m):
                block += np.take(table[j], codes_by_subspace[j], axis=1)
            distances[start:stop] = block
        return distances[0] if single else distances

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return approximate squared-L2 distances and IDs, sorted nearest-first."""
        k = _check_k(k)
        single = np.asarray(queries).ndim == 1
        distances = self.approximate_distances(queries)
        if single:
            distances = distances[None, :]
        kk = min(k, self.ntotal)
        out_d, out_i = _topk_rows(distances, kk)
        if single:
            return out_d[0], out_i[0]
        return out_d, out_i

    def memory_bytes(self) -> dict[str, int]:
        """Stored array sizes, including codebooks and optional retained originals."""
        self._require_fitted()
        codebooks_bytes = int(self.codebooks_.nbytes)
        codes_bytes = int(self.codes_.nbytes)
        vectors_bytes = 0 if self._vectors is None else int(self._vectors.nbytes)
        return {
            "codebooks_bytes": codebooks_bytes,
            "codes_bytes": codes_bytes,
            "original_vectors_bytes": vectors_bytes,
            "total_bytes": codebooks_bytes + codes_bytes + vectors_bytes,
        }

    def nbytes(self) -> int:
        """Total bytes held by the index's NumPy arrays."""
        return self.memory_bytes()["total_bytes"]

    def _require_fitted(self) -> None:
        if self.codebooks_ is None or self.codes_ is None:
            raise ValueError("index is empty; call fit() first")
