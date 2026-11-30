"""k-means clustering (Lloyd's algorithm), implemented from scratch with NumPy/SciPy.

"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse

from vecsearch.exact import knn


@dataclass
class KMeansResult:
    """Output of ``kmeans``.

    centroids : (k, d) float64 final centroids.
    labels : (n,) int64, index of the nearest final centroid for every point.
    inertia : float, sum of squared distances of points to their centroid (final).
    inertia_history : inertia after initialisation and after every iteration (len n_iter + 1).
    n_iter : number of update+assignment rounds performed.
    converged : True if stopped by ``tol`` or no label change (not by the iteration limit).
    stop_reason : "no_label_change" | "tol" | "max_iter".
    n_empty_reseeds : total number of empty-cluster re-seeds over the run.
    """

    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    inertia_history: list = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    stop_reason: str = ""
    n_empty_reseeds: int = 0


def assign(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-centroid lookup (exact, squared L2, float64).

    """
    d, i = knn(x, centroids, k=1, dtype=np.float64)
    if d.ndim == 1:  # single 1-D point
        return i, d
    return i[:, 0], d[:, 0]


# --------------------------------------------------------------------------------------------
# Initialisation
# --------------------------------------------------------------------------------------------

def _init_random(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k distinct data points chosen uniformly at random."""
    return x[rng.choice(len(x), size=k, replace=False)].copy()


def _init_kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ initialisation: first centroid uniform, subsequent centroids weighted by squared distance to nearest existing centroid.
    """
    n = len(x)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    chosen = np.zeros(n, dtype=bool)
    first = rng.integers(n)
    centers[0] = x[first]
    chosen[first] = True
    # Direct differences (not the norm expansion): exact and never negative.
    d2 = ((x - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        total = d2.sum()
        if total > 0:
            idx = rng.choice(n, p=d2 / total)
        else:
            idx = rng.choice(np.flatnonzero(~chosen))
        centers[j] = x[idx]
        chosen[idx] = True
        np.minimum(d2, ((x - centers[j]) ** 2).sum(axis=1), out=d2)
    return centers


# --------------------------------------------------------------------------------------------
# Lloyd iterations
# --------------------------------------------------------------------------------------------

def _reseed_empty(labels: np.ndarray, d2: np.ndarray, k: int) -> int:
    """Re-seed empty clusters in place by moving the worst-fit points into them.

    """
    counts = np.bincount(labels, minlength=k)
    empty = np.flatnonzero(counts == 0)
    if empty.size == 0:
        return 0
    order = np.argsort(-d2, kind="stable")  # largest error first, ties -> smaller index
    pos = 0
    for c in empty:
        while counts[labels[order[pos]]] < 2:
            pos += 1  # always terminates: n >= k guarantees a cluster with >= 2 points
        p = order[pos]
        counts[labels[p]] -= 1
        labels[p] = c
        counts[c] = 1
        d2[p] = 0.0
        pos += 1
    return int(empty.size)


def _update_centroids(x: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Mean of the points in every cluster (all clusters must be non-empty).

    """
    n = len(x)
    onehot = scipy.sparse.csr_matrix(
        (np.ones(n), (labels, np.arange(n))), shape=(k, n)
    )
    sums = onehot @ x
    counts = np.bincount(labels, minlength=k)
    return sums / counts[:, None]


def kmeans(
    x: np.ndarray,
    k: int,
    n_iter: int = 25,
    tol: float = 1e-4,
    init: str | np.ndarray = "k-means++",
    seed: int = 0,
) -> KMeansResult:
    """Cluster ``x`` into ``k`` groups with Lloyd's algorithm.

    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"x must be a non-empty 2-D array, got shape {x.shape}")
    n, d = x.shape
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if k > n:
        raise ValueError(f"k={k} clusters requested but only n={n} training points; need k <= n")
    if n_iter < 0:
        raise ValueError(f"n_iter must be >= 0, got {n_iter}")
    if tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}")

    rng = np.random.default_rng(seed)
    if isinstance(init, str):
        if init == "k-means++":
            centroids = _init_kmeanspp(x, k, rng)
        elif init == "random":
            centroids = _init_random(x, k, rng)
        else:
            raise ValueError(f"init must be 'k-means++', 'random' or an array, got {init!r}")
    else:
        centroids = np.array(init, dtype=np.float64)  # copy: never modify the caller's array
        if centroids.shape != (k, d):
            raise ValueError(f"init array must have shape ({k}, {d}), got {centroids.shape}")

    labels, d2 = assign(x, centroids)
    history = [float(d2.sum())]
    n_reseeds = 0
    stop_reason = "max_iter"
    rounds = 0

    for rounds in range(1, n_iter + 1):
        n_reseeds += _reseed_empty(labels, d2, k)
        centroids = _update_centroids(x, labels, k)
        new_labels, d2 = assign(x, centroids)
        inertia = float(d2.sum())
        prev = history[-1]
        history.append(inertia)

        unchanged = np.array_equal(new_labels, labels)
        labels = new_labels
        has_empty = np.bincount(labels, minlength=k).min() == 0
        if has_empty and inertia > 0:
            continue
        if unchanged:
            stop_reason = "no_label_change"
            break
        if prev - inertia <= tol * prev:
            stop_reason = "tol"
            break

    return KMeansResult(
        centroids=centroids,
        labels=labels.astype(np.int64),
        inertia=history[-1],
        inertia_history=history,
        n_iter=rounds,
        converged=stop_reason != "max_iter",
        stop_reason=stop_reason,
        n_empty_reseeds=n_reseeds,
    )
