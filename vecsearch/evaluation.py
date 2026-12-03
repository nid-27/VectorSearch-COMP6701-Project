"""Evaluation helpers for approximate nearest-neighbour search."""
from __future__ import annotations

import numpy as np


def recall_at_k(predicted_ids: np.ndarray, ground_truth_ids: np.ndarray, k: int = 10) -> float:
    """Mean per-query fraction of exact top-k neighbours present in predicted top-k.

    Query rows are compared as sets, so ordering does not affect recall. Duplicate
    predicted IDs do not earn additional credit. If fewer than k ground-truth IDs
    are supplied, the available number is used.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    pred = np.asarray(predicted_ids)
    truth = np.asarray(ground_truth_ids)
    if pred.ndim == 1:
        pred = pred[None, :]
    if truth.ndim == 1:
        truth = truth[None, :]
    if pred.ndim != 2 or truth.ndim != 2:
        raise ValueError("predicted_ids and ground_truth_ids must be 1-D or 2-D")
    if pred.shape[0] != truth.shape[0]:
        raise ValueError("predicted_ids and ground_truth_ids must have the same query count")
    kk = min(int(k), pred.shape[1], truth.shape[1])
    if kk == 0:
        raise ValueError("at least one predicted and ground-truth neighbour is required")
    scores = []
    for p, t in zip(pred[:, :kk], truth[:, :kk]):
        expected = set(np.asarray(t).tolist())
        scores.append(len(set(np.asarray(p).tolist()) & expected) / len(expected))
    return float(np.mean(scores))


def pq_storage_bytes(index, retain_original: np.ndarray | None = None) -> dict[str, int]:
    """Report actual ndarray storage for PQ codes/codebooks and optional originals."""
    index._require_fitted()
    codes = int(index.codes_.nbytes)
    codebooks = int(index.codebooks_.nbytes)
    originals = 0 if retain_original is None else int(np.asarray(retain_original).nbytes)
    return {
        "codes_bytes": codes,
        "codebooks_bytes": codebooks,
        "retained_original_bytes": originals,
        "total_bytes": codes + codebooks + originals,
    }


def validate_pq_configuration(dim: int, n_train: int, m: int, n_centroids: int) -> None:
    """Validate an experiment configuration before allocating/training an index."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("dim must be a positive integer")
    if isinstance(n_train, bool) or not isinstance(n_train, (int, np.integer)) or n_train < 1:
        raise ValueError("n_train must be a positive integer")
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("m must be a positive integer")
    if dim % m:
        raise ValueError(f"dimension {dim} must be divisible by m={m}")
    if isinstance(n_centroids, bool) or not isinstance(n_centroids, (int, np.integer)) or not 1 <= n_centroids <= 256:
        raise ValueError("n_centroids must be an integer in [1, 256]")
    if n_centroids > n_train:
        raise ValueError(f"n_centroids={n_centroids} exceeds training size {n_train}")
