
import numpy as np


def recall_at_k(predicted: np.ndarray, truth: np.ndarray, k: int) -> float:
    """
    Calculate mean Recall@K across multiple queries.

    Recall@K measures the fraction of the exact top-K results
    that are also present in the approximate top-K results.

    Args:
        predicted: 2D array containing approximate result IDs.
        truth: 2D array containing exact result IDs.
        k: Number of top results to evaluate.

    Returns:
        Mean Recall@K across all queries.

    Raises:
        ValueError: If the input arrays or K are invalid.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a positive integer")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    predicted = np.asarray(predicted)
    truth = np.asarray(truth)

    if predicted.ndim != 2 or truth.ndim != 2:
        raise ValueError("predicted and truth must be 2D arrays")

    if predicted.shape[0] != truth.shape[0]:
        raise ValueError("predicted and truth must contain the same number of queries")

    if predicted.shape[0] == 0:
        raise ValueError("Input arrays must contain at least one query")

    if predicted.shape[1] < k or truth.shape[1] < k:
        raise ValueError("Both arrays must contain at least k results per query")

    recalls = []

    for row in range(truth.shape[0]):
        predicted_ids = predicted[row, :k].tolist()
        truth_ids = truth[row, :k].tolist()

        if len(set(predicted_ids)) != k:
            raise ValueError("predicted results must not contain duplicate IDs in the top K")

        if len(set(truth_ids)) != k:
            raise ValueError("truth results must not contain duplicate IDs in the top K")

        relevant_found = len(set(predicted_ids) & set(truth_ids))
        recalls.append(relevant_found / k)

    return float(np.mean(recalls))
