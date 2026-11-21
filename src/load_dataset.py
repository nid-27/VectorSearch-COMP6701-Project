"""Simple loader for local SIFT vector files."""

from pathlib import Path

import numpy as np


VECTOR_DIM = 128


def read_fvecs(filename):
    """Read a standard SIFT .fvecs file."""
    data = np.fromfile(filename, dtype=np.uint8)
    if data.size == 0:
        raise ValueError("SIFT file is empty")

    vectors = []
    offset = 0

    while offset < len(data):
        if len(data) - offset < 4:
            raise ValueError("SIFT file contains an incomplete header")

        dimension = int(
            np.frombuffer(data, dtype="<i4", count=1, offset=offset)[0]
        )
        offset += 4
        if dimension != VECTOR_DIM:
            raise ValueError(
                f"Expected {VECTOR_DIM} dimensions, found {dimension}"
            )

        vector_size = dimension * 4
        if offset + vector_size > len(data):
            raise ValueError("SIFT file contains an incomplete vector")

        vector = np.frombuffer(
            data, dtype="<f4", count=dimension, offset=offset
        ).copy()
        vectors.append(vector)
        offset += vector_size

    return np.vstack(vectors)


def read_npy(filename):
    """Read a NumPy array from a .npy file."""
    return np.load(filename, allow_pickle=False)


def validate_vectors(vectors, name):
    """Convert vectors to float32 and validate their shape."""
    vectors = np.asarray(vectors)

    if vectors.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    if vectors.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"{name} must have shape (N, {VECTOR_DIM}), "
            f"got {vectors.shape}"
        )
    if vectors.shape[0] == 0:
        raise ValueError(f"{name} contains no vectors")

    try:
        vectors = vectors.astype(np.float32)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain numerical values")

    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} contains NaN or infinity")

    return vectors


def select_subset(vectors, size, seed):
    """Randomly select a fixed subset of vectors."""
    if size is None:
        return vectors

    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise ValueError("Subset size must be an integer or None")

    size = int(size)
    if size <= 0:
        raise ValueError("Subset size must be greater than zero")
    if size > len(vectors):
        raise ValueError(
            f"Subset size {size} exceeds available vectors ({len(vectors)})"
        )

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(vectors), size=size, replace=False)
    return vectors[indices]


def load_sift_dataset(
    dataset_dir="data",
    num_database_vectors=None,
    num_query_vectors=None,
    random_seed=None,
):
    """
    Load a local SIFT database and query set.

    The expected files are:

        data/siftsmall_base.fvecs
        data/siftsmall_query.fvecs

    .npy files with names sift_base.npy and sift_query.npy are also supported.

    Parameters
    ----------
    dataset_dir : str or Path
        Directory containing the SIFT files.
    num_database_vectors : int or None
        Number of database vectors to select. None loads all vectors.
    num_query_vectors : int or None
        Number of query vectors to select. None loads all vectors.
    random_seed : int or None
        Seed used for reproducible subset selection.

    Returns
    -------
    database : numpy.ndarray
        Shape (N, 128), dtype float32.
    queries : numpy.ndarray
        Shape (Q, 128), dtype float32.

    Example
    -------
    database, queries = load_sift_dataset(
        "data",
        num_database_vectors=10000,
        num_query_vectors=100,
        random_seed=42,
    )
    """
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    search_dirs = [dataset_dir]
    sift_dir = dataset_dir / "sift"
    if sift_dir.is_dir():
        search_dirs.append(sift_dir)

    def find_file(names):
        for directory in search_dirs:
            for name in names:
                filename = directory / name
                if filename.is_file():
                    return filename
        raise FileNotFoundError(
            f"SIFT file not found. Expected one of: {', '.join(names)}"
        )

    base_file = find_file(
        ("siftsmall_base.fvecs", "sift_base.fvecs", "base.fvecs",
         "siftsmall_base.npy", "sift_base.npy", "base.npy")
    )
    query_file = find_file(
        ("siftsmall_query.fvecs", "sift_query.fvecs", "query.fvecs",
         "siftsmall_query.npy", "sift_query.npy", "query.npy")
    )

    def read_file(filename):
        if filename.suffix == ".fvecs":
            return read_fvecs(filename)
        if filename.suffix == ".npy":
            return read_npy(filename)
        raise ValueError(f"Unsupported SIFT file format: {filename}")

    database = validate_vectors(read_file(base_file), "Database")
    queries = validate_vectors(read_file(query_file), "Queries")

    database = select_subset(database, num_database_vectors, random_seed)
    queries = select_subset(queries, num_query_vectors, random_seed)

    return database, queries
