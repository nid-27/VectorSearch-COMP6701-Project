"""Data loading and generation for the vector-search project.

"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Single place where the dataset location is defined (CLAUDE.md section 1.1).
# Relative to the repository root; scripts expose it as a --data-root argument.
DEFAULT_SIFT_ROOT = "data/sift"

SIFT_BASE_FILE = "siftsmall_base.fvecs"
SIFT_QUERY_FILE = "siftsmall_query.fvecs"
SIFT_DIM = 128
SIFT_N_BASE = 10_000
SIFT_N_QUERY = 100


# --------------------------------------------------------------------------------------------
# .fvecs / .ivecs I/O
# --------------------------------------------------------------------------------------------

def _read_vecs(path: str | Path, value_dtype: str) -> np.ndarray:
    """Read a TEXMEX *vecs file whose values are 4-byte ``value_dtype`` ('<f4' or '<i4')."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    words = np.fromfile(path, dtype="<i4")
    if words.size == 0:
        raise ValueError(f"{path}: file is empty")

    d = int(words[0])
    if d <= 0:
        raise ValueError(f"{path}: invalid dimension header {d} (must be a positive int32)")
    if words.size % (d + 1) != 0:
        raise ValueError(
            f"{path}: file size ({words.size * 4} bytes) is not a whole number of records of "
            f"{(d + 1) * 4} bytes (dimension {d}); the file is truncated or malformed"
        )

    table = words.reshape(-1, d + 1)
    headers = table[:, 0]
    bad = np.flatnonzero(headers != d)
    if bad.size:
        raise ValueError(
            f"{path}: vector {bad[0]} has dimension header {headers[bad[0]]}, expected {d}; "
            "all vectors in a file must have the same dimension"
        )

    # Reinterpret the 4-byte value words with the right type (no conversion of the bits),
    # then copy into a native-endian, C-contiguous array.
    values = table[:, 1:].view(value_dtype)
    native = np.float32 if value_dtype == "<f4" else np.int32
    return np.ascontiguousarray(values, dtype=native)


def read_fvecs(path: str | Path) -> np.ndarray:
    """Read an ``.fvecs`` file into a ``(n, d)`` float32 array.

    """
    return _read_vecs(path, "<f4")


def read_ivecs(path: str | Path) -> np.ndarray:
    """Read an ``.ivecs`` file into a ``(n, d)`` int32 array (same error behaviour as ``read_fvecs``)."""
    return _read_vecs(path, "<i4")


def _write_vecs(path: str | Path, x: np.ndarray, value_dtype: str) -> None:
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"expected a 2-D array with at least one column, got shape {x.shape}")
    n, d = x.shape
    table = np.empty((n, d + 1), dtype="<i4")
    table[:, 0] = d
    table[:, 1:] = x.astype(value_dtype).view("<i4")
    table.tofile(Path(path))


def write_fvecs(path: str | Path, x: np.ndarray) -> None:
    """Write a ``(n, d)`` array to ``path`` in ``.fvecs`` format (values cast to float32)."""
    _write_vecs(path, x, "<f4")


def write_ivecs(path: str | Path, x: np.ndarray) -> None:
    """Write a ``(n, d)`` array to ``path`` in ``.ivecs`` format (values cast to int32)."""
    _write_vecs(path, x, "<i4")


# --------------------------------------------------------------------------------------------
# SIFT10K loader
# --------------------------------------------------------------------------------------------

def _check_sift_array(name: str, x: np.ndarray, expected_shape: tuple[int, int]) -> None:
    if x.shape != expected_shape:
        raise ValueError(f"SIFT {name}: expected shape {expected_shape}, got {x.shape}")
    if x.dtype != np.float32:
        raise ValueError(f"SIFT {name}: expected dtype float32, got {x.dtype}")
    if not np.isfinite(x).all():
        raise ValueError(f"SIFT {name}: contains NaN or infinite values")
    if (x < 0).any():
        raise ValueError(f"SIFT {name}: contains negative values (SIFT descriptors are >= 0)")


def load_sift(root: str | Path = DEFAULT_SIFT_ROOT) -> dict[str, np.ndarray]:
    """Load the SIFT10K ("siftsmall") base and query vectors.

    Only ``siftsmall_base.fvecs`` and ``siftsmall_query.fvecs`` are used (CLAUDE.md 1.1);
    the learn set and the official ground truth are deliberately ignored.

    Parameters
    ----------
    root : directory containing the two files (default ``data/sift``).

    Returns
    -------
    dict with keys ``"base"`` (10000, 128) and ``"query"`` (100, 128), both float32,
    finite and non-negative (checked; ``ValueError`` otherwise).
    """
    root = Path(root)
    out: dict[str, np.ndarray] = {}
    for key, fname, n in (("base", SIFT_BASE_FILE, SIFT_N_BASE),
                          ("query", SIFT_QUERY_FILE, SIFT_N_QUERY)):
        path = root / fname
        if not path.is_file():
            raise FileNotFoundError(
                f"SIFT file not found: {path}\n"
                f"Download ANN_SIFT10K (siftsmall.tar.gz) from the TEXMEX corpus "
                f"(http://corpus-texmex.irisa.fr/) and place {fname} in {DEFAULT_SIFT_ROOT}/ "
                f"(or pass the folder containing it as root / --data-root)."
            )
        x = read_fvecs(path)
        _check_sift_array(key, x, (n, SIFT_DIM))
        out[key] = x
    return out


# --------------------------------------------------------------------------------------------
# Subsets and synthetic data
# --------------------------------------------------------------------------------------------

def subset(x: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproducible random subset of ``n`` rows of ``x``.

    The indices are the first ``n`` entries of one seeded permutation of ``range(len(x))``,
    sorted ascending. Consequences (all intentional, and tested):

    - same ``(n, seed)`` -> identical subset;
    - for a fixed seed, subsets are **nested**: the n=1000 subset is contained in the n=2000
      subset, etc. So when the database size grows, we only *add* vectors, which keeps the
      size sweep a one-factor-at-a-time experiment;
    - ``n == len(x)`` returns the data in its original order (indices ``0..len(x)-1``).

    Returns
    -------
    (x[idx], idx) with ``idx`` an int64 array of shape (n,).
    """
    x = np.asarray(x)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    if not 1 <= n <= len(x):
        raise ValueError(f"n must be in [1, {len(x)}], got {n}")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.permutation(len(x))[:n]).astype(np.int64)
    return x[idx], idx


def synthetic_blobs(
    n: int,
    d: int,
    n_centers: int,
    seed: int,
    cluster_std: float = 1.0,
    center_box: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeded isotropic Gaussian blobs with known centres (for tests).

    Centres are drawn uniformly from ``[-center_box, center_box]^d``; points are assigned to
    centres in a balanced way (sizes differ by at most one) and then shuffled; each point is
    its centre plus ``N(0, cluster_std^2 I)`` noise.

    Returns
    -------
    x : (n, d) float64, labels : (n,) int64 true centre index, centers : (n_centers, d) float64
    """
    if n_centers < 1 or n < n_centers:
        raise ValueError(f"need 1 <= n_centers <= n, got n={n}, n_centers={n_centers}")
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-center_box, center_box, size=(n_centers, d))
    labels = rng.permutation(np.arange(n) % n_centers).astype(np.int64)
    x = centers[labels] + rng.normal(scale=cluster_std, size=(n, d))
    return x, labels, centers
