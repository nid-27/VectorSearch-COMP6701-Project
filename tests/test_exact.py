"""Tests for vecsearch.exact. Run: python -m unittest tests.test_exact  (from the repo root)."""

import unittest
from pathlib import Path

import numpy as np

from vecsearch.data import DEFAULT_SIFT_ROOT, load_sift
from vecsearch.exact import ExactIndex, knn

SIFT_AVAILABLE = (Path(DEFAULT_SIFT_ROOT) / "siftsmall_base.fvecs").is_file()


def naive_knn(queries, base, k):
    """Reference implementation: explicit double loop with np.linalg.norm, float64.
    Used to check correctness of the main knn() implementation on small random data.
    """
    queries = np.asarray(queries, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    dist = np.empty((len(queries), len(base)))
    for i, q in enumerate(queries):
        for j, x in enumerate(base):
            dist[i, j] = np.linalg.norm(q - x) ** 2
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(dist, idx, axis=1), idx


class TestKnnCorrectness(unittest.TestCase):
    def test_matches_naive_random_data(self):  # check 1
        rng = np.random.default_rng(0)
        base = rng.normal(size=(300, 16))
        queries = rng.normal(size=(25, 16))
        for k in (1, 5, 10):
            d, i = knn(queries, base, k=k)
            d_ref, i_ref = naive_knn(queries, base, k)
            np.testing.assert_array_equal(i, i_ref)
            np.testing.assert_allclose(d, d_ref, rtol=1e-10, atol=1e-10)

    def test_matches_naive_with_many_exact_ties(self):  # check 1 + tie-breaking
        # Small integer grid -> lots of duplicate points and exactly equal distances.
        # Integer data makes float64 arithmetic exact, so any index difference would be a
        # tie-breaking bug, not rounding.
        rng = np.random.default_rng(1)
        base = rng.integers(0, 3, size=(200, 2)).astype(np.float64)
        queries = rng.integers(0, 3, size=(30, 2)).astype(np.float64)
        for k in (1, 3, 10, 50):
            d, i = knn(queries, base, k=k)
            d_ref, i_ref = naive_knn(queries, base, k)
            np.testing.assert_array_equal(i, i_ref)
            np.testing.assert_array_equal(d, d_ref)

    def test_tie_break_by_smaller_index(self):
        base = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]], dtype=np.float64)
        d, i = knn(np.zeros(2), base, k=3)
        np.testing.assert_array_equal(i, [0, 1, 2])
        np.testing.assert_array_equal(d, [1, 1, 1])
        _, i1 = knn(np.zeros(2), base, k=1)
        np.testing.assert_array_equal(i1, [0])

    def test_batch_size_does_not_change_results(self):  # check 2
        rng = np.random.default_rng(2)
        base = rng.normal(size=(500, 8)).astype(np.float32)
        queries = rng.normal(size=(37, 8)).astype(np.float32)
        d_ref, i_ref = knn(queries, base, k=10, batch_size=None)
        for bs in (1, 7, 36, 37, 1000):
            d, i = knn(queries, base, k=10, batch_size=bs)
            np.testing.assert_array_equal(i, i_ref, err_msg=f"batch_size={bs}")
            np.testing.assert_allclose(d, d_ref, rtol=1e-12, atol=0, err_msg=f"batch_size={bs}")

    def test_query_in_base_returns_itself(self):  # check 3
        rng = np.random.default_rng(3)
        base = rng.normal(size=(200, 12))
        rows = [0, 17, 199]
        d, i = knn(base[rows], base, k=5)
        np.testing.assert_array_equal(i[:, 0], rows)
        np.testing.assert_array_equal(d[:, 0], 0.0)

    def test_sorted_shapes_and_nonnegative(self):  # check 4
        rng = np.random.default_rng(4)
        base = rng.normal(size=(100, 6))
        queries = rng.normal(size=(9, 6))
        d, i = knn(queries, base, k=10)
        self.assertEqual(d.shape, (9, 10))
        self.assertEqual(i.shape, (9, 10))
        self.assertEqual(i.dtype, np.int64)
        self.assertTrue(np.all(np.diff(d, axis=1) >= 0))
        self.assertTrue(np.all(d >= 0))

    def test_k_larger_than_n(self):  # check 4
        rng = np.random.default_rng(5)
        base = rng.normal(size=(7, 3))
        d, i = knn(rng.normal(size=(4, 3)), base, k=10)
        self.assertEqual(d.shape, (4, 7))
        for row in i:
            self.assertEqual(sorted(row.tolist()), list(range(7)))  # every point exactly once

    def test_single_1d_query(self):  # check 4
        rng = np.random.default_rng(6)
        base = rng.normal(size=(50, 4))
        q = rng.normal(size=4)
        d, i = knn(q, base, k=3)
        self.assertEqual(d.shape, (3,))
        self.assertEqual(i.shape, (3,))
        d2, i2 = knn(q[None, :], base, k=3)
        np.testing.assert_array_equal(i, i2[0])

    def test_clamps_cancellation_to_zero(self):
        # Large-norm duplicates: the expansion ||q||^2 - 2q.x + ||x||^2 cancels to ~0 and
        # can come out slightly negative in float32 before clamping.
        rng = np.random.default_rng(7)
        base = (1e4 + rng.normal(size=(50, 32))).astype(np.float32)
        for dtype in (np.float32, np.float64):
            d, i = knn(base, base, k=1, dtype=dtype)
            self.assertTrue(np.all(d >= 0))

    def test_float32_mode_close_to_float64(self):
        rng = np.random.default_rng(8)
        base = rng.normal(size=(300, 16)).astype(np.float32)
        q = rng.normal(size=(20, 16)).astype(np.float32)
        d64, _ = knn(q, base, k=10, dtype=np.float64)
        d32, _ = knn(q, base, k=10, dtype=np.float32)
        self.assertEqual(d32.dtype, np.float32)
        np.testing.assert_allclose(d32, d64, rtol=1e-4, atol=1e-4)

    def test_input_validation(self):
        base = np.zeros((5, 3))
        with self.assertRaises(ValueError):
            knn(np.zeros((2, 4)), base)          # dimension mismatch
        for bad_k in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                knn(np.zeros((2, 3)), base, k=bad_k)
        with self.assertRaises(ValueError):
            knn(np.zeros((2, 3)), np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            knn(np.zeros((2, 3)), base, batch_size=0)


class TestExactIndex(unittest.TestCase):
    def test_matches_knn_and_incremental_add(self):
        rng = np.random.default_rng(10)
        base = rng.normal(size=(400, 10)).astype(np.float32)
        queries = rng.normal(size=(15, 10)).astype(np.float32)
        index = ExactIndex(10)
        index.add(base[:150])
        index.add(base[150:])  # indices continue from 150
        self.assertEqual(index.ntotal, 400)
        d, i = index.search(queries, k=10)
        d_ref, i_ref = knn(queries, base, k=10)
        np.testing.assert_array_equal(i, i_ref)
        np.testing.assert_allclose(d, d_ref, rtol=1e-12)

    def test_nbytes(self):
        index = ExactIndex(128)
        index.add(np.zeros((1000, 128), dtype=np.float64))  # stored as float32 regardless
        self.assertEqual(index.nbytes(), 1000 * 128 * 4)
        self.assertEqual(index.norms_nbytes(), 1000 * 8)

    def test_errors(self):
        index = ExactIndex(4)
        with self.assertRaises(ValueError):
            index.search(np.zeros(4))  # empty index
        with self.assertRaises(ValueError):
            index.add(np.zeros((3, 5)))  # wrong dim


@unittest.skipUnless(SIFT_AVAILABLE, f"SIFT files not found in {DEFAULT_SIFT_ROOT}/")
class TestRealSift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_sift()

    def test_float32_vs_float64_top10(self):  # check 5
        base, query = self.data["base"], self.data["query"]
        d64, i64 = knn(query, base, k=10, dtype=np.float64)
        d32, i32 = knn(query, base, k=10, dtype=np.float32)

        mismatched = np.flatnonzero((i32 != i64).any(axis=1))
        print(f"\n  [SIFT10K] float32 vs float64 top-10: {len(mismatched)}/100 queries differ "
              f"in neighbour ids/order")

        # Whatever float32 returns must still be a correct top-10 when re-scored exactly:
        # its float64 distances must equal the float64 top-10 distances (differences may only
        # be swaps between exactly tied neighbours).
        rescored = ((query[:, None, :].astype(np.float64)
                     - base[i32].astype(np.float64)) ** 2).sum(axis=2)
        np.testing.assert_array_equal(rescored, d64)

        # Ground truth is unique: no query has a tie at the top-10 boundary under float64.
        d11, _ = knn(query, base, k=11, dtype=np.float64)
        n_boundary_ties = int((d11[:, 9] == d11[:, 10]).sum())
        print(f"  [SIFT10K] queries with an exact tie between 10th and 11th neighbour: "
              f"{n_boundary_ties}")

    def test_float64_matches_direct_differences(self):
        # Independent check of the norm expansion on real data: compute ||q - x||^2 directly.
        base, query = self.data["base"], self.data["query"][:20]
        direct = ((query[:, None, :].astype(np.float64)
                   - base[None, :, :].astype(np.float64)) ** 2).sum(axis=2)
        idx_ref = np.argsort(direct, axis=1, kind="stable")[:, :10]
        d, i = knn(query, base, k=10)
        np.testing.assert_array_equal(i, idx_ref)
        np.testing.assert_array_equal(d, np.take_along_axis(direct, idx_ref, axis=1))


if __name__ == "__main__":
    unittest.main()
