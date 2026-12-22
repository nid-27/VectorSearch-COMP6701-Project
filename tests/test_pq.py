"""Tests for product-quantized search."""

import unittest

import numpy as np

from vecsearch.pq import PQIndex


class TestPQIndex(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.base = rng.normal(size=(80, 8)).astype(np.float32)
        self.queries = rng.normal(size=(5, 8)).astype(np.float32)

    def test_codes_and_lookup_distances_match_decoded_vectors(self):
        index = PQIndex(8, m=2, n_centroids=4, n_iter=5, seed=3).fit(self.base)
        self.assertEqual(index.codes_.shape, (80, 2))
        self.assertEqual(index.codes_.dtype, np.uint8)
        self.assertEqual(index.codebooks_.shape, (2, 4, 4))

        query = self.queries[0].astype(np.float64)
        decoded = np.concatenate(
            [index.codebooks_[j, index.codes_[:, j]] for j in range(index.m)], axis=1
        ).astype(np.float64)
        expected = ((decoded - query) ** 2).sum(axis=1)
        np.testing.assert_allclose(index.approximate_distances(query), expected)

    def test_lookup_distances_match_decoded_vectors_with_many_subspaces(self):
        # Many sub-spaces and a large codebook exercise the per-sub-space table layout.
        rng = np.random.default_rng(7)
        base = rng.normal(size=(600, 64)).astype(np.float32)
        queries = rng.normal(size=(9, 64)).astype(np.float32)
        index = PQIndex(64, m=16, n_centroids=256, n_iter=2, seed=1).fit(base)
        decoded = np.concatenate(
            [index.codebooks_[j, index.codes_[:, j]] for j in range(index.m)], axis=1
        ).astype(np.float64)
        expected = ((queries.astype(np.float64)[:, None, :] - decoded[None]) ** 2).sum(axis=2)
        for batch_size in (1, 4, 64):
            np.testing.assert_allclose(
                index.approximate_distances(queries, batch_size=batch_size),
                expected,
                rtol=1e-12,
                atol=1e-9,
            )

    def test_search_is_sorted_and_returns_lookup_topk(self):
        index = PQIndex(8, m=4, n_centroids=3, n_iter=3, seed=0).fit(self.base)
        distances = index.approximate_distances(self.queries)
        np.testing.assert_array_equal(
            index.approximate_distances(self.queries, batch_size=1), distances
        )
        got_d, got_i = index.search(self.queries, k=7)
        expected_i = np.argsort(distances, axis=1, kind="stable")[:, :7]
        np.testing.assert_array_equal(got_i, expected_i)
        np.testing.assert_array_equal(
            got_d, np.take_along_axis(distances, expected_i, axis=1)
        )
        self.assertTrue(np.all(np.diff(got_d, axis=1) >= 0))

    def test_single_query_and_k_larger_than_database(self):
        index = PQIndex(8, m=2, n_centroids=2, n_iter=2).fit(self.base[:6])
        d, i = index.search(self.queries[0], k=10)
        self.assertEqual(d.shape, (6,))
        self.assertEqual(i.shape, (6,))
        np.testing.assert_array_equal(
            i, np.argsort(index.approximate_distances(self.queries[0]))
        )

    def test_memory_includes_codebooks_codes_and_optional_originals(self):
        compressed = PQIndex(8, m=2, n_centroids=4, n_iter=1).fit(self.base)
        memory = compressed.memory_bytes()
        self.assertEqual(memory["codebooks_bytes"], 2 * 4 * 4 * 4)
        self.assertEqual(memory["codes_bytes"], 80 * 2)
        self.assertEqual(memory["original_vectors_bytes"], 0)
        self.assertEqual(compressed.nbytes(), 2 * 4 * 4 * 4 + 80 * 2)

        retained = PQIndex(8, m=2, n_centroids=4, n_iter=1, retain_vectors=True).fit(
            self.base
        )
        self.assertEqual(
            retained.memory_bytes()["original_vectors_bytes"], self.base.nbytes
        )
        self.assertEqual(
            retained.nbytes(),
            compressed.nbytes() + self.base.nbytes,
        )

    def test_errors(self):
        with self.assertRaises(ValueError):
            PQIndex(7, m=2)
        with self.assertRaises(ValueError):
            PQIndex(8, m=0)
        with self.assertRaises(ValueError):
            PQIndex(8, m=2, n_centroids=257)
        index = PQIndex(8, m=2, n_centroids=4)
        with self.assertRaisesRegex(ValueError, "call fit"):
            index.search(self.queries)
        with self.assertRaisesRegex(ValueError, "at least n_centroids"):
            index.fit(self.base[:3])
        with self.assertRaisesRegex(ValueError, "expected shape"):
            index.fit(np.zeros((10, 7)))
        with self.assertRaisesRegex(ValueError, "NaN"):
            index.fit(np.full((10, 8), np.nan))
        index.fit(self.base)
        with self.assertRaisesRegex(ValueError, "queries contain"):
            index.search(np.full(8, np.inf))


if __name__ == "__main__":
    unittest.main()
