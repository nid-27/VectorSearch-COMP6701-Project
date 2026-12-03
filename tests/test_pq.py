"""Correctness and validation tests for PQ/ADC and evaluation helpers."""
import unittest
import numpy as np

from vecsearch.evaluation import pq_storage_bytes, recall_at_k, validate_pq_configuration
from vecsearch.exact import knn
from vecsearch.pq import PQIndex


class TestPQADC(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.base = rng.normal(size=(80, 8)).astype(np.float32)
        self.queries = rng.normal(size=(5, 8)).astype(np.float32)

    def test_code_shapes_dtypes_and_reconstruction(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=5, seed=2).fit(self.base)
        self.assertEqual(index.codes_.shape, (80, 4))
        self.assertEqual(index.codes_.dtype, np.uint8)
        self.assertEqual(index.codebooks_.shape, (4, 8, 2))
        self.assertEqual(index.codebooks_.dtype, np.float32)
        self.assertTrue(np.all(index.codes_ < 8))

    def test_adc_lookup_matches_explicit_reconstruction_distances(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=5, seed=2).fit(self.base)
        q = self.queries[0]
        approx = index.approximate_distances(q)
        reconstructed = np.concatenate([
            index.codebooks_[j, index.codes_[:, j]] for j in range(index.m)
        ], axis=1)
        expected = np.sum((reconstructed.astype(np.float64) - q.astype(np.float64)) ** 2, axis=1)
        np.testing.assert_allclose(approx, expected, rtol=1e-10, atol=1e-10)

    def test_batch_and_single_query_agree(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=4, seed=3).fit(self.base)
        batch = index.approximate_distances(self.queries, batch_size=2)
        for i in range(len(self.queries)):
            np.testing.assert_allclose(batch[i], index.approximate_distances(self.queries[i]))

    def test_search_is_sorted_and_ids_are_valid(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=4, seed=3).fit(self.base)
        distances, ids = index.search(self.queries, k=10)
        self.assertEqual(ids.shape, (5, 10))
        self.assertEqual(distances.shape, (5, 10))
        self.assertTrue(np.all(np.diff(distances, axis=1) >= -1e-12))
        self.assertTrue(np.all((ids >= 0) & (ids < len(self.base))))

    def test_search_single_query_matches_batch(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=4, seed=3).fit(self.base)
        batch_d, batch_i = index.search(self.queries, k=7)
        one_d, one_i = index.search(self.queries[0], k=7)
        np.testing.assert_allclose(one_d, batch_d[0])
        np.testing.assert_array_equal(one_i, batch_i[0])

    def test_exact_search_ground_truth_and_recall_bounds(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=5, seed=2).fit(self.base)
        _, truth = knn(self.queries, self.base, k=10)
        _, pred = index.search(self.queries, k=10)
        recall = recall_at_k(pred, truth, k=10)
        self.assertGreaterEqual(recall, 0.0)
        self.assertLessEqual(recall, 1.0)
        self.assertEqual(recall_at_k(truth, truth, k=10), 1.0)

    def test_storage_counts_codes_and_codebooks(self):
        index = PQIndex(dim=8, m=4, n_centroids=8, n_iter=3, seed=1).fit(self.base)
        storage = pq_storage_bytes(index)
        self.assertEqual(storage["codes_bytes"], 80 * 4)
        self.assertEqual(storage["codebooks_bytes"], 4 * 8 * 2 * 4)
        self.assertEqual(storage["total_bytes"], storage["codes_bytes"] + storage["codebooks_bytes"])
        retained = pq_storage_bytes(index, self.base)
        self.assertEqual(retained["retained_original_bytes"], self.base.nbytes)
        self.assertEqual(retained["total_bytes"], storage["total_bytes"] + self.base.nbytes)

    def test_configuration_validation(self):
        validate_pq_configuration(128, 1000, 8, 64)
        for args in [(127, 100, 8, 16), (128, 10, 8, 16), (128, 100, 0, 16), (128, 100, 8, 257)]:
            with self.assertRaises(ValueError):
                validate_pq_configuration(*args)

    def test_unfitted_index_rejects_search(self):
        index = PQIndex(dim=8, m=4, n_centroids=4)
        with self.assertRaises(ValueError):
            index.search(self.queries, k=5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            PQIndex(dim=7, m=4)
        with self.assertRaises(ValueError):
            PQIndex(dim=8, m=4, n_centroids=257)
        with self.assertRaises(ValueError):
            PQIndex(dim=8, m=4, n_centroids=8).fit(self.base[:4])
        index = PQIndex(dim=8, m=4, n_centroids=8).fit(self.base)
        with self.assertRaises(ValueError):
            index.approximate_distances(self.queries, batch_size=0)
        with self.assertRaises(ValueError):
            index.search(self.queries, k=0)


class TestRecallAtK(unittest.TestCase):
    def test_unordered_set_overlap(self):
        pred = np.array([[3, 1, 7], [4, 5, 6]])
        truth = np.array([[1, 2, 3], [4, 8, 9]])
        self.assertAlmostEqual(recall_at_k(pred, truth, 3), 1 / 2)

    def test_duplicate_prediction_does_not_inflate_score(self):
        self.assertAlmostEqual(recall_at_k([[1, 1, 2]], [[1, 2, 3]], 3), 2 / 3)

    def test_invalid_shapes_and_k(self):
        with self.assertRaises(ValueError): recall_at_k([[1]], [[1], [2]], 1)
        with self.assertRaises(ValueError): recall_at_k([[1]], [[1]], 0)
        with self.assertRaises(ValueError): recall_at_k([[]], [[]], 1)


if __name__ == "__main__":
    unittest.main()
