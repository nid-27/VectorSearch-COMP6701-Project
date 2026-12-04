
import unittest
import numpy as np

from vecsearch.evaluation import recall_at_k


class TestRecallAtK(unittest.TestCase):

    def test_perfect_recall(self):
        truth = np.array([
            [1, 2, 3],
            [4, 5, 6]
        ])

        predicted = np.array([
            [1, 2, 3],
            [4, 5, 6]
        ])

        self.assertEqual(recall_at_k(predicted, truth, 3), 1.0)

    def test_partial_recall(self):
        truth = np.array([
            [1, 2, 3, 4]
        ])

        predicted = np.array([
            [1, 2, 8, 9]
        ])

        self.assertEqual(recall_at_k(predicted, truth, 4), 0.5)

    def test_zero_recall(self):
        truth = np.array([
            [1, 2, 3]
        ])

        predicted = np.array([
            [4, 5, 6]
        ])

        self.assertEqual(recall_at_k(predicted, truth, 3), 0.0)

    def test_multiple_queries(self):
        truth = np.array([
            [1, 2, 3, 4],
            [5, 6, 7, 8]
        ])

        predicted = np.array([
            [1, 2, 3, 9],
            [5, 10, 11, 12]
        ])

        # First query: 3/4; second query: 1/4.
        # Mean Recall@4 = (0.75 + 0.25) / 2 = 0.5.
        self.assertEqual(recall_at_k(predicted, truth, 4), 0.5)

    def test_k_larger_than_available_results(self):
        truth = np.array([[1, 2, 3]])
        predicted = np.array([[1, 2, 3]])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 4)

    def test_zero_k_is_invalid(self):
        truth = np.array([[1, 2, 3]])
        predicted = np.array([[1, 2, 3]])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 0)

    def test_negative_k_is_invalid(self):
        truth = np.array([[1, 2, 3]])
        predicted = np.array([[1, 2, 3]])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, -1)

    def test_non_integer_k_is_invalid(self):
        truth = np.array([[1, 2, 3]])
        predicted = np.array([[1, 2, 3]])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 2.5)

    def test_mismatched_query_count(self):
        truth = np.array([
            [1, 2, 3],
            [4, 5, 6]
        ])

        predicted = np.array([
            [1, 2, 3]
        ])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 3)

    def test_non_2d_arrays_are_invalid(self):
        truth = np.array([1, 2, 3])
        predicted = np.array([1, 2, 3])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 3)

    def test_empty_arrays_are_invalid(self):
        truth = np.empty((0, 3), dtype=int)
        predicted = np.empty((0, 3), dtype=int)

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 3)

    def test_duplicate_predicted_ids_are_invalid(self):
        truth = np.array([[1, 2, 3]])
        predicted = np.array([[1, 1, 3]])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 3)

    def test_duplicate_truth_ids_are_invalid(self):
        truth = np.array([[1, 1, 3]])
        predicted = np.array([[1, 2, 3]])

        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, 3)


if __name__ == "__main__":
    unittest.main()
