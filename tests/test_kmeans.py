"""Tests for vecsearch.kmeans. Run: python -m unittest tests.test_kmeans  (from the repo root).

scipy.cluster.vq.kmeans2 and scipy.optimize.linear_sum_assignment are used ONLY here, as
independent references; the implementation does not use them.
"""

import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2, vq
from scipy.optimize import linear_sum_assignment

from vecsearch.data import DEFAULT_SIFT_ROOT, load_sift, subset, synthetic_blobs
from vecsearch.kmeans import KMeansResult, assign, kmeans

SIFT_AVAILABLE = (Path(DEFAULT_SIFT_ROOT) / "siftsmall_base.fvecs").is_file()

# Slack for the non-increasing check: floating-point rounding only (decided before running).
REL_SLACK = 1e-12


def assert_non_increasing(tc, history, label=""):
    h = np.asarray(history)
    allowed = REL_SLACK * np.abs(h[:-1])
    worst = np.max(h[1:] - h[:-1] - allowed) if len(h) > 1 else -1
    tc.assertLessEqual(worst, 0.0, f"inertia increased {label}: {h.tolist()}")


def sift_subspace(n=2000, seed=0):
    """First 16 dimensions (PQ sub-space 0 for m=8) of a seeded subset of the SIFT base."""
    base = load_sift()["base"]
    x, _ = subset(base, n, seed)
    return x[:, :16].astype(np.float64)


class TestAssign(unittest.TestCase):
    def test_assign_matches_bruteforce(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(500, 6))
        c = rng.normal(size=(20, 6))
        labels, d2 = assign(x, c)
        full = ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        np.testing.assert_array_equal(labels, full.argmin(axis=1))
        np.testing.assert_allclose(d2, full.min(axis=1), rtol=1e-10, atol=1e-12)
        self.assertEqual(labels.shape, (500,))


class TestMonotoneInertia(unittest.TestCase):  # check 1 (key test)
    def test_blobs_both_inits_many_seeds(self):
        x, _, _ = synthetic_blobs(1200, 8, 10, seed=0, cluster_std=3.0)  # overlapping blobs
        for init in ("k-means++", "random"):
            for seed in range(5):
                r = kmeans(x, 10, n_iter=100, tol=0, init=init, seed=seed)
                self.assertEqual(len(r.inertia_history), r.n_iter + 1)
                assert_non_increasing(self, r.inertia_history, f"({init}, seed={seed})")

    @unittest.skipUnless(SIFT_AVAILABLE, "SIFT files not found")
    def test_sift_subspace(self):
        x = sift_subspace()
        for init in ("k-means++", "random"):
            for seed in range(3):
                r = kmeans(x, 64, n_iter=50, tol=0, init=init, seed=seed)
                assert_non_increasing(self, r.inertia_history, f"SIFT ({init}, seed={seed})")
                self.assertLess(r.inertia_history[-1], r.inertia_history[0])

    def test_with_empty_cluster_reseeding(self):
        x, _, _ = synthetic_blobs(400, 3, 4, seed=1, cluster_std=2.0)
        init = x[[0, 0, 0, 0, 1, 2]]  # four identical centroids -> three empty clusters
        r = kmeans(x, 6, n_iter=50, tol=0, init=init)
        self.assertGreater(r.n_empty_reseeds, 0)
        assert_non_increasing(self, r.inertia_history, "(duplicate init)")


def purity(labels, y, k):
    """Fraction of points belonging to the majority true class of their found cluster."""
    return sum(np.bincount(y[labels == c]).max() for c in range(k) if np.any(labels == c)) / len(y)


def max_centre_error(centroids, centers):
    """Largest distance between found and true centres after optimal one-to-one matching."""
    cost = ((centroids[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)
    return np.sqrt(cost[rows, cols]).max()


class TestRecoversBlobs(unittest.TestCase):  # check 2
    # Centres >= 16.6 apart, noise std 0.5 -> blobs are well separated.
    # Expected centre error of a mean of ~300 points, std 0.5 in 5-D: ~0.5*sqrt(5/300) = 0.065.
    def setUp(self):
        self.x, self.y, self.centers = synthetic_blobs(
            1500, 5, 5, seed=0, cluster_std=0.5, center_box=10.0)

    def test_lloyd_recovers_blobs_from_one_point_per_blob(self):
        # Initialise with the first data point of each true blob: tests the Lloyd iterations.
        init = np.stack([self.x[np.flatnonzero(self.y == c)[0]] for c in range(5)])
        r = kmeans(self.x, 5, n_iter=100, init=init)
        self.assertGreaterEqual(purity(r.labels, self.y, 5), 0.999)
        self.assertLess(max_centre_error(r.centroids, self.centers), 0.2)

    def test_kmeanspp_best_of_seeds_recovers_and_failures_are_local_minima(self):
        # k-means++ is a randomised init with only an *expected* quality guarantee: an unlucky
        # draw can place two centres in one blob (seed 0 does exactly this here: a ~0.6 %
        # probability pick), and Lloyd cannot move a centroid across such a gap. So we check
        # (i) the lowest-inertia run over seeds 0..9 recovers the blobs, and (ii) every run that
        # does not recover them has strictly higher inertia, i.e. it is a local minimum.
        runs = [kmeans(self.x, 5, n_iter=100, seed=s) for s in range(10)]
        best = min(runs, key=lambda r: r.inertia)
        self.assertGreaterEqual(purity(best.labels, self.y, 5), 0.999)
        self.assertLess(max_centre_error(best.centroids, self.centers), 0.2)
        for s, r in enumerate(runs):
            if purity(r.labels, self.y, 5) < 0.999:
                self.assertGreater(r.inertia, best.inertia * 1.01, f"seed {s}")


class TestDeterminism(unittest.TestCase):  # check 3
    def setUp(self):
        self.x, _, _ = synthetic_blobs(800, 6, 12, seed=3, cluster_std=2.5)

    def test_same_seed_identical(self):
        for init in ("k-means++", "random"):
            a = kmeans(self.x, 12, seed=42, init=init)
            b = kmeans(self.x, 12, seed=42, init=init)
            np.testing.assert_array_equal(a.centroids, b.centroids)
            np.testing.assert_array_equal(a.labels, b.labels)
            self.assertEqual(a.inertia_history, b.inertia_history)

    def test_different_seeds_can_differ(self):
        for init in ("k-means++", "random"):
            a = kmeans(self.x, 12, seed=0, init=init, n_iter=0)
            b = kmeans(self.x, 12, seed=1, init=init, n_iter=0)
            self.assertFalse(np.array_equal(a.centroids, b.centroids))

    def test_caller_init_array_not_modified(self):
        init = self.x[:12].copy()
        before = init.copy()
        kmeans(self.x, 12, init=init)
        np.testing.assert_array_equal(init, before)


class TestEdgeCases(unittest.TestCase):  # check 4 and errors
    def test_k_equals_n_gives_zero_inertia(self):
        # Integer-valued distinct points (like SIFT) so distances are computed exactly.
        rng = np.random.default_rng(5)
        x = np.unique(rng.integers(0, 50, size=(60, 3)), axis=0).astype(np.float64)
        for init in ("k-means++", "random"):
            r = kmeans(x, len(x), init=init, seed=0)
            self.assertEqual(r.inertia, 0.0)
            self.assertEqual(len(np.unique(r.labels)), len(x))

    def test_k_equals_one_gives_mean(self):
        rng = np.random.default_rng(6)
        x = rng.normal(loc=3.0, size=(250, 4))
        for init in ("k-means++", "random"):
            r = kmeans(x, 1, init=init, seed=0)
            np.testing.assert_allclose(r.centroids[0], x.mean(axis=0), rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(r.labels, 0)
            self.assertAlmostEqual(r.inertia, ((x - x.mean(0)) ** 2).sum(), places=8)

    def test_k_greater_than_n_raises(self):
        with self.assertRaisesRegex(ValueError, "k <= n"):
            kmeans(np.zeros((10, 2)), 11)

    def test_invalid_arguments(self):
        x = np.zeros((10, 2))
        with self.assertRaises(ValueError):
            kmeans(x, 0)
        with self.assertRaises(ValueError):
            kmeans(x, 3, init="nope")
        with self.assertRaises(ValueError):
            kmeans(x, 3, init=np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            kmeans(np.zeros((0, 2)), 1)


class TestEmptyClusters(unittest.TestCase):  # check 5
    def test_duplicate_initial_centroids(self):
        x, _, _ = synthetic_blobs(300, 4, 3, seed=7)
        init = np.repeat(x[:1], 5, axis=0)  # all 5 centroids identical -> 4 empty clusters
        r = kmeans(x, 5, n_iter=30, init=init)
        self.assertGreaterEqual(r.n_empty_reseeds, 4)
        self.assertTrue(np.isfinite(r.centroids).all())
        self.assertTrue(np.isfinite(r.inertia))
        self.assertEqual(np.bincount(r.labels, minlength=5).min() > 0, True)

    def test_fewer_distinct_points_than_k(self):
        # Only 3 distinct points but k=5: some clusters must end up duplicated/empty.
        x = np.repeat(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 10, axis=0)
        for init in ("k-means++", "random"):
            r = kmeans(x, 5, init=init, seed=0)
            self.assertTrue(np.isfinite(r.centroids).all())
            self.assertEqual(r.inertia, 0.0)
            self.assertTrue(r.converged)


class TestConsistencyAndStopping(unittest.TestCase):
    def test_labels_consistent_with_centroids(self):  # check 6
        x, _, _ = synthetic_blobs(700, 5, 8, seed=8, cluster_std=3.0)
        for n_iter, tol in ((2, 0.0), (25, 1e-4), (200, 0.0)):  # max_iter, tol, no_label_change
            r = kmeans(x, 8, n_iter=n_iter, tol=tol, seed=1)
            labels, d2 = assign(x, r.centroids)
            np.testing.assert_array_equal(r.labels, labels)
            self.assertAlmostEqual(r.inertia, float(d2.sum()), places=6)

    def test_stop_reasons(self):
        x, _, _ = synthetic_blobs(700, 5, 8, seed=8, cluster_std=3.0)
        r = kmeans(x, 8, n_iter=1, tol=0, seed=1)
        self.assertEqual((r.stop_reason, r.converged, r.n_iter), ("max_iter", False, 1))
        r = kmeans(x, 8, n_iter=500, tol=0, seed=1)
        self.assertEqual((r.stop_reason, r.converged), ("no_label_change", True))
        r = kmeans(x, 8, n_iter=500, tol=0.5, seed=1)
        self.assertEqual((r.stop_reason, r.converged, r.n_iter), ("tol", True, 1))

    def test_result_type(self):
        r = kmeans(np.random.default_rng(0).normal(size=(50, 2)), 3)
        self.assertIsInstance(r, KMeansResult)
        self.assertEqual(r.centroids.shape, (3, 2))
        self.assertEqual(r.labels.dtype, np.int64)


class TestCompareScipy(unittest.TestCase):  # check 7 (comparison only)
    def _compare(self, x, k, seed):
        init = x[np.random.default_rng(seed).choice(len(x), k, replace=False)]
        n_iter = 30
        ours = kmeans(x, k, n_iter=n_iter, tol=0, init=init)
        self.assertEqual(ours.n_empty_reseeds, 0, "comparison only meaningful without empties")
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # fail if scipy hits an empty cluster
            c_ref, l_ref = kmeans2(x, init.copy(), iter=n_iter, minit="matrix")
        # Note: kmeans2's loop is `label = vq(data, code); code = update(data, label)`, so the
        # labels it returns are from BEFORE its last centroid update and need not match its
        # returned centroids. The like-for-like reference is the assignment to its centroids.
        l_ref = vq(x, c_ref)[0]
        inertia_ref = ((x - c_ref[l_ref]) ** 2).sum()
        # Same algorithm from the same start: should reach the same solution.
        np.testing.assert_array_equal(ours.labels, l_ref)
        np.testing.assert_allclose(ours.centroids, c_ref, rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(ours.inertia / inertia_ref, 1.0, places=9)

    def test_blobs(self):
        x, _, _ = synthetic_blobs(1000, 4, 6, seed=9, cluster_std=2.0)
        self._compare(x, 6, seed=0)

    @unittest.skipUnless(SIFT_AVAILABLE, "SIFT files not found")
    def test_sift_subspace(self):
        self._compare(sift_subspace(), 32, seed=0)


if __name__ == "__main__":
    unittest.main()
