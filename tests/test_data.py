"""Tests for vecsearch.data. Run: python -m unittest tests.test_data  (from the repo root)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from vecsearch.data import (
    DEFAULT_SIFT_ROOT,
    load_sift,
    read_fvecs,
    read_ivecs,
    subset,
    synthetic_blobs,
    write_fvecs,
    write_ivecs,
)

SIFT_AVAILABLE = (Path(DEFAULT_SIFT_ROOT) / "siftsmall_base.fvecs").is_file()


class TestVecsIO(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_fvecs_roundtrip(self):
        x = np.random.default_rng(0).normal(size=(37, 5)).astype(np.float32)
        write_fvecs(self.tmp / "a.fvecs", x)
        y = read_fvecs(self.tmp / "a.fvecs")
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_array_equal(x, y)  # bit-exact: no conversion should happen

    def test_ivecs_roundtrip(self):
        x = np.random.default_rng(1).integers(-1000, 1000, size=(11, 7)).astype(np.int32)
        write_ivecs(self.tmp / "a.ivecs", x)
        y = read_ivecs(self.tmp / "a.ivecs")
        self.assertEqual(y.dtype, np.int32)
        np.testing.assert_array_equal(x, y)

    def test_file_layout_matches_texmex_spec(self):
        # One vector [1.5, 2.0] must be: int32 2, float32 1.5, float32 2.0 (little-endian).
        write_fvecs(self.tmp / "b.fvecs", np.array([[1.5, 2.0]]))
        raw = (self.tmp / "b.fvecs").read_bytes()
        expected = (np.array([2], "<i4").tobytes() + np.array([1.5, 2.0], "<f4").tobytes())
        self.assertEqual(raw, expected)

    def test_empty_file_raises(self):
        (self.tmp / "e.fvecs").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty"):
            read_fvecs(self.tmp / "e.fvecs")

    def test_truncated_file_raises(self):
        write_fvecs(self.tmp / "t.fvecs", np.ones((3, 4)))
        raw = (self.tmp / "t.fvecs").read_bytes()
        (self.tmp / "t.fvecs").write_bytes(raw[:-4])  # drop the last value
        with self.assertRaisesRegex(ValueError, "truncated or malformed"):
            read_fvecs(self.tmp / "t.fvecs")

    def test_inconsistent_header_raises(self):
        write_fvecs(self.tmp / "h.fvecs", np.ones((3, 4)))
        words = np.fromfile(self.tmp / "h.fvecs", dtype="<i4")
        words[5] = 7  # header of the second vector (record length is 1 + 4 words)
        words.tofile(self.tmp / "h.fvecs")
        with self.assertRaisesRegex(ValueError, "vector 1 has dimension header 7"):
            read_fvecs(self.tmp / "h.fvecs")

    def test_nonpositive_header_raises(self):
        np.array([0, 0, 0], "<i4").tofile(self.tmp / "z.fvecs")
        with self.assertRaisesRegex(ValueError, "invalid dimension header"):
            read_fvecs(self.tmp / "z.fvecs")

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            read_fvecs(self.tmp / "nope.fvecs")


class TestLoadSift(unittest.TestCase):
    def test_missing_folder_gives_helpful_message(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError) as ctx:
                load_sift(d)
        msg = str(ctx.exception)
        self.assertIn("siftsmall_base.fvecs", msg)
        self.assertIn("data/sift", msg)

    def test_wrong_shape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_fvecs(Path(d) / "siftsmall_base.fvecs", np.ones((10, 128)))
            write_fvecs(Path(d) / "siftsmall_query.fvecs", np.ones((100, 128)))
            with self.assertRaisesRegex(ValueError, "expected shape"):
                load_sift(d)

    def test_negative_values_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = np.ones((10_000, 128))
            base[3, 4] = -1.0
            write_fvecs(Path(d) / "siftsmall_base.fvecs", base)
            write_fvecs(Path(d) / "siftsmall_query.fvecs", np.ones((100, 128)))
            with self.assertRaisesRegex(ValueError, "negative"):
                load_sift(d)

    def test_nan_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = np.ones((10_000, 128))
            base[0, 0] = np.nan
            write_fvecs(Path(d) / "siftsmall_base.fvecs", base)
            write_fvecs(Path(d) / "siftsmall_query.fvecs", np.ones((100, 128)))
            with self.assertRaisesRegex(ValueError, "NaN"):
                load_sift(d)

    @unittest.skipUnless(SIFT_AVAILABLE, f"SIFT files not found in {DEFAULT_SIFT_ROOT}/")
    def test_real_sift_files(self):
        data = load_sift()
        self.assertEqual(data["base"].shape, (10_000, 128))
        self.assertEqual(data["query"].shape, (100, 128))
        for x in data.values():
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.isfinite(x).all())
            self.assertGreaterEqual(x.min(), 0.0)
            # SIFT descriptors are integers 0..255 stored as float32 (relevant to precision).
            np.testing.assert_array_equal(x, np.round(x))
            self.assertLessEqual(x.max(), 255.0)


class TestSubset(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(1000 * 3, dtype=np.float32).reshape(1000, 3)

    def test_deterministic_per_seed(self):
        a, ia = subset(self.x, 100, seed=0)
        b, ib = subset(self.x, 100, seed=0)
        np.testing.assert_array_equal(ia, ib)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_differ(self):
        _, ia = subset(self.x, 100, seed=0)
        _, ib = subset(self.x, 100, seed=1)
        self.assertFalse(np.array_equal(ia, ib))

    def test_rows_match_indices_sorted_unique(self):
        s, idx = subset(self.x, 250, seed=3)
        np.testing.assert_array_equal(s, self.x[idx])
        self.assertEqual(len(np.unique(idx)), 250)
        self.assertTrue(np.all(np.diff(idx) > 0))
        self.assertEqual(idx.dtype, np.int64)

    def test_nested_across_sizes(self):
        sizes = [100, 200, 500, 1000]
        sets = [set(subset(self.x, n, seed=7)[1].tolist()) for n in sizes]
        for small, big in zip(sets, sets[1:]):
            self.assertTrue(small <= big)

    def test_full_size_is_identity(self):
        s, idx = subset(self.x, 1000, seed=5)
        np.testing.assert_array_equal(idx, np.arange(1000))
        np.testing.assert_array_equal(s, self.x)

    def test_invalid_n(self):
        for bad in (0, 1001, -1):
            with self.assertRaises(ValueError):
                subset(self.x, bad, seed=0)
        with self.assertRaises(TypeError):
            subset(self.x, 10.0, seed=0)


class TestSyntheticBlobs(unittest.TestCase):
    def test_shapes_and_reproducibility(self):
        x, y, c = synthetic_blobs(301, 4, 5, seed=0)
        self.assertEqual(x.shape, (301, 4))
        self.assertEqual(y.shape, (301,))
        self.assertEqual(c.shape, (5, 4))
        np.testing.assert_array_equal(np.bincount(y), [61, 60, 60, 60, 60])  # balanced
        x2, y2, c2 = synthetic_blobs(301, 4, 5, seed=0)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)
        x3, _, _ = synthetic_blobs(301, 4, 5, seed=1)
        self.assertFalse(np.array_equal(x, x3))

    def test_points_near_their_centre(self):
        x, y, c = synthetic_blobs(2000, 3, 4, seed=2, cluster_std=0.5)
        resid = x - c[y]
        self.assertAlmostEqual(resid.std(), 0.5, delta=0.03)
        self.assertAlmostEqual(resid.mean(), 0.0, delta=0.03)


if __name__ == "__main__":
    unittest.main()
