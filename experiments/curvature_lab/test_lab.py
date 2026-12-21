"""Offline smoke tests. No downloads or pretrained model files."""

import unittest

import numpy as np

from audit import audit, example


class Geometry(unittest.TestCase):
    def test_cutoff(self):
        x, y = example()
        a = audit(x, y)
        self.assertGreater(
            a["lorentz"]["empty_slot_fraction"], a["flat"]["empty_slot_fraction"]
        )
        self.assertEqual(a["lorentz"]["strict_checks"], 64)
        for k in (1, 3, 50):
            b = audit(x, np.vstack([y, np.zeros_like(y)]), k)
            self.assertEqual(b["zero_queries_excluded"], 64)
            self.assertEqual(b["flat"]["near_threshold_queries"], 0)

    def test_ties(self):
        x = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        a = audit(x, np.array([[1.0, 0.0]]), 1)
        self.assertEqual(a["flat"]["empty_slot_fraction"], 1.0)
        self.assertEqual(a["lorentz"]["near_threshold_queries"], 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            audit(np.ones((11, 2)), np.zeros((1, 2)))
        with self.assertRaises(ValueError):
            audit(np.ones((11, 2)), np.ones((1, 3)))
        with self.assertRaises(ValueError):
            audit(np.ones((11, 2)), np.array([[np.inf, 0.0]]))


class Smoke(unittest.TestCase):
    def test_tiny_distillation(self):
        import scipy.sparse as sp
        import torch

        import features
        import train

        torch.set_num_threads(1)
        a = np.random.default_rng(6).normal(size=(90, 30)).astype("float32")
        a[abs(a) < 0.75] = 0.0
        x = sp.csr_matrix(a)
        t = torch.nn.functional.normalize(torch.from_numpy(a))
        idx = features.near(t.numpy(), 70, train=True)
        self.assertFalse((idx == np.arange(70)[:, None]).any())
        for arm in [
            "flat",
            "hyp",
            "shell",
            "pair",
            "unit",
            "unit_shuffle",
            "shuffle",
            "weighted",
        ]:
            w, loss = train.fit(x, train.packed(x[:70]), t[:70], idx, 11, arm, steps=4)
            self.assertTrue(np.isfinite(loss))
            v = train.encode(x, w, arm)
            self.assertEqual(features.near(v, 70).shape, (20, 10))
            self.assertLessEqual(np.linalg.norm(v, axis=1).max(), 2.500001)

    def test_tie_break(self):
        import features
        import train

        a = np.zeros((4, 51), dtype=np.float32)
        a[:, 17:20] = -1.0
        ref = np.argsort(a, axis=1, kind="stable")[:, :10]
        for fn in (train.torch_top10, features.top10):
            np.testing.assert_array_equal(fn(a), ref)

    def test_paired_statistics(self):
        import contextlib
        import csv
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import estimate

        methods = "hyp flat shell pair unit switched shuffle tfidf svd random length teacher hyp64 flat64 shell64 pair64 hypcos flatcos shellcos paircos unit_shuffle weighted cos h_gallery h_query e_gallery e_query tfidf_cos char_cos char_unit char_hyp char_switched".split()
        methods += [
            a + b
            for a in ("switched", "hyp", "flat", "pair", "shell")
            for b in ("_removed", "_randomdel")
        ]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(estimate, "R", Path(d)),
            patch.object(estimate, "SETS", ["tiny"]),
            patch.object(estimate, "PREFIX", ""),
        ):
            inputs = {"labels": np.array([0, 1, 1, 1])}
            for m in ["qwen", "mini"]:
                for method in methods:
                    inputs[f"{m}.{method}.hit"] = np.tile([10, 0, 0, 0], (10, 1))
                    inputs[f"{m}.{method}.overlap"] = np.full((10, 4), 9)
            np.savez(Path(d) / "tiny.npz", **inputs)
            with contextlib.redirect_stdout(io.StringIO()):
                estimate.main()
            with (Path(d) / "performance.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(float(row["precision10"]), 50)
            self.assertEqual(float(row["micro_precision10"]), 25)
            self.assertEqual(float(row["overlap10"]), 90)
            with (Path(d) / "effects.csv").open() as f:
                self.assertTrue(
                    all(float(row["delta_pp"]) == 0 for row in csv.DictReader(f))
                )

    def test_missing_stages(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import score

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(score, "RUN", Path(temp)),
        ):
            with self.assertRaises(FileNotFoundError):
                score.main(["tiny"])

    def test_deduplication(self):
        from unittest.mock import patch

        import corpus

        data = {
            "train": [("A B", "x"), ("c", "y")],
            "test": [("a   b", "x"), ("C", "y"), ("d", "y")],
        }
        with patch.object(corpus, "raw", lambda name, split: data[split]):
            self.assertEqual(
                corpus.sample("example"), (["A B", "c", "d"], ["x", "y", "y"], 2)
            )

    def test_pipeline_imports(self):
        import importlib

        for module in (
            "characters",
            "dense",
            "embed",
            "export",
            "features",
            "grid",
            "hubs",
            "lookup",
            "math_checks",
            "origin",
            "origin_pack",
            "origin_stats",
            "pair",
            "precise",
            "replacement",
            "replacement_stats",
            "score",
            "threshold",
        ):
            with self.subTest(stage=module):
                importlib.import_module(module)

    def test_shell_identity(self):
        import torch

        import train

        z = (
            torch.nn.functional.normalize(
                torch.randn(
                    40,
                    8,
                    generator=torch.Generator().manual_seed(7),
                    dtype=torch.float64,
                )
            )
            * 1.6
        )
        grads = []
        for mode in ("hyp", "shell", "pair"):
            v = z.clone().requires_grad_()
            p = train.d2(v, mode)
            p = p.masked_fill(torch.eye(len(v), dtype=torch.bool), 0)
            grads.append(torch.autograd.grad(p.sum(), v)[0])
            if mode == "hyp":
                ref = p.detach()
            else:
                torch.testing.assert_close(p, ref)
        torch.testing.assert_close(grads[0], grads[2])
        radial = z / 1.6
        change = grads[0] - grads[1]
        torch.testing.assert_close(
            change, (change * radial).sum(1, keepdim=True) * radial
        )


if __name__ == "__main__":
    unittest.main()
