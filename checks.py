"""Regression checks for the scoring and data-separation invariants."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from sklearn.metrics import f1_score

from data import load
from evaluate import f1_cm, stratified_ci
from experiment import RESULTS, configured, read_json, verify_hashes
from models import common_shift
from round2 import predict, rerun
from round3.replay import check_labels


@skipUnless((RESULTS / "round3/archive-selection.json").is_file(), "Fresh training copy without release")
class Release(TestCase):
    def test_frozen_sources_and_review(self):
        for name in ("freeze.json", "round2/selection.json", "round3/archive-selection.json"):
            with self.subTest(manifest=name):
                hashes = read_json(RESULTS / name)["hashes"]
                verify_hashes({k: v for k, v in hashes.items() if not k.startswith("work/")})
        self.assertEqual(rerun.reviewed_selection(predict.RELEASE), predict.SELECTION_SHA256)


class Probabilities(TestCase):
    def setUp(self):
        self.p = np.random.default_rng(42).dirichlet(np.ones(9), size=11)
        self.p[0,:3] = 0
        self.p[0] /= self.p[0].sum()

    def test_shift(self):
        np.testing.assert_array_equal(common_shift(self.p,0),self.p)
        q = common_shift(self.p,0.75)
        p = self.p.reshape(-1,3,3)
        q = q.reshape(-1,3,3)
        np.testing.assert_allclose(q.sum(axis=2),p.sum(axis=2))
        np.testing.assert_allclose(q[0,0],0)
        np.testing.assert_allclose(q[1:,:,0]/q[1:,:,1],np.exp(0.75)*p[1:,:,0]/p[1:,:,1])
        np.testing.assert_allclose(q[1:,:,1]/q[1:,:,2],p[1:,:,1]/p[1:,:,2])

    def test_mix_endpoints(self):
        other = self.p[::-1]
        control = dict(base="B0",shift=0.25)
        recipe = dict(base="H2",shift=0.75,**{"with":control})
        raw = dict(B0=other,H2=self.p)
        np.testing.assert_allclose(configured(raw,{**recipe,"weight":0}),common_shift(other,0.25))
        np.testing.assert_allclose(configured(raw,{**recipe,"weight":1}),common_shift(self.p,0.75))
        np.testing.assert_allclose(configured(raw,{**recipe,"weight":0.5}).sum(axis=1),1)


class Score(TestCase):
    def test_inference_requires_valid_probabilities_and_identical_labels(self):
        labels = np.array([3, 0, 7])
        p = np.eye(9)[labels]
        np.testing.assert_array_equal(check_labels("fixture", p, labels), labels)
        with self.assertRaisesRegex(ValueError, "predictions differ"):
            check_labels("fixture", p[::-1], labels)
        for invalid in (p[:-1], p[:, :-1], p * 0.9, p * np.nan):
            with self.assertRaisesRegex(ValueError, "probability"):
                check_labels("fixture", invalid, labels)

    def test_fixed_labels_and_empty(self):
        matrix = np.zeros((9,9),dtype=int)
        matrix[0,0],matrix[0,1],matrix[1,1] = 1,1,1
        self.assertAlmostEqual(f1_cm(matrix).mean(),4/27)
        self.assertAlmostEqual(f1_cm(matrix).mean(),f1_score([0,0,1],[0,1,1],
                              labels=range(9), average="macro",zero_division=0))
        self.assertEqual(stratified_ci(np.arange(9),np.arange(9),np.arange(9),223,7),[0,0])


class Separation(TestCase):
    def test_corpus(self):
        # A guard on the loader prevents access to labeled test files in any training stage.
        import data
        original = data.source

        def no_gold(path,*args,**kwargs):
            if "Gold" in path or "Features" in path:
                raise AssertionError("Training reached a scoring-only source")
            return original(path,*args,**kwargs)

        with patch("data.source",no_gold):
            x = load()
        self.assertIsNone(x._selection_labels)
        self.assertEqual(len(x.test),1290)
        parts = [set(getattr(x,k)) for k in ("train","fit","select","test")]
        self.assertFalse(any(a & b for i,a in enumerate(parts) for b in parts[i+1:]))
