"""Small regressions for development selection and probability replay."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from round2.dev import anchored_mix, apply_recipe, fit_recipe, general_shift
from round2.evaluation import pick, score


class Probabilities(TestCase):
    def setUp(self):
        y = np.tile(np.arange(9),10)
        router = np.eye(3)[y//3]
        rng = np.random.default_rng(42)
        expert = rng.dirichlet([1,1,1],(len(y),3))
        self.raw = dict(anchor=(expert*router[:,:,None]).reshape(-1,9),
                        other=rng.dirichlet(np.ones(9),len(y)))
        self.y = y
        self.extra = rng.normal(size=(len(y),4))
        self.route = router

    def test_shift_and_mix_preserve_router_mass(self):
        p = self.raw["anchor"]
        for q in (general_shift(p,np.array([[1,0,.4],[0,.5,0],[4,0,0]])),
                  anchored_mix(self.raw,"anchor",["other"],.3)):
            np.testing.assert_allclose(q.reshape(-1,3,3).sum(2),self.route)
            np.testing.assert_allclose(q.sum(1),1)
            self.assertTrue(np.all(q>=0))

    def test_fitted_recipes_replay_on_new_rows(self):
        for recipe in (dict(mode="offsets",anchor="anchor",sources=["other"],weight=.3,regularization=.005),
                       dict(mode="stack",anchor="anchor",sources=["anchor","other"],c=.03),
                       dict(mode="common_gate",anchor="anchor",sources=["anchor","other"],
                            c=.1,languages=[2],regularization=.005)):
            state = fit_recipe(recipe,self.raw,self.extra,self.y)
            p = apply_recipe(state,self.raw,self.extra)
            np.testing.assert_allclose(p.reshape(-1,3,3).sum(2),self.route)
            np.testing.assert_allclose(p.sum(1),1)


class Selection(TestCase):
    def test_near_tie_uses_simpler_model_and_guard(self):
        report = {"controls":{"v1_control":{"select_f1":0.6}},
                  "recipes":{"simple":{"mode":"offsets","sources":[]},
                             "close":{"mode":"stack","sources":["extra"]},
                             "bad":{"mode":"offsets","sources":[]}},
                  "results":{"simple":{"oof_f1":.61,"delta_to_v1":.01,"fit_to_select_f1":.60},
                             "close":{"oof_f1":.6105,"delta_to_v1":.0105,"fit_to_select_f1":.61},
                             "bad":{"oof_f1":.64,"delta_to_v1":.04,"fit_to_select_f1":.55}}}
        self.assertEqual(pick(report),"simple")
        for row in report["results"].values():
            row["delta_to_v1"]=0
        with self.assertRaises(ValueError):
            pick(report)

    def test_gate_tie_uses_fewer_trained_heads(self):
        names = ("all","pt")
        report = {"controls":{"v1_control":{"select_f1":0.6}},
                  "recipes":{n:{"mode":"common_gate","anchor":"b2","sources":["b2","h1"],
                                "languages": group} for n,group in zip(names,([0,1,2],[2]))},
                  "results":{n:{"oof_f1":.61,"delta_to_v1":.01,"fit_to_select_f1":.61}
                             for n in names}}
        self.assertEqual(pick(report),"pt")

    def test_negative_signoff_cannot_reach_reference(self):
        def read(path):
            if path.name == "selection.json":
                return {"hashes":{}}
            return {"verdict":"REJECTED","selection_sha256":"same","predictions_sha256":"same"}

        with (patch("round2.evaluation.read_json",side_effect=read),
              patch("round2.evaluation.file_hash",return_value="same"),
              patch("evaluate.reference") as reference):
            with self.assertRaisesRegex(ValueError,"approval"):
                score()
            reference.assert_not_called()
