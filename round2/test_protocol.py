"""Small regressions for development selection and probability replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from data import file_hash, key
from experiment import read_json, write_json
from round2 import predict, rerun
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
            if recipe["mode"] == "offsets":
                rerun.validate_offsets(state["offsets"])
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


class ReviewedRerun(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.selection = self.folder / "selection.json"
        self.approval = self.folder / "pretest_review.json"
        self.work = self.folder / "work"
        self.out = self.work / "round2"
        # Tiny stand-ins let the real inference guard verify every path without PyTorch.
        for name in ("data.py", "experiment.py", "models.py", "experts.py", "neural.py",
                     "round2/dev.py", "round2/evaluation.py", "round2/lexical.py"):
            path = self.folder / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        for lang in ("router", *predict.LANGS):
            write_json(self.work / lang / "config.json", {})
        for lang in predict.LANGS:
            checkpoint = self.work / f"{lang}.pt"
            checkpoint.write_bytes(lang.encode())
            write_json(self.out / "resumed" / f"{lang}.json",
                       dict(path=f"work/{lang}.pt", sha256=file_hash(checkpoint)))
        (self.out / "lexical-certainty.joblib").touch()
        for name in ("dev-expert-resume.npz", "dev-expert-resume.json",
                     "dev-lexical-certainty.npz", "lexical-certainty.json"):
            (self.out / name).touch()
        hashes = {p.relative_to(self.folder).as_posix(): file_hash(p)
                  for p in self.folder.rglob("*") if p.is_file()}
        recipe = dict(mode="offsets", anchor="expert-resume", sources=["lexical-certainty"],
                      weight=0.30, regularization=0.005)
        texts = [f"example {i}" for i in range(1290)]
        keys = self.keys = list(map(key, texts))
        order = key("\n".join(keys))
        corpus = SimpleNamespace(test=texts, audit={"test_sha256": order})
        self.enterContext(patch("round2.rerun.load", return_value=corpus))
        recipe["offsets"] = [[0, 0, 0] for _ in range(3)]
        write_json(self.selection, {"recipe": recipe, "hashes": hashes, "test_order_sha256": order})
        write_json(self.folder / "dev_replay.json", dict(rows=2579, matched_labels=2579))
        write_json(self.folder / "predictions.json", dict(row_keys=keys, predictions=[0] * len(keys)))
        self.sign_files()

    def sign_files(self):
        self.digest = file_hash(self.selection)
        self.review = dict(verdict="APPROVED", reviewer="fixture", evidence="test",
                           selection_sha256=self.digest)
        for name in ("dev_replay", "predictions"):
            path = self.folder / f"{name}.json"
            write_json(path, dict(read_json(path), selection_sha256=self.digest))
            self.review[f"{name}_sha256"] = file_hash(path)
        write_json(self.approval, self.review)

    def test_incomplete_replay_with_matching_hashes_is_rejected(self):
        for name, changes, message in (
            ("dev_replay", {"matched_labels": 0}, "development"),
            ("dev_replay", {"rows": 1, "matched_labels": 1}, "development"),
            ("predictions", {"predictions": []}, "valid predictions"),
            ("predictions", {"predictions": [0] * 1289 + [9]}, "valid predictions"),
            ("predictions", {"predictions": [False] * 1290}, "valid predictions"),
            ("predictions", {"row_keys": self.keys[::-1]}, "order"),
            ("selection", {"test_order_sha256": "wrong"}, "order"),
            ("selection", {"recipe": None}, "incompatible"),
        ):
            with self.subTest(name=name, fields=list(changes)):
                path = self.folder / f"{name}.json"
                original = read_json(path)
                write_json(path, dict(original, **changes))
                self.sign_files()
                with self.assertRaisesRegex(ValueError, message):
                    rerun.reviewed_selection(self.folder)
                write_json(path, original)

    def test_invalid_offsets_with_matching_hashes_are_rejected(self):
        manifest = read_json(self.selection)
        for offsets in (None, [[0, 0, 0]], [[0, 0]] * 3, [[0, 0, "0"]] * 3,
                        [[0, 0, float("nan")]] * 3, [[0, 0, False]] * 3, [[1000, 0, 0]] * 3,
                        [[0, 0.1, 0]] * 3, [[0, 0, 0.25]] * 3, [[-1, 0, 0], [1, 0, 0], [3, 0, 0]]):
            with self.subTest(offsets=offsets):
                if offsets is None:
                    del manifest["recipe"]["offsets"]
                else:
                    manifest["recipe"]["offsets"] = offsets
                write_json(self.selection, manifest)
                self.sign_files()
                with self.assertRaisesRegex(ValueError, "offsets"):
                    rerun.reviewed_selection(self.folder)

    def test_check_requires_dev_files_but_inference_does_not(self):
        with (patch.multiple(predict, ROOT=self.folder, WORK=self.work, OUT=self.out,
                             RELEASE=self.folder, LOCKED=self.selection, SELECTION_SHA256=self.digest),
              patch("sys.argv", ["rerun", "check"])):
            (self.out / "dev-lexical-certainty.npz").unlink()
            predict.approved_recipe()
            with self.assertRaisesRegex(ValueError, "dev-lexical-certainty"):
                rerun.main()

    def test_new_run_is_scoped_to_one_command(self):
        original = predict.SELECTION_SHA256
        self.assertNotEqual(original, self.digest)
        with (patch.multiple(predict, ROOT=self.folder, WORK=self.work, OUT=self.out,
                             RELEASE=self.folder, LOCKED=self.selection),
              patch("sys.argv", ["rerun", "check"])):
            with self.assertRaisesRegex(ValueError, "reviewed manifest"):
                predict.approved_recipe()
            rerun.main()
            self.assertEqual(predict.SELECTION_SHA256, original)
            (self.work / "EN.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed frozen file"):
                rerun.main()
            self.assertEqual(predict.SELECTION_SHA256, original)

    def test_changed_files_are_rejected(self):
        for path in (self.selection, self.folder / "predictions.json", self.folder / "dev_replay.json"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    rerun.reviewed_selection(self.folder)
                path.write_bytes(original)

    def test_rejected_review_or_mixed_runs_are_rejected(self):
        write_json(self.approval, dict(self.review, verdict="REJECTED"))
        with self.assertRaisesRegex(ValueError, "approval"):
            rerun.reviewed_selection(self.folder)
        other = self.folder / "predictions.json"
        write_json(other, {"selection_sha256": "another run"})
        write_json(self.approval, dict(self.review, predictions_sha256=file_hash(other)))
        with self.assertRaisesRegex(ValueError, "predictions"):
            rerun.reviewed_selection(self.folder)
