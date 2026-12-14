"""Audit frozen Portuguese regional odds on the human FRMT translation pairs."""
import argparse
import csv
import json
from pathlib import Path
import unicodedata

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import torch

from data import LABELS, ROOT, file_hash, load
from experiment import read_json, verify_hashes
from experts import logits, model_and_tokenizer, softmax
from round2.dev import OUT, conditional
from round2.evaluation import LOCKED
from round2.lexical import predict

REVISION = "f4756de9434a16a868a3d031aff8719bd94af49d"
FILES = {
    "random": (757, "cf4af661e6ba0517455af856fbad630aa0adf006baa547977ac84ee2f767775a",
               "184dde02021dec8a4fb21fc8dd7c5f05e63337d4d5eb68471cb5e943edcba062"),
    "entity": (985, "908b1d72e01fb058945014144b54ce99f7e8e83202575f8e3d70a48cda4a4092",
               "7a97d9ac89d36d5c64bdb7f14672f3ff9af66d1882cb9c26ecaf5f73c710145f"),
    "lexical": (874, "9c848fcda7da0f3e39289155e443bdcf1974d13e925ab9713c1172c6ed2a8fed",
                "4012be2e804f9a284fa4fb68fcc4acf5e89979929aa5ee62b04d7383b98238f7"),
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def pairs(directory, bucket):
    expected_rows, *digests = FILES[bucket]
    by_region = []
    for region, digest in zip(("BR", "PT"), digests, strict=True):
        path = directory / f"pt_{bucket}_test_en_pt-{region}.tsv"
        if file_hash(path) != digest:
            raise ValueError(f"Unexpected data revision: {path.name}")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
        if len(rows) != expected_rows or any(len(row) != 2 or not all(row) for row in rows):
            raise ValueError(f"Unexpected data shape: {path.name}")
        by_region.append(rows)
    aligned = []
    for (source_br, br), (source_pt, pt) in zip(*by_region, strict=True):
        if source_br != source_pt:
            raise ValueError(f"Misaligned source text in {bucket}")
        aligned.append((br, pt))
    return aligned


def margin(probability, offsets):
    country = probability[:, 1:] * np.exp(np.asarray(offsets)[1:])
    if not np.all(country > 0):
        raise ValueError("Nonpositive country probability")
    return np.log(country[:, 0]) - np.log(country[:, 1])


def summarize(scores):
    count = len(scores)
    preference = np.sign(scores[:, 0] - scores[:, 1])
    truth = np.tile([1, 0], count)
    predicted = (scores.ravel() >= 0).astype(int)
    return {
        "pairs": count,
        "pair_wins": int(np.count_nonzero(preference > 0)),
        "pair_ties": int(np.count_nonzero(preference == 0)),
        "pair_losses": int(np.count_nonzero(preference < 0)),
        "paired_accuracy": float(np.mean((1 + preference) / 2)),
        "forced_binary_macro_f1": float(f1_score(truth, predicted, average="macro")),
        "forced_confusion_pt_then_br": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
    }


def audit(directory, device):
    torch.set_num_threads(2)
    if list(LABELS[-3:]) != ["PT", "PT-BR", "PT-PT"]:
        raise ValueError("Unexpected corpus label order")
    locked = read_json(LOCKED)
    verify_hashes(locked["hashes"])
    recipe = locked["recipe"]
    if recipe["anchor"] != "expert-resume" or recipe["sources"] != ["lexical-certainty"]:
        raise ValueError("This audit expects the frozen expert and lexical mixture")

    corpus = load()
    dsl_texts = {normalize(text) for text in corpus.train + corpus.fit + corpus.select + corpus.test}
    filtered = {}
    overlap = {}
    for bucket in FILES:
        rows = pairs(directory, bucket)
        kept = [(br, pt) for br, pt in rows if normalize(br) not in dsl_texts and normalize(pt) not in dsl_texts]
        filtered[bucket] = kept
        overlap[bucket] = len(rows) - len(kept)

    texts = list(dict.fromkeys(text for rows in filtered.values() for pair in rows for text in pair))
    ids = {text: i for i, text in enumerate(texts)}
    metadata = read_json(OUT / "resumed/PT.json")
    weights = ROOT / metadata["path"]
    if metadata["sha256"] != file_hash(weights):
        raise ValueError("PT expert checkpoint drift")
    model, tokenizer = model_and_tokenizer("PT", device, classification=True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    expert = softmax(logits(model, tokenizer, texts, device)).astype(float)
    expert /= expert.sum(axis=1, keepdims=True)
    del model
    lexical = conditional(predict(joblib.load(OUT / "lexical-certainty.joblib"), texts), 2)
    mixed = (1 - recipe["weight"]) * expert + recipe["weight"] * lexical
    margins = {
        "expert": margin(expert, recipe["offsets"][2]),
        "mixture": margin(mixed, recipe["offsets"][2]),
    }
    output = {}
    for bucket, rows in filtered.items():
        pair_ids = np.asarray([(ids[br], ids[pt]) for br, pt in rows])
        different = np.asarray([normalize(br) != normalize(pt) for br, pt in rows])
        buckets = {}
        for name, scores in margins.items():
            buckets[name] = {
                "all": summarize(scores[pair_ids]),
                "nonidentical_normalized": summarize(scores[pair_ids[different]]),
            }
        output[bucket] = {
            "excluded_dsl_overlap": overlap[bucket],
            "normalized_identical": int(np.count_nonzero(~different)),
            "results": buckets,
        }
    return {
        "dataset_revision": REVISION,
        "dataset": f"https://github.com/google-research/google-research/tree/{REVISION}/frmt/dataset",
        "expected_files": FILES,
        "primary_bucket": "random",
        "frozen_selection_sha256": file_hash(LOCKED),
        "source_sha256": file_hash(Path(__file__)),
        "device": device,
        "document_level_confidence_intervals": False,
        "dsl_test_rescored": False,
        "scope": "Portuguese given. The scores compare BR and PT only, from full three-class probabilities with identical frozen offsets. No common reference labels or article identifiers are provided by FRMT TSV. Pretraining overlap has not been ruled out. Descriptive only.",
        "buckets": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.device), indent=2))
