"""Check both archived systems, optionally running inference from original weights."""

import argparse
from pathlib import Path

import numpy as np

from data import LABELS, ROOT, file_hash, key, load
from evaluate import reference, stratified_ci, summarize
from experiment import read_json

RELEASE = ROOT / "results" / "round3"
OLD = ROOT / "results" / "round2"


def check_labels(name, probabilities, expected):
    if (probabilities.shape != (len(expected), len(LABELS))
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(1), 1, atol=2e-6, rtol=0)):
        raise ValueError(f"{name}: invalid probability rows")
    labels = probabilities.argmax(1)
    errors = int(np.count_nonzero(labels != expected))
    if errors:
        raise ValueError(f"{name}: {errors} of {len(labels)} predictions differ")
    print(f"{name}: {len(labels)}/{len(labels)} labels match")
    return labels


def replay(release, device=None):
    choice = release / "archive-selection.json"
    predictions = release / "archive-predictions.json"
    approval = release / "archive-review.json"
    prior = OLD / "predictions.json"
    expected = read_json(release / "archive-metrics.json")
    lock, candidate, review = map(read_json, (choice, predictions, approval))
    prior_predictions = read_json(prior)
    prior_review = read_json(OLD / "pretest_review.json")
    if (review["verdict"] != "APPROVED" or prior_review["verdict"] != "APPROVED"
            or review["selection_sha256"] != file_hash(choice) or review["predictions_sha256"] != file_hash(predictions)
            or prior_review["predictions_sha256"] != file_hash(prior) or candidate["selection_sha256"] != file_hash(choice)
            or candidate["incumbent_predictions_sha256"] != file_hash(prior)
            or expected["review_sha256"] != file_hash(approval) or expected["predictions_sha256"] != file_hash(predictions)
            or expected["selection_sha256"] != file_hash(choice)):
        raise ValueError("An approved prediction set or review has changed")
    corpus = load()
    hashes = [key(text) for text in corpus.test]
    if (lock["archive_order_sha256"] != corpus.audit["test_sha256"]
            or candidate["row_keys"] != hashes or prior_predictions["row_keys"] != hashes):
        raise ValueError("The archived rows do not match the reviewed predictions")
    new, old = map(np.asarray, (candidate["labels"], prior_predictions["predictions"]))
    if any(p.shape != (len(hashes),) or p.dtype.kind not in "iu" or not np.isin(p, range(9)).all() for p in (new, old)):
        raise ValueError("Invalid prediction values")
    if device is not None:
        from round2.predict import predict_probabilities
        from round3.archive import infer

        run = ROOT / "work" / "cuda-runs" / "regional-evidence-v1"
        # Generate both prediction sets from the raw texts before loading the reference.
        old = check_labels("Previous mixture", predict_probabilities(corpus.test, device), old)
        new = check_labels("Final mixture", infer(run, lock, corpus.test, device), new)
    gold, trace = reference(corpus.test)
    scores = {"candidate": summarize(gold, new), "v2.4.5": summarize(gold, old)}
    ci = stratified_ci(gold, old, new, 10_000, 20261214)
    delta = scores["candidate"]["macro_f1"] - scores["v2.4.5"]["macro_f1"]
    if (scores != expected["results"] or trace != expected["provenance"] or ci != expected["paired_ci95"]
            or delta != expected["improvement"] or (scores["candidate"]["macro_f1"] >= 0.60) != expected["goal_reached"]):
        raise ValueError("The released archive metrics did not reproduce")
    return scores["candidate"]["macro_f1"], delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--from-weights", metavar="DEVICE", help="Run both original models on cpu or cuda:0")
    args = parser.parse_args()
    value, delta = replay(args.release, args.from_weights)
    print({"macro_f1": value, "gain": delta})


if __name__ == "__main__":
    main()
