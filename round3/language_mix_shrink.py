"""Check whether train-OOF offsets stabilize the EN/ES encoder mixture."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, load
from experiment import read_json, write_json
from round2.dev import fit_offsets, general_shift
from round3.compare import REGULARIZATION, describe, mix
from round3.compare_release import release_sources
from round3.language_mix import MINIMUM_GAIN, combine, read_full
from round3.region_evidence import normalized_group

SHRINK = 0.50


def calibrate_pair(base, candidate, routed, labels, train, held, prior):
    old_offsets = fit_offsets(base[train], labels[train], REGULARIZATION)
    offsets = fit_offsets(candidate[train], labels[train], REGULARIZATION)
    offsets[:2] = (1 - SHRINK) * offsets[:2] + SHRINK * prior[:2]
    offsets[2] = old_offsets[2]
    old = general_shift(base[held], old_offsets).argmax(1)
    new = general_shift(candidate[held], offsets).argmax(1)
    pt = routed[held].argmax(1) // 3 == 2
    if not np.array_equal(old[pt], new[pt]):
        raise ValueError("An EN/ES calibration changed Portuguese predictions")
    return {"control": old, "regional": new}, offsets.tolist()


def audit(root):
    corpus = load(unlock_selection=True)
    source = release_sources(corpus)
    texts = {"fit": corpus.fit, "select": corpus.select}
    new = read_full(root, corpus, texts)
    old = source["expert-resume"]
    lexical = source["lexical-certainty"]
    base, candidate = mix(old, lexical), mix(combine(old, new["roberta-en"], new["xlmr-large"]), lexical)
    prior_path = root / "offset-shrink-prior.npz"
    prior_report = read_json(root / "offset-shrink-comparison.json")
    if prior_report["prior_predictions_sha256"] != file_hash(prior_path):
        raise ValueError("The train-OOF calibration data changed")
    with np.load(prior_path, allow_pickle=False) as archive:
        indices = archive["rows"]
        if not np.array_equal(np.sort(indices), np.setdiff1d(np.arange(len(corpus.train)), [4351, 6744, 7601])):
            raise ValueError("Unexpected train-OOF calibration rows")
        prior = fit_offsets(archive["probabilities"], corpus.y_train[indices], REGULARIZATION)
    if not np.array_equal(prior, prior_report["train_prior"]):
        raise ValueError("The train-OOF prior did not reproduce")
    dev = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev, corpus.train)
    fit = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    labels = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit), dtype=int) for name in ("control", "regional")}
    split = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for a, b in split.split(fit, labels[fit], [normalized_group(dev[i]) for i in fit]):
        estimates, _ = calibrate_pair(base, candidate, old, labels, fit[a], fit[b], prior)
        for name, part in estimates.items():
            predictions[name][b] = part
    fit_dev = describe(labels[fit], predictions)
    select_predictions, _ = calibrate_pair(base, candidate, old, labels, fit, select, prior)
    select_dev = describe(labels[select], select_predictions)
    all_rows = np.r_[fit, select]
    _, final = calibrate_pair(base, candidate, old, labels, all_rows, all_rows, prior)
    return dict(fit_oof=fit_dev, fit_to_select=select_dev, final_offsets=final,
                prior_predictions_sha256=file_hash(prior_path), implementation_sha256=file_hash(Path(__file__)),
                passed=fit_dev["improvement"] >= MINIMUM_GAIN and select_dev["improvement"] >= MINIMUM_GAIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    write_json(args.root / "language-mix-shrink.json", result)
    print({"fit_gain": result["fit_oof"]["improvement"], "select_gain": result["fit_to_select"]["improvement"],
           "passed": result["passed"]}, flush=True)


if __name__ == "__main__":
    main()
