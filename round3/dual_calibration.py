"""Check whether temperature and offset shrinkage help together."""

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
from round3.offset_shrink import SHRINKAGE
from round3.region_evidence import normalized_group
from round3.temperature_blend import blend, fit_temperatures

MINIMUM_GAIN = 0.003


def partition(experts, lexical, y, train, held, prior):
    p = mix(experts, lexical)
    t = fit_temperatures(experts[train], lexical[train], y[train])
    q = blend(experts, lexical, t)
    base = fit_offsets(p[train], y[train], REGULARIZATION)
    tempered = fit_offsets(q[train], y[train], REGULARIZATION)
    hybrid = (1 - SHRINKAGE) * tempered + SHRINKAGE * prior
    shrunk = (1 - SHRINKAGE) * base + SHRINKAGE * prior
    variants = {"control": (p, base), "temperature": (q, tempered), "shrink": (p, shrunk), "regional": (q, hybrid)}
    return {name: general_shift(values[held], offsets).argmax(1) for name, (values, offsets) in variants.items()}, t, hybrid


def audit(root):
    corpus = load(unlock_selection=True)
    source = release_sources(corpus)
    experts, lexical = source["expert-resume"], source["lexical-certainty"]
    prior_path = root / "offset-shrink-prior.npz"
    prior_report = read_json(root / "offset-shrink-comparison.json")
    if prior_report["prior_predictions_sha256"] != file_hash(prior_path):
        raise ValueError("Training prior does not match the previous calibration report")
    with np.load(prior_path, allow_pickle=False) as archive:
        indices = archive["rows"]
        expected = np.setdiff1d(np.arange(len(corpus.train)), [4351, 6744, 7601])
        if not np.array_equal(np.sort(indices), expected):
            raise ValueError("Unexpected training prior coverage")
        p = archive["probabilities"]
        if p.shape != (len(indices), 9) or (p < 0).any() or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
            raise ValueError("Invalid training-OOF probabilities")
        prior = fit_offsets(p, corpus.y_train[indices], REGULARIZATION)
    if not np.array_equal(prior, prior_report["train_prior"]):
        raise ValueError("Training prior failed to reproduce")
    dev = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev, corpus.train)
    fit = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit), dtype=int) for name in ("control", "temperature", "shrink", "regional")}
    split = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for train, held in split.split(fit, y[fit], [normalized_group(dev[i]) for i in fit]):
        values, _, _ = partition(experts, lexical, y, fit[train], fit[held], prior)
        for name, est in values.items():
            predictions[name][held] = est
    held, _, _ = partition(experts, lexical, y, fit, select, prior)
    comparisons = {name: {"fit_oof": describe(y[fit], {"control": predictions[name], "regional": predictions["regional"]}),
                           "fit_to_select": describe(y[select], {"control": held[name], "regional": held["regional"]})}
                   for name in ("control", "temperature", "shrink")}
    all_rows = np.r_[fit, select]
    _, final_t, final_b = partition(experts, lexical, y, all_rows, all_rows, prior)
    gains = [comparisons["control"][part]["improvement"] for part in ("fit_oof", "fit_to_select")]
    return dict(comparisons=comparisons, final_temperatures=final_t.tolist(), final_offsets=final_b.tolist(),
                archive_prior_sha256=file_hash(prior_path), implementation_sha256=file_hash(Path(__file__)),
                minimum_gain=MINIMUM_GAIN, promising=min(gains) >= MINIMUM_GAIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    write_json(args.root / "dual-calibration-comparison.json", result)
    rows = result["comparisons"]["control"]
    print({"fit_gain": rows["fit_oof"]["improvement"], "select_gain": rows["fit_to_select"]["improvement"],
           "promising": result["promising"]}, flush=True)


if __name__ == "__main__":
    main()
