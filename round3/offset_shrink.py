"""Shrink development offsets toward estimates from held-out training rows."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import write_json
from round2.dev import fit_offsets, general_shift
from round2.lexical import fit, predict
from round3.compare import REGULARIZATION, describe, load_predictions, mix
from round3.compare_release import release_sources
from round3.prior_adjusted import fold_setup
from round3.region_evidence import normalized_group

SHRINKAGE = 0.50
MINIMUM_GAIN = 0.003


def collect_priors(root):
    rows = []
    values = []
    for fold in range(5):
        corpus, train, hold, texts = fold_setup(fold)
        exp = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
        train_texts = [corpus.train[i] for i in train]
        _, ignored = audit_pairs(texts["hold"], train_texts + corpus.fit + corpus.select)
        lex = fit(train_texts, corpus.y_train[train])
        keep = np.flatnonzero(~ignored)
        values.append(mix(exp["hold"], predict(lex, texts["hold"]))[keep])
        rows.append(hold[keep])
        print(f"Fold {fold}: retained {len(keep)} rows", flush=True)
    indices = np.concatenate(rows)
    if len(indices) != 9021 or not np.array_equal(np.sort(indices), np.setdiff1d(np.arange(len(corpus.train)), [4351, 6744, 7601])):
        raise ValueError("Training prior does not cover the expected held-out rows")
    p = np.vstack(values)
    target = root / "offset-shrink-prior.npz"
    np.savez_compressed(target, rows=indices, probabilities=p)
    priors = fit_offsets(p, corpus.y_train[indices], REGULARIZATION)
    return priors, target


def compare_partition(raw, y, train, held, priors):
    baseline = fit_offsets(raw[train], y[train], REGULARIZATION)
    adjusted = (1 - SHRINKAGE) * baseline + SHRINKAGE * priors
    predictions = {name: general_shift(raw[held], offsets).argmax(1)
                   for name, offsets in (("control", baseline), ("regional", adjusted))}
    return predictions, adjusted.tolist()


def audit(root):
    prior, archive = collect_priors(root)
    return compare_dev(prior, file_hash(archive))


def compare_dev(prior, prior_digest):
    corpus = load(unlock_selection=True)
    sources = release_sources(corpus)
    raw = mix(sources["expert-resume"], sources["lexical-certainty"])
    dev = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev, corpus.train)
    fit_rows = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit_rows), dtype=int) for name in ("control", "regional")}
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for train, held in splitter.split(fit_rows, y[fit_rows], [normalized_group(dev[i]) for i in fit_rows]):
        values, _ = compare_partition(raw, y, fit_rows[train], fit_rows[held], prior)
        for name, p in values.items():
            predictions[name][held] = p
    fit = describe(y[fit_rows], predictions)
    p_select, _ = compare_partition(raw, y, fit_rows, select, prior)
    select_result = describe(y[select], p_select)
    all_rows = np.r_[fit_rows, select]
    _, final = compare_partition(raw, y, all_rows, all_rows, prior)
    return dict(fit_oof=fit, fit_to_select=select_result, train_prior=prior.tolist(), final_offsets=final,
                prior_predictions_sha256=prior_digest, implementation_sha256=file_hash(Path(__file__)),
                minimum_gain=MINIMUM_GAIN,
                promising=fit["improvement"] >= MINIMUM_GAIN and select_result["improvement"] >= MINIMUM_GAIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    write_json(args.root / "offset-shrink-comparison.json", result)
    print({"fit_gain": result["fit_oof"]["improvement"], "select_gain": result["fit_to_select"]["improvement"],
           "promising": result["promising"]}, flush=True)


if __name__ == "__main__":
    main()
