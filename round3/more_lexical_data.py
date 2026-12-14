"""Test adding labeled development texts to the lexical component."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import write_json
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, release_sources
from round3.region_evidence import held_out_groups, normalized_group

GAIN_REQUIRED = 0.003


def training_extension(corpus):
    report, excludes = audit_pairs(corpus.select, corpus.train + corpus.fit)
    return np.flatnonzero(~excludes), report


def fit_with_extension(train, labels, extra, extra_y):
    return fit(train + extra, np.r_[labels, extra_y])


def compare_train(corpus, root, extra_rows):
    extra = [corpus.select[i] for i in extra_rows]
    extra_y = corpus._selection_labels[extra_rows]
    hold_indices = []
    predictions = {name: [] for name in ("control", "regional")}
    for fold in range(5):
        train, hold = held_out_groups(corpus, fold)
        texts = {"fit": corpus.fit, "select": corpus.select, "hold": [corpus.train[i] for i in hold]}
        neural = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
        train_texts = [corpus.train[i] for i in train]
        _, exclude = audit_pairs(texts["hold"], train_texts + extra + corpus.fit)
        _, exclude_fit = audit_pairs(corpus.fit, train_texts + extra)
        control = fit(train_texts, corpus.y_train[train])
        expanded = fit_with_extension(train_texts, corpus.y_train[train], extra, extra_y)
        raw = {name: np.vstack([mix(neural[part], predict(model, texts[part])) for part in ("fit", "hold")])
               for name, model in (("control", control), ("regional", expanded))}
        y = np.r_[corpus.y_fit, corpus.y_train[hold]]
        valid_hold = np.flatnonzero(~exclude) + len(corpus.fit)
        values, _ = calibrate(raw, y, np.flatnonzero(~exclude_fit), valid_hold)
        for name, pred in values.items():
            predictions[name].append(pred)
        hold_indices.append(hold[~exclude])
        print(f"Expanded lexical: outer fold {fold} finished", flush=True)
    rows = np.concatenate(hold_indices)
    values = {name: np.concatenate(parts) for name, parts in predictions.items()}
    return rows, values, describe(corpus.y_train[rows], values)


def compare_dev(corpus, extra_rows):
    source = release_sources(corpus)
    old = source["expert-resume"]
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    original = mix(old, source["lexical-certainty"])
    y_calibration = np.arange(len(corpus.fit))
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=20261214)
    groups = [normalized_group(corpus.select[i]) for i in extra_rows]
    predictions = {name: np.empty(len(extra_rows), dtype=int) for name in ("control", "regional")}
    for in_fold, held in splitter.split(extra_rows, corpus._selection_labels[extra_rows], groups):
        select_train = extra_rows[in_fold]
        extra = [corpus.select[i] for i in select_train]
        expanded = fit_with_extension(corpus.train, corpus.y_train, extra, corpus._selection_labels[select_train])
        rows = extra_rows[held]
        held_texts = [corpus.select[i] for i in rows]
        _, excluded = audit_pairs(held_texts, extra)
        if excluded.any():
            raise ValueError("An augmentation fold has near duplicates in the evaluation rows")
        valid = rows + len(corpus.fit)
        raw = {"control": original[np.r_[y_calibration, valid]],
               "regional": mix(old[np.r_[y_calibration, valid]], predict(expanded, corpus.fit + held_texts))}
        test = np.arange(len(held)) + len(corpus.fit)
        values, _ = calibrate(raw, y[np.r_[y_calibration, valid]], y_calibration, test)
        for name, pred in values.items():
            predictions[name][held] = pred
    return predictions, describe(corpus._selection_labels[extra_rows], predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = load(unlock_selection=True)
    extra_rows, overlap = training_extension(corpus)
    rows, train_predictions, outer = compare_train(corpus, args.root, extra_rows)
    dev_predictions, cross_fit = compare_dev(corpus, extra_rows)
    path = args.output.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rows=rows, select_rows=extra_rows,
                        **{f"outer_{name}": p for name, p in train_predictions.items()},
                        **{f"dev_{name}": p for name, p in dev_predictions.items()})
    passed = (outer["improvement"] >= GAIN_REQUIRED and outer["paired_ci95"][0] > 0
              and cross_fit["improvement"] >= GAIN_REQUIRED)
    write_json(args.output, dict(
        train_oof=outer, select_oof=cross_fit, select_train_overlap=overlap,
        select_sha256=key("\n".join(key(corpus.select[i]) for i in extra_rows)),
        predictions_sha256=file_hash(path), implementation_sha256=file_hash(Path(__file__)),
        minimum_gain=GAIN_REQUIRED, passed=passed,
    ))
    print({"train_gain": outer["improvement"], "select_gain": cross_fit["improvement"], "passed": passed}, flush=True)


if __name__ == "__main__":
    main()
