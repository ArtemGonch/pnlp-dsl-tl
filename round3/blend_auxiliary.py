"""Validate probability averaging of the paired auxiliary and CE experts."""

import argparse
from pathlib import Path

import numpy as np

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, load
from experiment import write_json
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate
from round3.prior_adjusted import fold_setup

WEIGHT = 0.50
MINIMUM_GAIN = 0.003


def evaluate_fold(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    source = {
        name: load_predictions(root / f"fold{fold}-{name}", name, fold, train, hold, corpus, texts)
        for name in ("control", "regional")
    }
    if any(not np.array_equal(source["control"][part].argmax(1) // 3,
                              source["regional"][part].argmax(1) // 3) for part in texts):
        raise ValueError("The two expert models have different language routes")
    train_texts = [corpus.train[i] for i in train]
    dev_texts = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], train_texts + dev_texts)
    _, ignored_dev = audit_pairs(dev_texts, corpus.train)
    lexical_model = fit(train_texts, corpus.y_train[train])
    lexical = {name: predict(lexical_model, rows) for name, rows in texts.items()}
    candidates = {
        "control": source["control"],
        "auxiliary": source["regional"],
        "regional": {part: (1 - WEIGHT) * source["control"][part] + WEIGHT * source["regional"][part]
                     for part in texts},
    }
    raw = {name: np.vstack([mix(values[part], lexical[part]) for part in ("fit", "select", "hold")])
           for name, values in candidates.items()}
    dev_y = np.r_[corpus.y_fit, corpus._selection_labels]
    valid_hold = np.flatnonzero(~ignored_hold)
    y = corpus.y_train[hold[valid_hold]]
    predictions, offsets = calibrate(raw, np.r_[dev_y, corpus.y_train[hold]], np.flatnonzero(~ignored_dev),
                                    len(dev_y) + valid_hold)
    result = describe(y, {name: predictions[name] for name in ("control", "regional")})
    result.update(fold=fold, offsets=offsets, versus_auxiliary=describe(
        y, {"control": predictions["auxiliary"], "regional": predictions["regional"]}))
    print({"fold": fold, "gain": result["improvement"], "gain_to_aux": result["versus_auxiliary"]["improvement"]},
          flush=True)
    return hold[valid_hold], y, predictions, result


def audit(root, folds, output):
    runs = [evaluate_fold(root, fold) for fold in folds]
    rows = np.concatenate([r[0] for r in runs])
    truth = np.concatenate([r[1] for r in runs])
    predictions = {name: np.concatenate([r[2][name] for r in runs]) for name in ("control", "regional", "auxiliary")}
    result = describe(truth, {name: predictions[name] for name in ("control", "regional")})
    result.update(folds=[r[3] for r in runs], weight=WEIGHT, minimum_gain=MINIMUM_GAIN,
                  versus_auxiliary=describe(truth, {"control": predictions["auxiliary"],
                                                   "regional": predictions["regional"]}))
    result["promising"] = (len(folds) == 5 and result["improvement"] >= MINIMUM_GAIN
                           and result["versus_auxiliary"]["improvement"] >= 0
                           and sum(r[3]["improvement"] > 0 for r in runs) >= 3)
    archive = output.with_suffix(".npz")
    archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, rows=rows, **predictions)
    result["predictions_sha256"] = file_hash(archive)
    write_json(output, result)
    print({"gain": result["improvement"], "gain_to_aux": result["versus_auxiliary"]["improvement"],
           "promising": result["promising"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)), choices=range(5))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.folds) != len(set(args.folds)):
        parser.error("The same fold cannot be counted twice")
    audit(args.root, args.folds, args.output)


if __name__ == "__main__":
    main()
