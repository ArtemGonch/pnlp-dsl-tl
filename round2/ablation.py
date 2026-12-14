"""Compare two fixed calibration recipes on development data."""

import argparse

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from data import file_hash, key, load
from evaluate import stratified_ci
from experiment import read_json, write_json
from round2.dev import apply_recipe, fit_recipe, read_dev, subset, text_features
from round2.evaluation import LOCKED, RELEASE


OUTPUT = RELEASE / "lexical_ablation.json"
DEVELOPMENT = RELEASE / "development.json"
EXPERTS_ONLY = "expert-resume/probabilities/anchor/0"
EXPERTS_WITH_LEXICAL = "expert-resume/probabilities/lexical/0.3"
SENSITIVITY_SEEDS = (7, 17, 34, 51, 71, 91, 123, 232, 515, 2026)


def macro_f1(y, predictions):
    return f1_score(y, predictions, labels=range(9), average="macro", zero_division=0)


def encode_label_vector(labels):
    # Track 1 has nine labels, so each predicted class fits in one digit.
    return "".join(str(label) for label in labels)


def decode_label_vector(labels):
    return [int(label) for label in labels]


def compare(y, predictions, seed):
    control, mixture = predictions
    control_f1, mixture_f1 = macro_f1(y, control), macro_f1(y, mixture)
    return {
        "rows": len(y),
        "experts_f1": control_f1,
        "mixture_f1": mixture_f1,
        "difference": mixture_f1 - control_f1,
        "ci95": stratified_ci(y, control, mixture, draws=10_000, seed=seed),
    }


def collect(corpus, report):
    texts = corpus.fit + corpus.select
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    split = len(corpus.fit)
    groups = [key(text) for text in texts]
    features = text_features(texts)
    raw = read_dev(corpus)
    recipes = [report["recipes"][name] for name in (EXPERTS_ONLY, EXPERTS_WITH_LEXICAL)]

    def held_predictions(train, held):
        train_raw, held_raw = subset(raw, train), subset(raw, held)
        fitted = [fit_recipe(recipe, train_raw, features[train], y[train]) for recipe in recipes]
        return [
            [apply_recipe({**recipe, "offsets": calibration["offsets"]}, held_raw, features[held]).argmax(axis=1)
             for recipe in fitted]
            for calibration in fitted
        ]

    oof_by_seed = {}
    main_fold_ids = None
    crossed_oof = None
    for seed in SENSITIVITY_SEEDS:
        oof = np.empty((2, 2, len(y)), dtype=int)
        fold_ids = np.empty(len(y), dtype=int)
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold_id, (train, held) in enumerate(splitter.split(texts, y, groups)):
            oof[:, :, held] = held_predictions(train, held)
            fold_ids[held] = fold_id
        oof_by_seed[str(seed)] = [encode_label_vector(oof[0, 0]), encode_label_vector(oof[1, 1])]
        if seed == report["fold_seed"]:
            main_fold_ids = encode_label_vector(fold_ids)
            crossed_oof = [[encode_label_vector(values) for values in row] for row in oof]
    if main_fold_ids is None:
        raise ValueError("The original development seed is missing")
    crossed_select = np.asarray(held_predictions(np.arange(split), np.arange(split, len(y))))
    return {
        "oof_by_seed": oof_by_seed,
        "crossed_oof": crossed_oof,
        "crossed_select": [[encode_label_vector(values) for values in row] for row in crossed_select],
        "fold_ids": main_fold_ids,
    }


def summarize_predictions(corpus, report, predictions):
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    oof_by_seed = {seed: [decode_label_vector(values) for values in pair]
                   for seed, pair in predictions["oof_by_seed"].items()}
    oof = np.asarray(oof_by_seed[str(report["fold_seed"])])
    crossed_oof = np.asarray([[decode_label_vector(values) for values in row] for row in predictions["crossed_oof"]])
    crossed_select = np.asarray([[decode_label_vector(values) for values in row] for row in predictions["crossed_select"]])
    select = crossed_select[[0, 1], [0, 1]]
    np.testing.assert_array_equal(oof, crossed_oof[[0, 1], [0, 1]])
    fold_ids = np.asarray(decode_label_vector(predictions["fold_ids"]))
    pooled = compare(y, oof, seed=2026)
    holdout = compare(corpus._selection_labels, select, seed=2026)
    folds = [compare(y[fold_ids == i], oof[:, fold_ids == i], seed=100 + i) for i in range(5)]
    for name, prefix in ((EXPERTS_ONLY, "experts"), (EXPERTS_WITH_LEXICAL, "mixture")):
        previous = report["results"][name]
        np.testing.assert_allclose(pooled[f"{prefix}_f1"], previous["oof_f1"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(holdout[f"{prefix}_f1"], previous["fit_to_select_f1"], atol=1e-12, rtol=0)
        np.testing.assert_allclose([row[f"{prefix}_f1"] for row in folds], previous["per_fold_f1"], atol=1e-12, rtol=0)
    sensitivity = {}
    for seed in SENSITIVITY_SEEDS:
        control, mixture = oof_by_seed[str(seed)]
        sensitivity[str(seed)] = macro_f1(y, mixture) - macro_f1(y, control)
    return {
        "candidates": [EXPERTS_ONLY, EXPERTS_WITH_LEXICAL],
        "development_sha256": file_hash(DEVELOPMENT),
        "selection_sha256": file_hash(LOCKED),
        "row_order_sha256": [corpus.audit[f"{part}_sha256"] for part in ("fit", "select")],
        "archive_test_scored": False,
        "pooled": pooled,
        "holdout": holdout,
        "folds": folds,
        "fold_seed_sensitivity": sensitivity,
        "crossed_calibration": {
            "row_order": ["expert_offsets", "mixture_offsets"],
            "column_order": ["expert_probabilities", "mixture_probabilities"],
            "oof_f1": [[macro_f1(y, values) for values in row] for row in crossed_oof],
            "holdout_f1": [[macro_f1(corpus._selection_labels, values) for values in row] for row in crossed_select],
        },
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "reproduce"))
    args = parser.parse_args()
    corpus = load(unlock_selection=True)
    development = read_json(DEVELOPMENT)
    if args.stage == "collect":
        result = summarize_predictions(corpus, development, collect(corpus, development))
        write_json(OUTPUT, result)
    else:
        result = read_json(OUTPUT)
        replay = summarize_predictions(corpus, development, result["predictions"])
        if replay != result:
            raise ValueError("Development ablation differs from the saved evidence")
    for key in ("pooled", "holdout"):
        print(key, result[key])


if __name__ == "__main__":
    main()
