"""Replay archived development selection after excluding flagged development rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from data import key, load
from experiment import read_json
from models import common_shift
from round2.dev import apply_recipe, fit_recipe, objective, read_dev, subset, text_features
from round2.evaluation import LOCKED, RELEASE, pick


def replay(overlap_report):
    corpus = load(unlock_selection=True)
    raw = read_dev(corpus)
    development = read_json(RELEASE / "development.json")
    locked = read_json(LOCKED)
    original_name = locked["name"]
    if pick(development) != original_name:
        raise ValueError("Archived selection rule does not recover the frozen finalist")
    texts = corpus.fit + corpus.select
    gold = np.r_[corpus.y_fit, corpus._selection_labels]
    features = text_features(texts)
    keep = np.ones(len(gold), dtype=bool)
    flagged = overlap_report["cross_split"]["dev_to_train"]["flagged_pairs"]
    if not flagged:
        raise ValueError("No development overlap to replay")
    for pair in flagged:
        index = pair["row_index_0_based"]
        if pair["row_sha256"] != key(texts[index]):
            raise ValueError("Flagged row does not match the ordered development data")
        keep[index] = False

    original_fit = np.arange(len(corpus.fit))
    original_select = np.arange(len(corpus.fit), len(gold))
    folds = list(StratifiedGroupKFold(
        5, shuffle=True, random_state=development["fold_seed"]
    ).split(texts, gold, list(map(key, texts))))
    baseline = common_shift(raw["B2-6"], 1)
    fit = original_fit[keep[original_fit]]
    select = original_select[keep[original_select]]
    filtered_baseline_oof = objective(gold[keep], baseline[keep])
    filtered = {
        **development,
        "results": {},
        "controls": {"v1_control": {"select_f1": objective(gold[select], baseline[select])}},
    }
    original_baseline = development["controls"]["v1_control"]["select_f1"]
    np.testing.assert_allclose(
        objective(gold[original_select], baseline[original_select]),
        original_baseline,
        atol=1e-12,
    )

    def predict(recipe, train, held):
        fitted = fit_recipe(recipe, subset(raw, train), features[train], gold[train])
        return apply_recipe(fitted, subset(raw, held), features[held])

    for name, recipe in development["recipes"].items():
        oof = np.zeros_like(baseline)
        filtered_oof = np.zeros_like(oof)
        for train, held in folds:
            oof[held] = predict(recipe, train, held)
            kept_train, kept_held = train[keep[train]], held[keep[held]]
            filtered_oof[kept_held] = predict(recipe, kept_train, kept_held)
        validation = predict(recipe, original_fit, original_select)
        expected = development["results"][name]
        np.testing.assert_allclose(
            [objective(gold, oof), objective(gold[original_select], validation)],
            [expected["oof_f1"], expected["fit_to_select_f1"]],
            atol=1e-12, rtol=0,
        )
        holdout = predict(recipe, fit, select)
        filtered_oof_f1 = objective(gold[keep], filtered_oof[keep])
        filtered["results"][name] = {
            "oof_f1": filtered_oof_f1,
            "fit_to_select_f1": objective(gold[select], holdout),
            "delta_to_v1": filtered_oof_f1 - filtered_baseline_oof,
        }

    new_name = pick(filtered)
    remaining = np.flatnonzero(keep)
    same_recipe_refitted = fit_recipe(
        development["recipes"][original_name], subset(raw, remaining), features[keep], gold[keep]
    )
    locked_offsets = np.asarray(locked["recipe"]["offsets"])
    new_offsets = np.asarray(same_recipe_refitted["offsets"])
    return {
        "scope": "Development only. Original fold membership is retained and calibrations are refitted after exclusion. Model checkpoints, archived test predictions and selection files are not changed.",
        "rows_removed": len(flagged),
        "checked_recipes": len(filtered["results"]),
        "original_recipe": original_name,
        "recipe_after_exclusion": new_name,
        "same_recipe_full_dev_parameters_match": same_recipe_refitted == locked["recipe"],
        "same_recipe_full_dev_offset_max_absolute_change": float(np.max(np.abs(new_offsets - locked_offsets))),
        "original_scores": {k: development["results"][original_name][k] for k in ("oof_f1", "fit_to_select_f1", "delta_to_v1")},
        "original_recipe_scores_after_exclusion": filtered["results"][original_name],
        "selected_recipe_scores_after_exclusion": filtered["results"][new_name],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlap_report", type=Path)
    print(json.dumps(replay(read_json(parser.parse_args().overlap_report)), indent=2))
