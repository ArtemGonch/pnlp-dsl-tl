"""Compare a fixed mix with v2.4.5 on development data only."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import ROOT, file_hash, key, load
from evaluate import stratified_ci, summarize
from experiment import read_json, write_json
from round2.dev import OUT, anchored_mix, fit_offsets, general_shift
from round2.evaluation import LOCKED
from round2.predict import approved_recipe, verify_files
from round3.compare import AUXILIARY_WEIGHT, REGULARIZATION, load_predictions, mix
from round3.region_evidence import held_out_groups, normalized_group

NEW_EXPERT_WEIGHT = 0.30
MINIMUM_GAIN = 0.003


def release_sources(corpus):
    approved_recipe()
    hashes = read_json(LOCKED)["hashes"]
    sources = {}
    for tag in ("expert-resume", "lexical-certainty"):
        path = OUT / f"dev-{tag}.npz"
        meta_path = path.with_suffix(".json") if tag == "expert-resume" else OUT / f"{tag}.json"
        verify_files(ROOT, [path, meta_path], hashes)
        manifest = read_json(meta_path)
        array_hash = manifest.get("probabilities_sha256", manifest.get("dev_predictions_sha256"))
        if array_hash != file_hash(path) or manifest["train_sha256"] != corpus.audit["train_sha256"]:
            raise ValueError(f"Invalid development cache for {tag}")
        with np.load(path, allow_pickle=False) as archive:
            for part in ("fit", "select"):
                rows = getattr(corpus, part)
                p = archive[f"p_{part}"]
                if (archive[f"sha_{part}"].item() != corpus.audit[f"{part}_sha256"]
                        or p.shape != (len(rows), 9) or not np.isfinite(p).all()
                        or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)):
                    raise ValueError(f"Unexpected {tag} {part} predictions")
            sources[tag] = np.vstack([archive["p_fit"], archive["p_select"]])
    return sources


def mix_new(incumbent, new):
    return anchored_mix({"incumbent": incumbent, "new": new}, "incumbent", ["new"], NEW_EXPERT_WEIGHT)


def compare(y, predictions):
    scores = {name: summarize(y, value) for name, value in predictions.items()}
    gain = scores["regional"]["macro_f1"] - scores["released"]["macro_f1"]
    gain_to_control = scores["regional"]["macro_f1"] - scores["control"]["macro_f1"]
    return dict(rows=len(y), scores=scores, gain_to_released=gain, gain_to_control=gain_to_control,
                paired_ci95=stratified_ci(y, predictions["released"], predictions["regional"], 10_000, 20261214))


def calibrate(raw, y, train, test):
    result = {}
    offsets = {}
    for name, prob in raw.items():
        matrix = fit_offsets(prob[train], y[train], REGULARIZATION)
        result[name] = general_shift(prob[test], matrix).argmax(1)
        offsets[name] = matrix.tolist()
    return result, offsets


def audit(root):
    corpus = load(unlock_selection=True)
    texts = {"fit": corpus.fit, "select": corpus.select}
    train, empty = held_out_groups(corpus, None)
    source = release_sources(corpus)
    old = source["expert-resume"]
    lexical = source["lexical-certainty"]
    raw = {"released": mix(old, lexical)}
    manifests = {}
    for variant in AUXILIARY_WEIGHT:
        folder = root / f"full-{variant}"
        expert = load_predictions(folder, variant, None, train, empty, corpus, texts)
        candidate = np.vstack([expert["fit"], expert["select"]])
        if not np.array_equal(candidate.argmax(1) // 3, old.argmax(1) // 3):
            raise ValueError("Candidate routes do not match the incumbent on development rows")
        raw[variant] = mix(mix_new(old, candidate), lexical)
        manifests[variant] = file_hash(folder / "run.json")
    dev = corpus.fit + corpus.select
    overlap, excluded = audit_pairs(dev, corpus.train)
    fit = np.flatnonzero(~excluded[:len(corpus.fit)])
    select = np.flatnonzero(~excluded[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    split = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    predictions = {name: np.empty(len(fit), dtype=int) for name in raw}
    folds = []
    for train_index, hold_index in split.split(fit, y[fit], [normalized_group(dev[i]) for i in fit]):
        values, _ = calibrate(raw, y, fit[train_index], fit[hold_index])
        for name, prediction in values.items():
            predictions[name][hold_index] = prediction
        folds.append({name: summarize(y[fit[hold_index]], pred)["macro_f1"] for name, pred in values.items()})
    fit_result = compare(y[fit], predictions)
    fitted, half_offsets = calibrate(raw, y, fit, select)
    select_result = compare(y[select], fitted)
    all_rows = np.r_[fit, select]
    _, final_offsets = calibrate(raw, y, all_rows, all_rows)
    both = {name: np.r_[predictions[name], fitted[name]] for name in raw}
    combined = compare(y[all_rows], both)
    return dict(fit_oof=fit_result, fit_to_select=select_result, combined=combined, folds=folds,
                dev_overlap=overlap, half_offsets=half_offsets, final_offsets=final_offsets,
                manifests=manifests, row_sha256=key("\n".join(map(key, dev))),
                scored_rows_sha256=key("\n".join(key(dev[i]) for i in all_rows)),
                minimum_gain=MINIMUM_GAIN, new_expert_weight=NEW_EXPERT_WEIGHT,
                development_gate=fit_result["gain_to_released"] >= MINIMUM_GAIN
                and select_result["gain_to_released"] >= MINIMUM_GAIN
                and combined["gain_to_control"] >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    write_json(args.output, result)
    print({"fit_delta": result["fit_oof"]["gain_to_released"],
           "select_delta": result["fit_to_select"]["gain_to_released"],
           "development_gate": result["development_gate"]}, flush=True)


if __name__ == "__main__":
    main()
