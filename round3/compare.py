"""Compare matched experts on held-out training rows without reading archive labels."""

import argparse
from pathlib import Path

import numpy as np

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import LANGS, file_hash, key, load
from evaluate import stratified_ci, summarize
from experiment import read_json, write_json
from round2.dev import anchored_mix, fit_offsets, general_shift
from round2.lexical import fit, predict
from round3 import region_evidence
from round3.region_evidence import AUXILIARY_WEIGHT, BATCH, EPOCHS, FOLD_SEED, SEED, held_out_groups
from snapshots import ENCODERS

LEXICAL_WEIGHT = 0.30
REGULARIZATION = 0.005
MINIMUM_GAIN = 0.003


def load_predictions(directory, variant, fold, train_rows, hold_rows, corpus, texts):
    meta = read_json(directory / "run.json")
    archive_path = directory / "dev.npz"
    expected_rows = {part: key("\n".join(map(key, values))) for part, values in texts.items()}
    if (meta["variant"] != variant or meta["fold"] != fold
            or meta["data"] != corpus.audit["pinned_revision"]
            or meta["implementation_sha256"] != file_hash(Path(region_evidence.__file__))
            or (meta["seed"], meta["fold_seed"], meta["batch"]) != (SEED, FOLD_SEED, BATCH)
            or meta["auxiliary_weight"] != AUXILIARY_WEIGHT[variant]
            or meta["train_sha256"] != corpus.audit["train_sha256"]
            or meta["train_rows_sha256"] != key(",".join(map(str, train_rows)))
            or meta["row_sha256"] != expected_rows
            or meta["probabilities_sha256"] != file_hash(archive_path)):
        raise ValueError(f"Manifest mismatch in {directory}")
    for language, epochs in zip(LANGS, EPOCHS, strict=True):
        record = meta["records"][language]
        if (record["snapshot"] != list(ENCODERS[language][:2])
                or [row["epoch"] for row in record["epochs"]] != list(range(1, epochs + 1))):
            raise ValueError(f"Unexpected {language} training configuration in {directory}")
        checkpoint = record.get("checkpoint_sha256")
        if fold is None and variant == "regional" and not checkpoint:
            raise ValueError(f"Missing retained {language} checkpoint hash in {directory}")
        if checkpoint is not None and file_hash(directory / f"{language}.pt") != checkpoint:
            raise ValueError(f"Changed {language} checkpoint in {directory}")
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["hold_rows"], hold_rows):
            raise ValueError(f"Unexpected holdout indices in {directory}")
        probabilities = {part: archive[part] for part in texts}
    for part, p in probabilities.items():
        if (p.shape != (len(texts[part]), 9) or not np.isfinite(p).all()
                or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)):
            raise ValueError(f"Invalid probabilities for {part} in {directory}")
    return probabilities


def mix(experts, lexical):
    return anchored_mix({"experts": experts, "lexical": lexical}, "experts", ["lexical"], LEXICAL_WEIGHT)


def evaluate_fold(corpus, root, fold):
    train, hold = held_out_groups(corpus, fold)
    training_texts = [corpus.train[i] for i in train]
    texts = {"fit": corpus.fit, "select": corpus.select, "hold": [corpus.train[i] for i in hold]}
    split_audit, excluded = audit_pairs(texts["hold"], training_texts + texts["fit"] + texts["select"])
    dev_audit, dev_excluded = audit_pairs(texts["fit"] + texts["select"], corpus.train)
    dev_y = np.r_[corpus.y_fit, corpus._selection_labels]
    control, regional = (
        load_predictions(root / f"fold{fold}-{variant}", variant, fold, train, hold, corpus, texts)
        for variant in AUXILIARY_WEIGHT
    )
    if any(not np.array_equal(control[part].argmax(1) // 3, regional[part].argmax(1) // 3) for part in texts):
        raise ValueError("The matched experts used different language routes")
    lexical_model = fit(training_texts, corpus.y_train[train])
    lexical = {part: predict(lexical_model, values) for part, values in texts.items()}
    predictions = {}
    offsets = {}
    for variant, experts in (("control", control), ("regional", regional)):
        val_prob = mix(np.vstack([experts["fit"], experts["select"]]),
                       np.vstack([lexical["fit"], lexical["select"]]))
        matrix = fit_offsets(val_prob[~dev_excluded], dev_y[~dev_excluded], REGULARIZATION)
        fused = mix(experts["hold"], lexical["hold"])
        predictions[variant] = general_shift(fused, matrix).argmax(1)[~excluded]
        offsets[variant] = matrix.tolist()
    y = corpus.y_train[hold[~excluded]]
    result = describe(y, predictions)
    result.update(fold=fold, train_rows=len(train), excluded_hold_rows=int(excluded.sum()),
                  excluded_dev_rows=int(dev_excluded.sum()), offsets=offsets,
                  holdout_overlap=split_audit, calibration_overlap=dev_audit,
                  artifacts={name: file_hash(root / f"fold{fold}-{name}" / "run.json") for name in AUXILIARY_WEIGHT})
    return hold[~excluded], y, predictions, result


def describe(y, predictions):
    results = {name: summarize(y, value) for name, value in predictions.items()}
    return dict(rows=len(y), scores=results,
                improvement=results["regional"]["macro_f1"] - results["control"]["macro_f1"],
                paired_ci95=stratified_ci(y, predictions["control"], predictions["regional"], 10_000, 20261214))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)), choices=range(5))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.folds) != len(set(args.folds)):
        parser.error("The same fold cannot be counted twice")
    corpus = load(unlock_selection=True)
    runs = [evaluate_fold(corpus, args.root, fold) for fold in args.folds]
    rows = np.concatenate([r[0] for r in runs])
    labels = np.concatenate([r[1] for r in runs])
    predictions = {name: np.concatenate([r[2][name] for r in runs]) for name in AUXILIARY_WEIGHT}
    result = describe(labels, predictions)
    result.update(folds=[r[3] for r in runs], minimum_gain=MINIMUM_GAIN,
                  fit_scope="Held-out rows from the pinned train split. Offsets fit on dev only.",
                  pooled_gate=len(runs) == 5 and result["improvement"] >= MINIMUM_GAIN
                  and result["paired_ci95"][0] > 0)
    predictions_path = args.output.with_suffix(".npz")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(predictions_path, rows=rows, **predictions)
    result["predictions_sha256"] = file_hash(predictions_path)
    result["implementation_sha256"] = file_hash(Path(__file__))
    write_json(args.output, result)
    print({"rows": len(rows), "improvement": result["improvement"], "ci95": result["paired_ci95"],
           "pooled_gate": result["pooled_gate"]}, flush=True)


if __name__ == "__main__":
    main()
