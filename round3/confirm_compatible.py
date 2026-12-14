"""Confirm compatible-label experts on four reserved folds and against v2.4.5."""

import argparse
from pathlib import Path
import shutil

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import LANGS, file_hash, key, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from round2.lexical import fit, predict
from round3 import compatible_labels
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, release_sources
from round3.prior_adjusted import fold_setup
from round3.region_evidence import EPOCHS, SEED, held_out_groups, normalized_group

CONFIRMATION_FOLDS = (0, 2, 3, 4)
MINIMUM_FOLD_GAIN = 0.005
MINIMUM_RELEASE_GAIN = 0.003


def row_order(texts):
    return {name: key("\n".join(map(key, part))) for name, part in texts.items()}


def load_compatible(root, fold, corpus, train, hold, texts):
    directory = root / (f"compatible-fold{fold}" if fold is not None else "compatible-full")
    archive_path = directory / "dev.npz"
    meta = read_json(directory / "run.json")
    if ((meta["fold"], meta["seed"]) != (fold, SEED)
            or meta["train_sha256"] != corpus.audit["train_sha256"]
            or meta["rows_sha256"] != key(",".join(map(str, train)))
            or meta["row_orders"] != row_order(texts)
            or meta["implementation_sha256"] != file_hash(Path(compatible_labels.__file__))
            or meta["probabilities_sha256"] != file_hash(archive_path)):
        raise ValueError(f"Manifest mismatch in {directory}")
    for language, epochs in zip(LANGS, EPOCHS, strict=True):
        if [row["epoch"] for row in meta["records"][language]] != list(range(1, epochs + 1)):
            raise ValueError(f"Unexpected epoch list for {language}")
        if fold is None and meta["checkpoint_hashes"][language] != file_hash(directory / f"{language}.pt"):
            raise ValueError(f"Checkpoint changed: {language}")
    if fold is None and meta["runner_sha256"] != file_hash(Path(__file__)):
        raise ValueError("Full training runner changed")
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["hold_rows"], hold):
            raise ValueError(f"Holdout changed in {directory}")
        probabilities = {name: archive[name] for name in texts}
    for name, p in probabilities.items():
        if (p.shape != (len(texts[name]), 9) or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)):
            raise ValueError(f"Invalid compatible probabilities for {name}")
    return probabilities


def matched_routes(older, newer):
    if any(not np.array_equal(older[part].argmax(1) // 3, newer[part].argmax(1) // 3) for part in older):
        raise ValueError("The matched models used different language routes")


def fold_comparison(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    old = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    new = load_compatible(root, fold, corpus, train, hold, texts)
    matched_routes(old, new)
    train_texts = [corpus.train[i] for i in train]
    dev_texts = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], train_texts + dev_texts)
    _, ignored_dev = audit_pairs(dev_texts, corpus.train)
    lexical_model = fit(train_texts, corpus.y_train[train])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    raw = {name: np.vstack([mix(p[part], lexical[part]) for part in ("fit", "select", "hold")])
           for name, p in (("control", old), ("regional", new))}
    valid = np.flatnonzero(~ignored_hold)
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    predictions, offsets = calibrate(raw, y, np.flatnonzero(~ignored_dev), len(dev_texts) + valid)
    labels = corpus.y_train[hold[valid]]
    result = describe(labels, predictions)
    result.update(fold=fold, offsets=offsets)
    print({"fold": fold, "gain": result["improvement"]}, flush=True)
    return hold[valid], labels, predictions, result


def confirm(root):
    runs = [fold_comparison(root, i) for i in CONFIRMATION_FOLDS]
    rows = np.concatenate([r[0] for r in runs])
    y = np.concatenate([r[1] for r in runs])
    predictions = {name: np.concatenate([r[2][name] for r in runs]) for name in ("control", "regional")}
    result = describe(y, predictions)
    wins = sum(r[3]["improvement"] > 0 for r in runs)
    if len(rows) != 7217 or len(np.unique(rows)) != len(rows):
        raise ValueError("Confirmation rows differ from the audited design")
    archive = root / "compatible-confirmation.npz"
    np.savez_compressed(archive, rows=rows, **predictions)
    result.update(folds=[r[3] for r in runs], wins=wins, minimum_gain=MINIMUM_FOLD_GAIN,
                  passed=result["improvement"] >= MINIMUM_FOLD_GAIN and wins >= 3,
                  probabilities_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)))
    write_json(root / "compatible-confirmation.json", result)
    print({"rows": len(rows), "gain": result["improvement"], "wins": wins, "passed": result["passed"]}, flush=True)


def checked_confirmation(root, corpus):
    archive_path = root / "compatible-confirmation.npz"
    result = read_json(root / "compatible-confirmation.json")
    if (result["implementation_sha256"] != file_hash(Path(__file__))
            or result["probabilities_sha256"] != file_hash(archive_path)
            or tuple(row["fold"] for row in result["folds"]) != CONFIRMATION_FOLDS):
        raise ValueError("Compatibility confirmation files changed")
    rows_by_fold = [np.setdiff1d(held_out_groups(corpus, fold)[1], [4351, 6744, 7601])
                    for fold in CONFIRMATION_FOLDS]
    expected = np.concatenate(rows_by_fold)
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], expected) or len(expected) != 7217:
            raise ValueError("Compatibility confirmation indices differ from the audited design")
        y = corpus.y_train[expected]
        predictions = {name: archive[name] for name in ("control", "regional")}
    pooled = describe(y, predictions)
    if not np.isclose(pooled["improvement"], result["improvement"], atol=1e-14, rtol=0):
        raise ValueError("Compatibility confirmation gain changed")
    start = 0
    wins = 0
    for rows, saved in zip(rows_by_fold, result["folds"], strict=True):
        stop = start + len(rows)
        parts = {name: labels[start:stop] for name, labels in predictions.items()}
        fold_gain = describe(y[start:stop], parts)["improvement"]
        if not np.isclose(fold_gain, saved["improvement"], atol=1e-14, rtol=0):
            raise ValueError("A saved compatibility fold gain changed")
        wins += fold_gain > 0
        start = stop
    passed = pooled["improvement"] >= MINIMUM_FOLD_GAIN and wins >= 3
    if passed != result["passed"] or wins != result["wins"]:
        raise ValueError("Recomputed compatibility verdict disagrees")
    return passed


def fit_full(root):
    corpus = load()
    if not checked_confirmation(root, corpus):
        raise ValueError("Confirmation gate did not pass")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    rows, hold = held_out_groups(corpus, None)
    texts = {"fit": corpus.fit, "select": corpus.select}
    out = root / "compatible-full"
    out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < 4 * 1024**3:
        raise RuntimeError("Need 4 GiB to retain three final expert checkpoints")
    router, tokenizer = model_and_tokenizer("router", device)
    columns = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, columns].argmax(1) for name, part in texts.items()}
    del router
    probabilities = {name: np.zeros((len(part), 9)) for name, part in texts.items()}
    history, checkpoints = {}, {}
    for i, language in enumerate(LANGS):
        model, tokenizer, history[language] = compatible_labels.fit_language(corpus, rows, i, device)
        for name, part in texts.items():
            indices = np.flatnonzero(routes[name] == i)
            if len(indices):
                raw = logits(model, tokenizer, [part[j] for j in indices], device)[:, :3]
                probabilities[name][indices, 3*i : 3*i + 3] = softmax(raw)
        path = out / f"{language}.pt"
        staging = path.with_suffix(".tmp")
        torch.save({name: tensor.cpu() for name, tensor in model.state_dict().items()}, staging)
        staging.replace(path)
        checkpoints[language] = file_hash(path)
        del model
    archive = out / "dev.npz"
    np.savez_compressed(archive, **probabilities, hold_rows=hold)
    write_json(out / "run.json", dict(
        fold=None, seed=SEED, records=history, checkpoint_hashes=checkpoints, train_sha256=corpus.audit["train_sha256"],
        rows_sha256=key(",".join(map(str, rows))), row_orders=row_order(texts),
        probabilities_sha256=file_hash(archive), implementation_sha256=file_hash(Path(compatible_labels.__file__)),
        runner_sha256=file_hash(Path(__file__)), torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def compare_release(root):
    corpus = load(unlock_selection=True)
    train, hold = held_out_groups(corpus, None)
    texts = {"fit": corpus.fit, "select": corpus.select}
    old = release_sources(corpus)
    newer = load_compatible(root, None, corpus, train, hold, texts)
    new = np.vstack([newer["fit"], newer["select"]])
    matched_routes({"all": old["expert-resume"]}, {"all": new})
    raw = {"control": mix(old["expert-resume"], old["lexical-certainty"]),
           "regional": mix(new, old["lexical-certainty"])}
    dev = corpus.fit + corpus.select
    _, excluded = audit_pairs(dev, corpus.train)
    fit_rows = np.flatnonzero(~excluded[:len(corpus.fit)])
    select_rows = np.flatnonzero(~excluded[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit_rows), dtype=int) for name in raw}
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for train_idx, hold_idx in splitter.split(fit_rows, y[fit_rows], [normalized_group(dev[i]) for i in fit_rows]):
        estimates, _ = calibrate(raw, y, fit_rows[train_idx], fit_rows[hold_idx])
        for name, result in estimates.items():
            predictions[name][hold_idx] = result
    fit_dev = describe(y[fit_rows], predictions)
    compare_select, _ = calibrate(raw, y, fit_rows, select_rows)
    select_dev = describe(y[select_rows], compare_select)
    all_rows = np.r_[fit_rows, select_rows]
    _, final_offsets = calibrate(raw, y, all_rows, all_rows)
    result = dict(fit_oof=fit_dev, fit_to_select=select_dev, final_offsets=final_offsets["regional"],
                  scored_rows_sha256=key("\n".join(key(dev[i]) for i in all_rows)),
                  full_manifest_sha256=file_hash(root / "compatible-full/run.json"),
                  implementation_sha256=file_hash(Path(__file__)), minimum_gain=MINIMUM_RELEASE_GAIN,
                  passed=fit_dev["improvement"] >= MINIMUM_RELEASE_GAIN
                  and select_dev["improvement"] >= MINIMUM_RELEASE_GAIN)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("confirm", "full", "dev"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.stage == "dev":
        result = compare_release(args.root)
        write_json(args.root / "compatible-release-comparison.json", result)
        print({"fit_gain": result["fit_oof"]["improvement"], "select_gain": result["fit_to_select"]["improvement"],
               "passed": result["passed"]}, flush=True)
    else:
        {"confirm": confirm, "full": fit_full}[args.stage](args.root)


if __name__ == "__main__":
    main()
