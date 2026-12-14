"""Confirm the routed XLM-R Large mixture without reusing the pilot fold."""

import argparse
from pathlib import Path
import shutil

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, release_sources
from round3.confirm_compatible import row_order
from round3.confirm_roberta import FOLDS, MINIMUM_GAIN
from round3.encoder_swap import CONFIG, fit_model, open_encoder, read_run
from round3.prior_adjusted import fold_setup
from round3.region_evidence import SEED, held_out_groups, normalized_group

VARIANT = "xlmr-large"


def average(incumbent, new):
    route = incumbent.argmax(1) // 3
    if (new.shape != incumbent.shape or (new < 0).any() or not np.isfinite(new).all()
            or not np.allclose(new.reshape(-1, 3, 3).sum(2), np.eye(3)[route], atol=2e-6, rtol=0)):
        raise ValueError("The multinational expert did not preserve the language route")
    weight = CONFIG[VARIANT]["weight"]
    return (1 - weight) * incumbent + weight * new


def evaluate_fold(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    old = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    new = read_run(root, VARIANT, fold, corpus, train, hold, texts)
    experts = {name: average(old[name], values) for name, values in new.items()}
    training = [corpus.train[i] for i in train]
    lexical_model = fit(training, corpus.y_train[train])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], training + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    raw = {name: np.vstack([mix(p[part], lexical[part]) for part in texts])
           for name, p in (("control", old), ("regional", experts))}
    keep = np.flatnonzero(~ignored_hold)
    y_hold = corpus.y_train[hold[keep]]
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    estimates, offsets = calibrate(raw, y, np.flatnonzero(~ignored_dev), len(dev) + keep)
    result = describe(y_hold, estimates)
    result.update(fold=fold, offsets=offsets)
    print({"fold": fold, "gain": result["improvement"]}, flush=True)
    return hold[keep], y_hold, estimates, result


def confirmation(root):
    runs = [evaluate_fold(root, fold) for fold in FOLDS]
    rows = np.concatenate([r[0] for r in runs])
    if len(rows) != 7217 or len(np.unique(rows)) != len(rows):
        raise ValueError("Unexpected confirmation coverage")
    y = np.concatenate([r[1] for r in runs])
    estimates = {name: np.concatenate([r[2][name] for r in runs]) for name in ("control", "regional")}
    aggregate = describe(y, estimates)
    wins = sum(r[3]["improvement"] > 0 for r in runs)
    archive = root / "xlmr-confirmation.npz"
    np.savez_compressed(archive, rows=rows, **estimates)
    aggregate.update(folds=[r[3] for r in runs], wins=wins,
                     passed=aggregate["improvement"] >= MINIMUM_GAIN and wins >= 3,
                     predictions_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)))
    write_json(root / "xlmr-confirmation.json", aggregate)
    print({"rows": len(rows), "gain": aggregate["improvement"], "wins": wins, "passed": aggregate["passed"]}, flush=True)


def routed_predictions(model, tokenizer, texts, route, device):
    results = np.zeros((len(texts), 9))
    for i in range(3):
        indices = np.flatnonzero(route == i)
        if len(indices):
            raw = logits(model, tokenizer, [texts[j] for j in indices], device)[:, 3*i : 3*i+3]
            results[indices, 3*i : 3*i+3] = softmax(raw)
    return results


def train_full(root, snapshots):
    if not read_json(root / "xlmr-confirmation.json")["passed"]:
        raise ValueError("XLM-R Large confirmation did not pass")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus = load()
    rows, _ = held_out_groups(corpus, None)
    texts = {"fit": corpus.fit, "select": corpus.select}
    out = root / "xlmr-large-full"
    out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < 5 * 1024**3:
        raise RuntimeError("Need 5 GiB to retain the selected XLM-R Large checkpoint")
    router, tokenizer = model_and_tokenizer("router", device)
    cols = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, cols].argmax(1) for name, part in texts.items()}
    del router
    torch.manual_seed(SEED)
    parameters = CONFIG[VARIANT]
    model, tokenizer, provenance = open_encoder(snapshots, parameters, device)
    history = fit_model(model, tokenizer, corpus, rows, parameters, device)
    candidate = {name: routed_predictions(model, tokenizer, part, routes[name], device) for name, part in texts.items()}
    checkpoint = out / "xlmr-large.pt"
    stage = checkpoint.with_suffix(".tmp")
    torch.save({name: tensor.cpu() for name, tensor in model.state_dict().items()}, stage)
    stage.replace(checkpoint)
    archive = out / "dev.npz"
    np.savez_compressed(archive, **candidate)
    write_json(out / "run.json", dict(
        variant=VARIANT, seed=SEED, parameters=parameters, snapshot=provenance, history=history,
        rows_sha256=key(",".join(map(str, rows))), train_sha256=corpus.audit["train_sha256"],
        row_orders=row_order(texts), checkpoint_sha256=file_hash(checkpoint), predictions_sha256=file_hash(archive),
        implementation_sha256=file_hash(Path(__file__)), torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def audit_release(root):
    corpus = load(unlock_selection=True)
    sources = release_sources(corpus)
    texts = {"fit": corpus.fit, "select": corpus.select}
    out = root / "xlmr-large-full"
    archive_path = out / "dev.npz"
    meta = read_json(out / "run.json")
    rows, _ = held_out_groups(corpus, None)
    if (meta["parameters"] != CONFIG[VARIANT] or meta["seed"] != SEED
            or meta["train_sha256"] != corpus.audit["train_sha256"] or meta["row_orders"] != row_order(texts)
            or meta["rows_sha256"] != key(",".join(map(str, rows)))
            or meta["checkpoint_sha256"] != file_hash(out / "xlmr-large.pt")
            or meta["predictions_sha256"] != file_hash(archive_path) or meta["implementation_sha256"] != file_hash(Path(__file__))):
        raise ValueError("Full XLM-R Large run changed")
    with np.load(archive_path, allow_pickle=False) as archive:
        candidate = np.vstack([archive["fit"], archive["select"]])
    old = sources["expert-resume"]
    lexical = sources["lexical-certainty"]
    raw = {"control": mix(old, lexical), "regional": mix(average(old, candidate), lexical)}
    dev = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev, corpus.train)
    fit_dev = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    p_fit = {name: np.empty(len(fit_dev), dtype=int) for name in raw}
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for a, b in splits.split(fit_dev, y[fit_dev], [normalized_group(dev[i]) for i in fit_dev]):
        estimated, _ = calibrate(raw, y, fit_dev[a], fit_dev[b])
        for name, values in estimated.items():
            p_fit[name][b] = values
    p_select, _ = calibrate(raw, y, fit_dev, select)
    a = describe(y[fit_dev], p_fit)
    b = describe(y[select], p_select)
    final = np.r_[fit_dev, select]
    _, offsets = calibrate(raw, y, final, final)
    result = dict(fit_oof=a, fit_to_select=b, offsets=offsets["regional"],
                  full_manifest_sha256=file_hash(out / "run.json"), implementation_sha256=file_hash(Path(__file__)),
                  passed=a["improvement"] >= MINIMUM_GAIN and b["improvement"] >= MINIMUM_GAIN)
    write_json(root / "xlmr-release-comparison.json", result)
    print({"fit_gain": a["improvement"], "select_gain": b["improvement"], "passed": result["passed"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("confirm", "full", "dev"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    if args.stage == "full":
        if args.snapshots is None:
            parser.error("Full training needs the snapshot directory")
        train_full(args.root, args.snapshots)
    else:
        {"confirm": confirmation, "dev": audit_release}[args.stage](args.root)


if __name__ == "__main__":
    main()
