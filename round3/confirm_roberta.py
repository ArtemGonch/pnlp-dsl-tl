"""Validate a replacement English encoder while fixing all other predictions."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from round2.dev import general_shift
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, release_sources
from round3.confirm_compatible import row_order
from round3.encoder_swap import CONFIG, fit_model, open_encoder, read_run
from round3.prior_adjusted import fold_setup
from round3.region_evidence import SEED, held_out_groups, normalized_group

FOLDS = (1, 2, 3, 4)
MINIMUM_GAIN = 0.003
VARIANT = "roberta-en"


def replace_en(base, added):
    en = base.argmax(1) // 3 == 0
    if (added.shape != base.shape or (added < 0).any() or not np.isfinite(added).all()
            or not np.allclose(added.sum(1), en, atol=2e-6, rtol=0) or (added[:, 3:] != 0).any()):
        raise ValueError("The new English expert did not use the same routes")
    combined = base.copy()
    weight = CONFIG[VARIANT]["weight"]
    combined[en] = (1 - weight) * base[en] + weight * added[en]
    return combined


def evaluate_slice(base, adjusted, anchors, y, train, held):
    p, offsets = calibrate({"control": base, "regional": adjusted}, y, train, held)
    offsets["regional"][1:] = offsets["control"][1:]
    p["regional"] = general_shift(adjusted[held], offsets["regional"]).argmax(1)
    unaffected = anchors[held].argmax(1) // 3 != 0
    if not np.array_equal(p["regional"][unaffected], p["control"][unaffected]):
        raise ValueError("An English-only replacement changed another language's predictions")
    return p, offsets["regional"]


def eval_fold(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    base = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    raw = read_run(root, VARIANT, fold, corpus, train, hold, texts)
    changed = {part: replace_en(base[part], raw[part]) for part in texts}
    training = [corpus.train[i] for i in train]
    lexical_model = fit(training, corpus.y_train[train])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], training + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    b = np.vstack([mix(base[part], lexical[part]) for part in texts])
    a = np.vstack([mix(changed[part], lexical[part]) for part in texts])
    valid = np.flatnonzero(~ignored_hold)
    hold_y = corpus.y_train[hold[valid]]
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    estimates, offsets = evaluate_slice(b, a, np.vstack(list(base.values())), y,
                                       np.flatnonzero(~ignored_dev), len(dev) + valid)
    result = describe(hold_y, estimates)
    result.update(fold=fold, offsets=offsets)
    print({"fold": fold, "gain": result["improvement"]}, flush=True)
    return hold[valid], hold_y, estimates, result


def confirm(root):
    runs = [eval_fold(root, fold) for fold in FOLDS]
    rows = np.concatenate([r[0] for r in runs])
    if len(rows) != 7217 or len(np.unique(rows)) != len(rows):
        raise ValueError("Unexpected confirmation coverage")
    y = np.concatenate([r[1] for r in runs])
    estimates = {name: np.concatenate([r[2][name] for r in runs]) for name in ("control", "regional")}
    aggregate = describe(y, estimates)
    wins = sum(r[3]["improvement"] > 0 for r in runs)
    archive = root / "roberta-confirmation.npz"
    np.savez_compressed(archive, rows=rows, **estimates)
    aggregate.update(folds=[r[3] for r in runs], wins=wins,
                     passed=aggregate["improvement"] >= MINIMUM_GAIN and wins >= 3,
                     predictions_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)))
    write_json(root / "roberta-confirmation.json", aggregate)
    print({"rows": len(rows), "gain": aggregate["improvement"], "wins": wins, "passed": aggregate["passed"]}, flush=True)


def train_full(root, snapshots):
    if not read_json(root / "roberta-confirmation.json")["passed"]:
        raise ValueError("RoBERTa confirmation did not pass")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus = load()
    rows, _ = held_out_groups(corpus, None)
    texts = {"fit": corpus.fit, "select": corpus.select}
    out = root / "roberta-en-full"
    out.mkdir(parents=True, exist_ok=False)
    router, tokenizer = model_and_tokenizer("router", device)
    cols = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, cols].argmax(1) for name, part in texts.items()}
    del router
    torch.manual_seed(SEED)
    parameters = CONFIG[VARIANT]
    model, tokenizer, provenance = open_encoder(snapshots, parameters, device)
    en_train = rows[corpus.y_train[rows] // 3 == 0]
    history = fit_model(model, tokenizer, corpus, en_train, parameters, device)
    candidate = {}
    for name, part in texts.items():
        scores = np.zeros((len(part), 9))
        en = np.flatnonzero(routes[name] == 0)
        scores[en, :3] = softmax(logits(model, tokenizer, [part[j] for j in en], device))
        candidate[name] = scores
    checkpoint = out / "roberta-en.pt"
    stage = checkpoint.with_suffix(".tmp")
    torch.save({name: tensor.cpu() for name, tensor in model.state_dict().items()}, stage)
    stage.replace(checkpoint)
    archive = out / "dev.npz"
    np.savez_compressed(archive, **candidate)
    write_json(out / "run.json", dict(
        variant=VARIANT, seed=SEED, parameters=parameters, snapshot=provenance, history=history,
        rows_sha256=key(",".join(map(str, en_train))), train_sha256=corpus.audit["train_sha256"],
        row_orders=row_order(texts), checkpoint_sha256=file_hash(checkpoint), predictions_sha256=file_hash(archive),
        implementation_sha256=file_hash(Path(__file__)), torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def audit_release(root):
    corpus = load(unlock_selection=True)
    sources = release_sources(corpus)
    texts = {"fit": corpus.fit, "select": corpus.select}
    out = root / "roberta-en-full"
    archive_path = out / "dev.npz"
    meta = read_json(out / "run.json")
    rows = np.flatnonzero(corpus.y_train // 3 == 0)
    if (meta["parameters"] != CONFIG[VARIANT] or meta["seed"] != SEED
            or meta["train_sha256"] != corpus.audit["train_sha256"] or meta["row_orders"] != row_order(texts)
            or meta["rows_sha256"] != key(",".join(map(str, rows)))
            or meta["checkpoint_sha256"] != file_hash(out / "roberta-en.pt")
            or meta["predictions_sha256"] != file_hash(archive_path) or meta["implementation_sha256"] != file_hash(Path(__file__))):
        raise ValueError("Full new English expert changed")
    with np.load(archive_path, allow_pickle=False) as archive:
        candidate = np.vstack([archive["fit"], archive["select"]])
    old = sources["expert-resume"]
    lexical = sources["lexical-certainty"]
    base, changed = mix(old, lexical), mix(replace_en(old, candidate), lexical)
    dev = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev, corpus.train)
    fit_dev = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    p_fit = {name: np.empty(len(fit_dev), dtype=int) for name in ("control", "regional")}
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for a, b in splits.split(fit_dev, y[fit_dev], [normalized_group(dev[i]) for i in fit_dev]):
        estimated, _ = evaluate_slice(base, changed, old, y, fit_dev[a], fit_dev[b])
        for name, values in estimated.items():
            p_fit[name][b] = values
    p_select, _ = evaluate_slice(base, changed, old, y, fit_dev, select)
    a = describe(y[fit_dev], p_fit)
    b = describe(y[select], p_select)
    final = np.r_[fit_dev, select]
    _, offsets = evaluate_slice(base, changed, old, y, final, final)
    result = dict(fit_oof=a, fit_to_select=b, offsets=offsets,
                  full_manifest_sha256=file_hash(out / "run.json"), implementation_sha256=file_hash(Path(__file__)),
                  passed=a["improvement"] >= MINIMUM_GAIN and b["improvement"] >= MINIMUM_GAIN)
    write_json(root / "roberta-release-comparison.json", result)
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
        {"confirm": confirm, "dev": audit_release}[args.stage](args.root)


if __name__ == "__main__":
    main()
