"""Combine the English and Spanish gains while preserving Portuguese."""

import argparse
from pathlib import Path
import shutil

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices
from round2.dev import general_shift
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, release_sources
from round3.confirm_compatible import row_order
from round3.confirm_roberta import FOLDS, MINIMUM_GAIN, replace_en
from round3.confirm_xlmr import average, routed_predictions
from round3.encoder_swap import CONFIG, fit_model, open_encoder, read_run
from round3.prior_adjusted import fold_setup
from round3.region_evidence import SEED, held_out_groups, normalized_group


def combine(incumbent, roberta, large):
    replacement = average(incumbent, large)
    merged = replace_en(incumbent, roberta)
    es = incumbent.argmax(1) // 3 == 1
    merged[es] = replacement[es]
    return merged


def compare_partition(base, new, experts, y, train, held):
    p, offsets = calibrate({"control": base, "regional": new}, y, train, held)
    offsets["regional"][2] = offsets["control"][2]
    p["regional"] = general_shift(new[held], offsets["regional"]).argmax(1)
    pt = experts[held].argmax(1) // 3 == 2
    if not np.array_equal(p["control"][pt], p["regional"][pt]):
        raise ValueError("The experiment changed a Portuguese prediction")
    return p, offsets["regional"]


def fold_comparison(root, fold):
    corpus, rows, hold, texts = fold_setup(fold)
    old = load_predictions(root / f"fold{fold}-control", "control", fold, rows, hold, corpus, texts)
    en, es = (read_run(root, variant, fold, corpus, rows, hold, texts) for variant in ("roberta-en", "xlmr-large"))
    new = {part: combine(old[part], en[part], es[part]) for part in texts}
    training = [corpus.train[i] for i in rows]
    lexical_model = fit(training, corpus.y_train[rows])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], training + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    base, changed = (np.vstack([mix(p[part], lexical[part]) for part in texts]) for p in (old, new))
    keep = np.flatnonzero(~ignored_hold)
    y_hold = corpus.y_train[hold[keep]]
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    estimates, offsets = compare_partition(base, changed, np.vstack(list(old.values())), y,
                                           np.flatnonzero(~ignored_dev), len(dev) + keep)
    result = describe(y_hold, estimates)
    result.update(fold=fold, offsets=offsets)
    print({"fold": fold, "gain": result["improvement"]}, flush=True)
    return hold[keep], y_hold, estimates, result


def folds(root):
    runs = [fold_comparison(root, fold) for fold in FOLDS]
    rows = np.concatenate([r[0] for r in runs])
    if len(rows) != 7217 or len(np.unique(rows)) != len(rows):
        raise ValueError("Unexpected confirmation coverage")
    gold = np.concatenate([r[1] for r in runs])
    estimates = {name: np.concatenate([r[2][name] for r in runs]) for name in ("control", "regional")}
    result = describe(gold, estimates)
    wins = sum(r[3]["improvement"] > 0 for r in runs)
    archive = root / "language-mix-confirmation.npz"
    np.savez_compressed(archive, rows=rows, **estimates)
    result.update(folds=[r[3] for r in runs], wins=wins,
                  passed=result["improvement"] >= MINIMUM_GAIN and wins >= 3,
                  predictions_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)))
    write_json(root / "language-mix-confirmation.json", result)
    print({"gain": result["improvement"], "wins": wins, "passed": result["passed"]}, flush=True)


def full_large(root, snapshots):
    if not read_json(root / "language-mix-confirmation.json")["passed"]:
        raise ValueError("Language mixture confirmation did not pass")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus = load()
    rows, _ = held_out_groups(corpus, None)
    texts = {"fit": corpus.fit, "select": corpus.select}
    out = root / "language-mix-xlmr-full"
    out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < 5 * 1024**3:
        raise RuntimeError("Need 5 GiB to retain the selected XLM-R Large checkpoint")
    router, tokenizer = model_and_tokenizer("router", device)
    cols = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, cols].argmax(1) for name, part in texts.items()}
    del router
    torch.manual_seed(SEED)
    parameters = CONFIG["xlmr-large"]
    model, tokenizer, snapshot = open_encoder(snapshots, parameters, device)
    history = fit_model(model, tokenizer, corpus, rows, parameters, device)
    predictions = {name: routed_predictions(model, tokenizer, part, routes[name], device) for name, part in texts.items()}
    checkpoint = out / "xlmr-large.pt"
    stage = checkpoint.with_suffix(".tmp")
    torch.save({name: tensor.cpu() for name, tensor in model.state_dict().items()}, stage)
    stage.replace(checkpoint)
    archive = out / "dev.npz"
    np.savez_compressed(archive, **predictions)
    write_json(out / "run.json", dict(
        parameters=parameters, snapshot=snapshot, history=history, seed=SEED,
        rows_sha256=key(",".join(map(str, rows))), train_sha256=corpus.audit["train_sha256"],
        row_orders=row_order(texts), checkpoint_sha256=file_hash(checkpoint), predictions_sha256=file_hash(archive),
        implementation_sha256=file_hash(Path(__file__)), torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def read_full(root, corpus, texts):
    prediction = {}
    for variant, name in (("roberta-en", "roberta-en-full"), ("xlmr-large", "language-mix-xlmr-full")):
        meta = read_json(root / name / "run.json")
        path = root / name / "dev.npz"
        if (meta["parameters"] != CONFIG[variant] or meta["seed"] != SEED
                or meta["train_sha256"] != corpus.audit["train_sha256"] or meta["row_orders"] != row_order(texts)
                or meta["predictions_sha256"] != file_hash(path)
                or meta["checkpoint_sha256"] != file_hash(root / name / f"{variant}.pt")):
            raise ValueError(f"Input for {variant} differs from its manifest")
        with np.load(path, allow_pickle=False) as archive:
            prediction[variant] = np.vstack([archive["fit"], archive["select"]])
    return prediction


def dev_audit(root):
    corpus = load(unlock_selection=True)
    sources = release_sources(corpus)
    texts = {"fit": corpus.fit, "select": corpus.select}
    models = read_full(root, corpus, texts)
    old = sources["expert-resume"]
    lexical = sources["lexical-certainty"]
    other = combine(old, models["roberta-en"], models["xlmr-large"])
    b, a = mix(old, lexical), mix(other, lexical)
    dev = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev, corpus.train)
    fit = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit), dtype=int) for name in ("control", "regional")}
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for train, hold in splitter.split(fit, y[fit], [normalized_group(dev[i]) for i in fit]):
        estimated, _ = compare_partition(b, a, old, y, fit[train], fit[hold])
        for name, result in estimated.items():
            predictions[name][hold] = result
    fit_dev = describe(y[fit], predictions)
    estimated, _ = compare_partition(b, a, old, y, fit, select)
    select_dev = describe(y[select], estimated)
    all_rows = np.r_[fit, select]
    _, final = compare_partition(b, a, old, y, all_rows, all_rows)
    return dict(fit_oof=fit_dev, fit_to_select=select_dev, final_offsets=final,
                passed=fit_dev["improvement"] >= MINIMUM_GAIN and select_dev["improvement"] >= MINIMUM_GAIN,
                implementation_sha256=file_hash(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("folds", "full", "dev"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    if args.stage == "full":
        if args.snapshots is None:
            parser.error("The full model needs a pinned snapshot directory")
        full_large(args.root, args.snapshots)
    elif args.stage == "folds":
        folds(args.root)
    else:
        result = dev_audit(args.root)
        write_json(args.root / "language-mix-development.json", result)
        print({"fit_gain": result["fit_oof"]["improvement"], "select_gain": result["fit_to_select"]["improvement"],
               "passed": result["passed"]}, flush=True)


if __name__ == "__main__":
    main()
