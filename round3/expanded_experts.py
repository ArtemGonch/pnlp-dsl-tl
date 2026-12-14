"""Compare seed ensembles with and without additional supervised texts."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import LANGS, file_hash, key, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from round2.lexical import fit, predict
from round2.seed_stability import SEEDS, train_expert
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate
from round3.more_lexical_data import training_extension
from round3.region_evidence import held_out_groups

VARIANTS = ("same-data", "extra-data")
ENSEMBLE_WEIGHT = 1 / 3


def fold_setup(fold):
    corpus = load(unlock_selection=True)
    train, hold = held_out_groups(corpus, fold)
    texts = {"fit": corpus.fit, "select": corpus.select, "hold": [corpus.train[i] for i in hold]}
    extra, _ = training_extension(corpus)
    return corpus, train, hold, texts, extra


def sample(corpus, train, extra, variant):
    texts = [corpus.train[i] for i in train]
    labels = corpus.y_train[train]
    if variant == "extra-data":
        texts.extend(corpus.select[i] for i in extra)
        labels = np.r_[labels, corpus._selection_labels[extra]]
    return replace(corpus, train=texts, y_train=labels)


def digest_sample(data):
    return key("\n".join(f"{key(text)}:{label}" for text, label in zip(data.train, data.y_train, strict=True)))


def run_train(root, fold, seed, variant):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus, train, hold, texts, extra = fold_setup(fold)
    fit_data = sample(corpus, train, extra, variant)
    out = root / f"expanded-fold{fold}-{variant}-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    router, tokenizer = model_and_tokenizer("router", device)
    indices = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, indices].argmax(1) for name, part in texts.items()}
    del router
    probabilities = {name: np.zeros((len(part), 9)) for name, part in texts.items()}
    for i, lang in enumerate(LANGS):
        torch.set_float32_matmul_precision("high")
        model, tokenizer = train_expert(fit_data, lang, seed, device)
        torch.set_float32_matmul_precision("highest")
        for name, part in texts.items():
            rows = np.flatnonzero(routes[name] == i)
            if len(rows):
                probabilities[name][rows, 3*i:3*i+3] = softmax(logits(model, tokenizer, [part[j] for j in rows], device))
        del model
    archive = out / "dev.npz"
    np.savez_compressed(archive, **probabilities, hold_rows=hold)
    write_json(out / "run.json", dict(
        fold=fold, seed=seed, variant=variant, train_sha256=digest_sample(fit_data),
        row_sha256={part: key("\n".join(map(key, values))) for part, values in texts.items()},
        probabilities_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def load_seed(root, fold, seed, variant, train_sha, hold, texts):
    directory = root / f"expanded-fold{fold}-{variant}-{seed}"
    meta = read_json(directory / "run.json")
    archive_path = directory / "dev.npz"
    if ((meta["fold"], meta["seed"], meta["variant"]) != (fold, seed, variant)
            or meta["train_sha256"] != train_sha or meta["probabilities_sha256"] != file_hash(archive_path)
            or meta["implementation_sha256"] != file_hash(Path(__file__))
            or meta["row_sha256"] != {part: key("\n".join(map(key, values))) for part, values in texts.items()}):
        raise ValueError(f"Provenance mismatch in {directory}")
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(hold, archive["hold_rows"]):
            raise ValueError(f"Holdout changed in {directory}")
        result = {name: archive[name] for name in texts}
    if any(p.shape != (len(texts[name]), 9) or not np.isfinite(p).all() or (p < 0).any()
           or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0) for name, p in result.items()):
        raise ValueError(f"Invalid prediction scores in {directory}")
    return result


def compare(root, fold):
    corpus, train, hold, texts, extra = fold_setup(fold)
    anchor = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    train_texts = [corpus.train[i] for i in train]
    added_texts = [corpus.select[i] for i in extra]
    _, excluded = audit_pairs(texts["hold"], train_texts + added_texts + corpus.fit)
    _, excluded_fit = audit_pairs(corpus.fit, train_texts + added_texts)
    lexical_model = fit(train_texts, corpus.y_train[train])
    lexical = {name: predict(lexical_model, texts[name]) for name in ("fit", "hold")}
    experts = {"original": anchor}
    for variant in VARIANTS:
        hash_train = digest_sample(sample(corpus, train, extra, variant))
        seed_runs = [load_seed(root, fold, seed, variant, hash_train, hold, texts) for seed in SEEDS]
        if any(not np.array_equal(p[name].argmax(1) // 3, anchor[name].argmax(1) // 3)
               for name in texts for p in seed_runs):
            raise ValueError("Experts used different routes")
        experts[variant] = {name: (1 - ENSEMBLE_WEIGHT) * anchor[name]
                            + ENSEMBLE_WEIGHT * np.mean([p[name] for p in seed_runs], axis=0)
                            for name in texts}
    raw = {variant: np.vstack([mix(p[name], lexical[name]) for name in ("fit", "hold")])
           for variant, p in experts.items()}
    y = corpus.y_train[hold[~excluded]]
    scores, _ = calibrate(raw, np.r_[corpus.y_fit, corpus.y_train[hold]], np.flatnonzero(~excluded_fit),
                          np.flatnonzero(~excluded) + len(corpus.fit))
    return dict(fold=fold, rows=len(y),
                adding_experts_effect=describe(y, {"control": scores["original"], "regional": scores["same-data"]}),
                extra_data_effect=describe(y, {"control": scores["same-data"], "regional": scores["extra-data"]}),
                total_effect=describe(y, {"control": scores["original"], "regional": scores["extra-data"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    if args.stage == "train":
        if args.seed is None or args.variant is None:
            parser.error("Training requires a seed and an arm")
        run_train(args.root, args.fold, args.seed, args.variant)
    else:
        result = compare(args.root, args.fold)
        write_json(args.root / f"expanded-expert-fold{args.fold}.json", result)
        print({name: row["improvement"] for name, row in result.items() if isinstance(row, dict)}, flush=True)


if __name__ == "__main__":
    main()
