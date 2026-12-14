"""Test training-time log-prior adjustment with the same per-language experts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import LANGS, file_hash, key, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from neural import tokens_for
from round2.dev import general_shift
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate
from round3.region_evidence import BATCH, EPOCHS, SEED, expert, held_out_groups

TAU = 0.5


def train_language(corpus, train, i, device):
    language = LANGS[i]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model, tokenizer = expert(language, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=1e-6)
    rows = train[corpus.y_train[train] // 3 == i]
    counts = np.bincount(corpus.y_train[rows] % 3, minlength=3)
    if np.any(counts == 0):
        raise ValueError(f"A class has no training examples for {language}")
    labels = torch.as_tensor(corpus.y_train % 3, device=device)
    adjustment = torch.as_tensor(TAU * np.log(counts / counts.sum()), dtype=torch.float32, device=device)
    epochs = []
    for epoch in range(1, EPOCHS[i] + 1):
        started = perf_counter()
        model.train()
        order = rng.permutation(rows)
        total = torch.zeros((), device=device)
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            tokens = tokens_for(tokenizer, [corpus.train[k] for k in batch], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values = model(**tokens).logits[:, :3].float()
                loss = F.cross_entropy(values + adjustment, labels[batch])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        row = dict(epoch=epoch, loss=float(total / len(rows)), seconds=perf_counter() - started)
        if not np.isfinite(row["loss"]):
            raise ValueError(f"Non-finite training loss for {language}")
        epochs.append(row)
        print(language, row, flush=True)
    return model, tokenizer, dict(counts=counts.tolist(), epochs=epochs)


def fold_setup(fold):
    corpus = load(unlock_selection=True)
    train, hold = held_out_groups(corpus, fold)
    texts = {"fit": corpus.fit, "select": corpus.select, "hold": [corpus.train[j] for j in hold]}
    return corpus, train, hold, texts


def run_train(root, fold):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus, train, hold, texts = fold_setup(fold)
    out = root / f"prior-adjusted-fold{fold}"
    out.mkdir(parents=True, exist_ok=False)
    router, tokenizer = model_and_tokenizer("router", device)
    indices = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, indices].argmax(1) for name, part in texts.items()}
    del router
    probabilities = {name: np.zeros((len(part), 9)) for name, part in texts.items()}
    records = {}
    for i, lang in enumerate(LANGS):
        model, tokenizer, records[lang] = train_language(corpus, train, i, device)
        for name, part in texts.items():
            rows = np.flatnonzero(routes[name] == i)
            if len(rows):
                raw = logits(model, tokenizer, [part[j] for j in rows], device)[:, :3]
                probabilities[name][rows, 3*i : 3*i + 3] = softmax(raw)
        del model
    archive = out / "dev.npz"
    np.savez_compressed(archive, **probabilities, hold_rows=hold)
    write_json(out / "run.json", dict(
        fold=fold, tau=TAU, seed=SEED, records=records, train_sha256=corpus.audit["train_sha256"],
        train_rows_sha256=key(",".join(map(str, train))), row_sha256={part: key("\n".join(map(key, rows))) for part, rows in texts.items()},
        probabilities_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def evaluate(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    control = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    directory = root / f"prior-adjusted-fold{fold}"
    archive_path = directory / "dev.npz"
    meta = read_json(directory / "run.json")
    if ((meta["fold"], meta["tau"], meta["seed"]) != (fold, TAU, SEED)
            or meta["train_sha256"] != corpus.audit["train_sha256"]
            or meta["train_rows_sha256"] != key(",".join(map(str, train)))
            or meta["row_sha256"] != {name: key("\n".join(map(key, part))) for name, part in texts.items()}
            or meta["implementation_sha256"] != file_hash(Path(__file__))
            or meta["probabilities_sha256"] != file_hash(archive_path)):
        raise ValueError("Training or prediction data differs from its manifest")
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["hold_rows"], hold):
            raise ValueError("Holdout rows changed")
        adjusted = {name: archive[name] for name in texts}
    for name in texts:
        p = adjusted[name]
        if (p.shape != control[name].shape or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)
                or not np.array_equal(p.argmax(1) // 3, control[name].argmax(1) // 3)):
            raise ValueError("Invalid candidate predictions or different routing")
    train_texts = [corpus.train[j] for j in train]
    lexical_model = fit(train_texts, corpus.y_train[train])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, calibration_excluded = audit_pairs(dev, corpus.train)
    _, hold_excluded = audit_pairs(texts["hold"], train_texts + dev)
    prior = np.vstack([np.asarray(meta["records"][lang]["counts"], dtype=float) for lang in LANGS])
    normalized = prior / prior.sum(axis=1, keepdims=True)
    posthoc = {name: general_shift(p, -TAU * np.log(normalized)) for name, p in control.items()}
    raw = {name: np.vstack([mix(p[part], lexical[part]) for part in ("fit", "select", "hold")])
           for name, p in (("control", control), ("regional", adjusted), ("posthoc", posthoc))}
    valid = np.flatnonzero(~hold_excluded)
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    predictions, offsets = calibrate(raw, y, np.flatnonzero(~calibration_excluded), len(dev) + valid)
    y_hold = corpus.y_train[hold[valid]]
    result = describe(y_hold, {name: predictions[name] for name in ("control", "regional")})
    versus_posthoc = describe(y_hold, {"control": predictions["posthoc"], "regional": predictions["regional"]})
    rankings = {}
    for i, lang in enumerate(LANGS):
        rankings[lang] = {}
        for country in (1, 2):
            a, b = 3 * i, 3 * i + country
            take = np.isin(y_hold, [a, b]) & (control["hold"][valid].argmax(1) // 3 == i)
            rankings[lang][country] = {name: roc_auc_score(
                y_hold[take] == a, np.log(np.maximum(p["hold"][valid[take], a], 1e-12))
                - np.log(np.maximum(p["hold"][valid[take], b], 1e-12)))
                for name, p in (("control", control), ("regional", adjusted))}
    result.update(fold=fold, tau=TAU, offsets=offsets, versus_posthoc=versus_posthoc,
                  pairwise_auc=rankings, effect="Train-only prior adjustment with matched CE control")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    args = parser.parse_args()
    if args.stage == "train":
        run_train(args.root, args.fold)
    else:
        result = evaluate(args.root, args.fold)
        write_json(args.root / f"prior-adjusted-fold{args.fold}.json", result)
        print({"improvement": result["improvement"], "ci95": result["paired_ci95"]}, flush=True)


if __name__ == "__main__":
    main()
