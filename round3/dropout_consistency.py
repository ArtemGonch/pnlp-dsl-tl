"""Compare a two-pass CE control with dropout-consistent dialect experts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import LANGS, file_hash, key
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from neural import tokens_for
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate
from round3.confirm_compatible import matched_routes, row_order
from round3.prior_adjusted import fold_setup
from round3.region_evidence import BATCH, EPOCHS, SEED, expert

LOSS_WEIGHT = {"two-pass": 0.0, "rdrop": 1.0}


def training_loss(first, second, gold, weight):
    first, second = first[:, :3].float(), second[:, :3].float()
    ce = (F.cross_entropy(first, gold) + F.cross_entropy(second, gold)) / 2
    if not weight:
        return ce
    a, b = first.log_softmax(1), second.log_softmax(1)
    divergence = ((a.exp() - b.exp()) * (a - b)).sum(1).mean() / 2
    return ce + weight * divergence


def fit_one(corpus, rows, i, device, weight):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model, tokenizer = expert(LANGS[i], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=1e-6)
    lang_rows = rows[corpus.y_train[rows] // 3 == i]
    y = torch.as_tensor(corpus.y_train % 3, device=device)
    history = []
    for epoch in range(1, EPOCHS[i] + 1):
        start = perf_counter()
        model.train()
        order = rng.permutation(lang_rows)
        total = torch.zeros((), device=device)
        for start_row in range(0, len(order), BATCH):
            batch = order[start_row : start_row + BATCH]
            tokens = tokens_for(tokenizer, [corpus.train[k] for k in batch], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                first, second = model(**tokens).logits, model(**tokens).logits
                loss = training_loss(first, second, y[batch], weight)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        row = dict(epoch=epoch, loss=float(total / len(lang_rows)), seconds=perf_counter() - start)
        if not np.isfinite(row["loss"]):
            raise ValueError(f"Non-finite training loss for {LANGS[i]}")
        history.append(row)
        print(LANGS[i], row, flush=True)
    return model, tokenizer, history


def train(root, fold, variant):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus, rows, hold, texts = fold_setup(fold)
    out = root / f"dropout-{variant}-fold{fold}"
    out.mkdir(parents=True, exist_ok=False)
    router, tokenizer = model_and_tokenizer("router", device)
    columns = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, columns].argmax(1) for name, part in texts.items()}
    del router
    probabilities = {name: np.zeros((len(part), 9)) for name, part in texts.items()}
    records = {}
    for i, lang in enumerate(LANGS):
        model, tokenizer, records[lang] = fit_one(corpus, rows, i, device, LOSS_WEIGHT[variant])
        for name, part in texts.items():
            indices = np.flatnonzero(routes[name] == i)
            if len(indices):
                raw = logits(model, tokenizer, [part[j] for j in indices], device)[:, :3]
                probabilities[name][indices, 3*i : 3*i+3] = softmax(raw)
        del model
    archive = out / "dev.npz"
    np.savez_compressed(archive, **probabilities, hold_rows=hold)
    write_json(out / "run.json", dict(
        fold=fold, variant=variant, weight=LOSS_WEIGHT[variant], seed=SEED, records=records,
        rows_sha256=key(",".join(map(str, rows))), train_sha256=corpus.audit["train_sha256"], row_orders=row_order(texts),
        probabilities_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def read_run(root, variant, fold, corpus, train_rows, hold, texts):
    directory = root / f"dropout-{variant}-fold{fold}"
    path = directory / "dev.npz"
    meta = read_json(directory / "run.json")
    if ((meta["fold"], meta["variant"], meta["weight"], meta["seed"]) != (fold, variant, LOSS_WEIGHT[variant], SEED)
            or meta["train_sha256"] != corpus.audit["train_sha256"] or meta["row_orders"] != row_order(texts)
            or meta["rows_sha256"] != key(",".join(map(str, train_rows)))
            or meta["implementation_sha256"] != file_hash(Path(__file__)) or meta["probabilities_sha256"] != file_hash(path)):
        raise ValueError(f"Manifest mismatch in {directory}")
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["hold_rows"], hold):
            raise ValueError("Holdout changed")
        result = {name: archive[name] for name in texts}
    for part, p in result.items():
        if (p.shape != (len(texts[part]), 9) or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)):
            raise ValueError(f"Invalid probability scores in {directory}")
    return result


def compare(root, fold):
    corpus, train_rows, hold, texts = fold_setup(fold)
    control = load_predictions(root / f"fold{fold}-control", "control", fold, train_rows, hold, corpus, texts)
    alternatives = {name: read_run(root, name, fold, corpus, train_rows, hold, texts) for name in LOSS_WEIGHT}
    for raw in alternatives.values():
        matched_routes(control, raw)
    train_texts = [corpus.train[i] for i in train_rows]
    lexical_model = fit(train_texts, corpus.y_train[train_rows])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], train_texts + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    fused = {name: np.vstack([mix(p[part], lexical[part]) for part in ("fit", "select", "hold")])
             for name, p in {"original": control, **alternatives}.items()}
    valid = np.flatnonzero(~ignored_hold)
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    predictions, offsets = calibrate(fused, y, np.flatnonzero(~ignored_dev), len(dev) + valid)
    gold = corpus.y_train[hold[valid]]
    first = describe(gold, {"control": predictions["original"], "regional": predictions["rdrop"]})
    second = describe(gold, {"control": predictions["two-pass"], "regional": predictions["rdrop"]})
    result = dict(fold=fold, offsets=offsets, versus_one_pass=first, versus_two_pass=second,
                  implementation_sha256=file_hash(Path(__file__)))
    write_json(root / f"dropout-comparison-fold{fold}.json", result)
    print({"fold": fold, "to_one_pass": first["improvement"], "to_two_pass": second["improvement"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--variant", choices=LOSS_WEIGHT)
    args = parser.parse_args()
    if args.stage == "train":
        if args.variant is None:
            parser.error("Training requires a variant")
        train(args.root, args.fold, args.variant)
    else:
        compare(args.root, args.fold)


if __name__ == "__main__":
    main()
