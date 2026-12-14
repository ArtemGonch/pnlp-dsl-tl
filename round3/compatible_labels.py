"""Train dialect experts to predict sets of compatible national labels."""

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
from round3.prior_adjusted import fold_setup
from round3.region_evidence import BATCH, EPOCHS, SEED, expert


def compatibility_loss(logits, labels):
    z = logits[:, :3].float()
    targets = torch.stack((labels != 2, labels != 1), dim=1).to(z.dtype)
    binary = torch.stack((torch.logaddexp(z[:, 0], z[:, 1]) - z[:, 2],
                          torch.logaddexp(z[:, 0], z[:, 2]) - z[:, 1]), dim=1)
    return F.binary_cross_entropy_with_logits(binary, targets)


def fit_language(corpus, train, i, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model, tokenizer = expert(LANGS[i], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=1e-6)
    rows = train[corpus.y_train[train] // 3 == i]
    labels = torch.as_tensor(corpus.y_train % 3, device=device)
    history = []
    for epoch in range(1, EPOCHS[i] + 1):
        start = perf_counter()
        model.train()
        order = rng.permutation(rows)
        total = torch.zeros((), device=device)
        for start_row in range(0, len(order), BATCH):
            batch = order[start_row : start_row + BATCH]
            tokens = tokens_for(tokenizer, [corpus.train[k] for k in batch], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = compatibility_loss(model(**tokens).logits, labels[batch])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        row = dict(epoch=epoch, loss=float(total / len(rows)), seconds=perf_counter() - start)
        if not np.isfinite(row["loss"]):
            raise ValueError(f"Non-finite training loss for {LANGS[i]}")
        history.append(row)
        print(LANGS[i], row, flush=True)
    return model, tokenizer, history


def train(root, fold):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    device = "cuda:0"
    corpus, rows, hold, texts = fold_setup(fold)
    out = root / f"compatible-fold{fold}"
    out.mkdir(parents=True, exist_ok=False)
    router, tokenizer = model_and_tokenizer("router", device)
    columns = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, columns].argmax(1) for name, part in texts.items()}
    del router
    probabilities = {name: np.zeros((len(part), 9)) for name, part in texts.items()}
    records = {}
    for i, lang in enumerate(LANGS):
        model, tokenizer, records[lang] = fit_language(corpus, rows, i, device)
        for name, part in texts.items():
            indices = np.flatnonzero(routes[name] == i)
            if len(indices):
                raw = logits(model, tokenizer, [part[j] for j in indices], device)[:, :3]
                probabilities[name][indices, 3*i : 3*i + 3] = softmax(raw)
        del model
    archive = out / "dev.npz"
    np.savez_compressed(archive, **probabilities, hold_rows=hold)
    write_json(out / "run.json", dict(
        fold=fold, seed=SEED, records=records, train_sha256=corpus.audit["train_sha256"],
        rows_sha256=key(",".join(map(str, rows))), row_orders={name: key("\n".join(map(key, part))) for name, part in texts.items()},
        probabilities_sha256=file_hash(archive), implementation_sha256=file_hash(Path(__file__)),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def compare(root, fold):
    corpus, train_rows, hold, texts = fold_setup(fold)
    control = load_predictions(root / f"fold{fold}-control", "control", fold, train_rows, hold, corpus, texts)
    out = root / f"compatible-fold{fold}"
    archive_path = out / "dev.npz"
    meta = read_json(out / "run.json")
    if ((meta["fold"], meta["seed"]) != (fold, SEED)
            or meta["train_sha256"] != corpus.audit["train_sha256"]
            or meta["rows_sha256"] != key(",".join(map(str, train_rows)))
            or meta["row_orders"] != {name: key("\n".join(map(key, part))) for name, part in texts.items()}
            or meta["implementation_sha256"] != file_hash(Path(__file__))
            or meta["probabilities_sha256"] != file_hash(archive_path)):
        raise ValueError("Training or prediction data differs from its manifest")
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["hold_rows"], hold):
            raise ValueError("Holdout changed")
        compatible = {name: archive[name] for name in texts}
    for name in texts:
        p = compatible[name]
        if (p.shape != control[name].shape or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)
                or not np.array_equal(p.argmax(1) // 3, control[name].argmax(1) // 3)):
            raise ValueError("Invalid candidate predictions or different routing")
    train_texts = [corpus.train[j] for j in train_rows]
    lexical_model = fit(train_texts, corpus.y_train[train_rows])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, calibration_excluded = audit_pairs(dev, corpus.train)
    _, hold_excluded = audit_pairs(texts["hold"], train_texts + dev)
    raw = {name: np.vstack([mix(p[part], lexical[part]) for part in ("fit", "select", "hold")])
           for name, p in (("control", control), ("regional", compatible))}
    valid = np.flatnonzero(~hold_excluded)
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    predictions, offsets = calibrate(raw, y, np.flatnonzero(~calibration_excluded), len(dev) + valid)
    result = describe(corpus.y_train[hold[valid]], predictions)
    result.update(fold=fold, offsets=offsets, effect="Compatibility BCE directly on three-class probability marginals")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    args = parser.parse_args()
    if args.stage == "train":
        train(args.root, args.fold)
    else:
        result = compare(args.root, args.fold)
        write_json(args.root / f"compatible-fold{args.fold}.json", result)
        print({"improvement": result["improvement"], "ci95": result["paired_ci95"]}, flush=True)


if __name__ == "__main__":
    main()
