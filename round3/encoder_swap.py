"""Compare a new English encoder and a shared large multilingual one."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from neural import tokens_for
from round2.dev import general_shift
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, mix_new
from round3.confirm_compatible import row_order
from round3.prior_adjusted import fold_setup
from round3.region_evidence import SEED

CONFIG = {
    "roberta-en": dict(snapshot="roberta-base", revision="e2da8e2f811d1448a5b465c236feacd80ffbac7b",
                       labels=3, epochs=8, batch=8, lr=1e-6, head_lr=1e-6, decay=1e-6, weight=0.5),
    "xlmr-large": dict(snapshot="xlm-roberta-large", revision="c23d21b0620b635a76227c604d44e43a9f0ee389",
                       labels=9, epochs=3, batch=32, lr=1e-5, head_lr=1e-4, decay=0.01, weight=0.3),
}


def open_encoder(path, parameters, device):
    path = path / parameters["snapshot"]
    if (path / "revision").read_text().strip() != parameters["revision"]:
        raise ValueError(f"Snapshot revision mismatch in {path}")
    checksums = {}
    for line in (path / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if Path(name).name != name or file_hash(path / name) != digest:
            raise ValueError(f"Snapshot differs: {name}")
        checksums[name] = digest
    if not {"config.json", "model.safetensors", "tokenizer.json"} <= checksums.keys():
        raise ValueError(f"Snapshot manifest is incomplete in {path}")
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, num_labels=parameters["labels"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model.to(device), tokenizer, checksums


def fit_model(model, tokenizer, corpus, indices, parameters, device):
    head = list(model.classifier.parameters())
    head_ids = {id(p) for p in head}
    encoder_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": parameters["lr"]},
        {"params": head, "lr": parameters["head_lr"]},
    ], weight_decay=parameters["decay"])
    batch = parameters["batch"]
    steps = parameters["epochs"] * ((len(indices) + batch - 1) // batch)
    scheduler = None
    if parameters["labels"] == 9:
        scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.08), steps)
    labels = torch.as_tensor(corpus.y_train, device=device)
    rng = np.random.default_rng(SEED)
    history = []
    for epoch in range(1, parameters["epochs"] + 1):
        started = perf_counter()
        model.train()
        order = rng.permutation(indices)
        total = torch.zeros((), device=device)
        for step, start in enumerate(range(0, len(order), batch), 1):
            rows = order[start : start+batch]
            tokens = tokens_for(tokenizer, [corpus.train[i] for i in rows], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values = model(**tokens).logits.float()
                if parameters["labels"] == 9:
                    local = 3 * (labels[rows] // 3)[:, None] + torch.arange(3, device=device)[None, :]
                    values = values.gather(1, local)
                loss = F.cross_entropy(values, labels[rows] % 3)
            loss.backward()
            if scheduler is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total += loss.detach() * len(rows)
            if step == 50:
                print(f"epoch {epoch}, step 50, seconds {perf_counter() - started:.1f}", flush=True)
        row = dict(epoch=epoch, loss=float(total / len(indices)), seconds=perf_counter() - started)
        if not np.isfinite(row["loss"]):
            raise ValueError("Training loss became non-finite")
        history.append(row)
        print(row, flush=True)
    return history


def train(root, fold, variant, snapshots):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = "cuda:0"
    corpus, rows, hold, texts = fold_setup(fold)
    parameters = CONFIG[variant]
    out = root / f"swap-{variant}-fold{fold}"
    out.mkdir(parents=True, exist_ok=False)
    router, tokenizer = model_and_tokenizer("router", device)
    columns = router_indices(router)
    routes = {name: logits(router, tokenizer, part, device)[:, columns].argmax(1) for name, part in texts.items()}
    del router
    torch.manual_seed(SEED)
    model, tokenizer, snapshots_checked = open_encoder(snapshots, parameters, device)
    training_rows = rows if parameters["labels"] == 9 else rows[corpus.y_train[rows] // 3 == 0]
    history = fit_model(model, tokenizer, corpus, training_rows, parameters, device)
    scores = {}
    for name, part in texts.items():
        probabilities = np.zeros((len(part), 9))
        for i in range(3 if parameters["labels"] == 9 else 1):
            indices = np.flatnonzero(routes[name] == i)
            if len(indices):
                raw = logits(model, tokenizer, [part[j] for j in indices], device)
                conditional = raw[:, 3*i : 3*i+3] if parameters["labels"] == 9 else raw
                probabilities[indices, 3*i : 3*i+3] = softmax(conditional)
        scores[name] = probabilities
    path = out / "dev.npz"
    np.savez_compressed(path, hold_rows=hold, **scores)
    write_json(out / "run.json", dict(
        fold=fold, variant=variant, parameters=parameters, seed=SEED, history=history,
        rows_sha256=key(",".join(map(str, training_rows))), train_sha256=corpus.audit["train_sha256"],
        row_orders=row_order(texts), snapshots=snapshots_checked, probabilities_sha256=file_hash(path),
        implementation_sha256=file_hash(Path(__file__)), torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
    ))


def read_run(root, variant, fold, corpus, train_rows, hold, texts):
    path = root / f"swap-{variant}-fold{fold}"
    archive_path = path / "dev.npz"
    meta = read_json(path / "run.json")
    parameters = CONFIG[variant]
    expected = train_rows if parameters["labels"] == 9 else train_rows[corpus.y_train[train_rows] // 3 == 0]
    if ((meta["fold"], meta["variant"], meta["seed"], meta["parameters"]) != (fold, variant, SEED, parameters)
            or meta["train_sha256"] != corpus.audit["train_sha256"] or meta["row_orders"] != row_order(texts)
            or meta["rows_sha256"] != key(",".join(map(str, expected)))
            or meta["implementation_sha256"] != file_hash(Path(__file__)) or meta["probabilities_sha256"] != file_hash(archive_path)):
        raise ValueError(f"Manifest mismatch in {path}")
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["hold_rows"], hold):
            raise ValueError("Holdout changed")
        return {name: archive[name] for name in texts}


def compare(root, fold, variant):
    corpus, train_rows, hold, texts = fold_setup(fold)
    old = load_predictions(root / f"fold{fold}-control", "control", fold, train_rows, hold, corpus, texts)
    values = read_run(root, variant, fold, corpus, train_rows, hold, texts)
    parameters = CONFIG[variant]
    swapped = {}
    for part, p in values.items():
        base = old[part]
        if p.shape != base.shape or (p < 0).any() or not np.isfinite(p).all():
            raise ValueError(f"Invalid candidate probability scores for {part}")
        if parameters["labels"] == 3:
            en = base.argmax(1) // 3 == 0
            if not np.allclose(p.sum(1), en, atol=2e-6, rtol=0):
                raise ValueError("The new English expert did not use the same routes")
            combined = base.copy()
            weight = parameters["weight"]
            combined[en] = (1 - weight) * base[en] + weight * p[en]
        else:
            if not np.array_equal(p.argmax(1) // 3, base.argmax(1) // 3) or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0):
                raise ValueError("The multilingual encoder did not use the same routes")
            combined = mix_new(base, p)
        swapped[part] = combined
    train_texts = [corpus.train[i] for i in train_rows]
    lexical_model = fit(train_texts, corpus.y_train[train_rows])
    lex = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], train_texts + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    raw = {name: np.vstack([mix(p[part], lex[part]) for part in ("fit", "select", "hold")])
           for name, p in (("control", old), ("regional", swapped))}
    valid = np.flatnonzero(~ignored_hold)
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    held = len(dev) + valid
    estimates, offsets = calibrate(raw, y, np.flatnonzero(~ignored_dev), held)
    if parameters["labels"] == 3:
        offsets["regional"][1:] = offsets["control"][1:]
        estimates["regional"] = general_shift(raw["regional"][held], offsets["regional"]).argmax(1)
        elsewhere = old["hold"][valid].argmax(1) // 3 != 0
        if not np.array_equal(estimates["regional"][elsewhere], estimates["control"][elsewhere]):
            raise ValueError("An English-only replacement changed another language's predictions")
    result = describe(corpus.y_train[hold[valid]], estimates)
    result.update(fold=fold, variant=variant, offsets=offsets, minimum_gain=0.003,
                  implementation_sha256=file_hash(Path(__file__)))
    write_json(root / f"swap-{variant}-fold{fold}.json", result)
    print({"fold": fold, "variant": variant, "gain": result["improvement"], "ci95": result["paired_ci95"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--variant", choices=CONFIG, required=True)
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    if args.stage == "train":
        if args.snapshots is None:
            parser.error("Training requires the snapshot directory")
        train(args.root, args.fold, args.variant, args.snapshots)
    else:
        compare(args.root, args.fold, args.variant)


if __name__ == "__main__":
    main()
