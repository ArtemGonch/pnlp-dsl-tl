"""Test a public Portuguese expert on the choice between national labels."""

import argparse
from pathlib import Path
import unicodedata

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import read_json, write_json
from experts import logits, softmax
from round2.dev import general_shift
from round2.lexical import fit, predict
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate
from round3.prior_adjusted import fold_setup

REVISION = "3485959d09b58b07f6aa7d36327e6cffbffe54b1"
CHECKPOINT_HASH = "04e142c14ca7d900e9b960a6dec059b75dfdd6233507056bfd7f3e89b2037381"
LABEL_ORDER = ("PT-PT", "PT-BR")
WEIGHT = 0.50
MIN_GAIN = 0.003


def clean(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", errors="ignore").decode("ascii")
    return " ".join(text.split())


def load_model(snapshot, device):
    if (snapshot / "revision").read_text().strip() != REVISION:
        raise ValueError("Wrong PtVId revision")
    hashes = {}
    for line in (snapshot / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if Path(name).name != name or file_hash(snapshot / name) != digest:
            raise ValueError(f"Snapshot differs: {name}")
        hashes[name] = digest
    if hashes.get("model.safetensors") != CHECKPOINT_HASH:
        raise ValueError("PtVId weights differ from their public SHA-256")
    model = AutoModelForSequenceClassification.from_pretrained(snapshot, local_files_only=True)
    if tuple(model.config.id2label[i] for i in range(2)) != LABEL_ORDER or model.config.vocab_size != 29794:
        raise ValueError("Unexpected PtVId classifier label order or vocabulary")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if len(tokenizer) != 29794:
        raise ValueError("Unexpected number of PtVId tokens")
    return model.to(device), tokenizer, hashes


def blend_region(base, binary):
    if (binary.shape != (len(base), 2) or (binary < 0).any() or not np.isfinite(binary).all()
            or not np.allclose(binary.sum(1), 1, atol=2e-6, rtol=0)):
        raise ValueError("Invalid PtVId binary scores")
    merged = base.copy()
    national = base[:, 7:9]
    mass = national.sum(1, keepdims=True)
    merged[:, 7:9] = (1 - WEIGHT) * national + WEIGHT * mass * binary
    return merged


def gather(root, snapshot, device):
    corpus = load()
    texts = corpus.train + corpus.fit + corpus.select
    model, tokenizer, hashes = load_model(snapshot, device)
    # The published head's order is reversed relative to the project.
    binary = softmax(logits(model, tokenizer, [clean(text) for text in texts], device))[:, [1, 0]]
    path = root / "ptvid-train-dev.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, binary=binary)
    write_json(root / "ptvid-train-dev.json", dict(
        rows=len(texts), order_sha256=key("\n".join(map(key, texts))), predictions_sha256=file_hash(path),
        snapshot=hashes, revision=REVISION, implementation_sha256=file_hash(Path(__file__)),
        source="PtBrVId external training, overlap audit pending", torch=torch.__version__,
        gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
    ))


def read_binary(root, corpus, hold):
    path = root / "ptvid-train-dev.npz"
    meta = read_json(root / "ptvid-train-dev.json")
    texts = corpus.train + corpus.fit + corpus.select
    if (meta["rows"] != len(texts) or meta["order_sha256"] != key("\n".join(map(key, texts)))
            or meta["predictions_sha256"] != file_hash(path) or meta["revision"] != REVISION
            or meta["implementation_sha256"] != file_hash(Path(__file__))):
        raise ValueError("PtVId prediction manifest changed")
    with np.load(path, allow_pickle=False) as archive:
        binary = archive["binary"]
    n, m = len(corpus.train), len(corpus.fit)
    return {"fit": binary[n:n+m], "select": binary[n+m:], "hold": binary[hold]}


def evaluate(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    incumbent = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    binary = read_binary(root, corpus, hold)
    improved = {name: blend_region(part, binary[name]) for name, part in incumbent.items()}
    training = [corpus.train[i] for i in train]
    lexical_model = fit(training, corpus.y_train[train])
    lexical = {name: predict(lexical_model, part) for name, part in texts.items()}
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], training + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    raw = {name: np.vstack([mix(p[part], lexical[part]) for part in texts])
           for name, p in (("control", incumbent), ("regional", improved))}
    valid = np.flatnonzero(~ignored_hold)
    y_hold = corpus.y_train[hold[valid]]
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    held = len(dev) + valid
    estimates, offsets = calibrate(raw, y, np.flatnonzero(~ignored_dev), held)
    offsets["regional"][:2] = offsets["control"][:2]
    estimates["regional"] = general_shift(raw["regional"][held], offsets["regional"]).argmax(1)
    unchanged = incumbent["hold"][valid].argmax(1) // 3 != 2
    if not np.array_equal(estimates["control"][unchanged], estimates["regional"][unchanged]):
        raise ValueError("A Portuguese-only replacement changed another language's predictions")
    result = describe(y_hold, estimates)
    result.update(fold=fold, offsets=offsets, promising=result["improvement"] >= MIN_GAIN,
                  external_overlap_audit_completed=False, implementation_sha256=file_hash(Path(__file__)))
    write_json(root / f"ptvid-pilot-fold{fold}.json", result)
    print({"fold": fold, "gain": result["improvement"], "promising": result["promising"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fold", type=int, default=3, choices=range(5))
    args = parser.parse_args()
    if args.stage == "predict":
        if args.snapshot is None:
            parser.error("Prediction requires a pinned snapshot")
        torch.set_num_threads(2)
        gather(args.root, args.snapshot, args.device)
    else:
        evaluate(args.root, args.fold)


if __name__ == "__main__":
    main()
