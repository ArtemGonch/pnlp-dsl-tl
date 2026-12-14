"""Train matched dialect experts with and without auxiliary regional supervision."""

import argparse
from pathlib import Path
import re
import shutil
from time import perf_counter
import unicodedata

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import LANGS, ROOT, file_hash, key, load
from experiment import write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from neural import tokens_for
from snapshots import ENCODERS

EPOCHS = (8, 4, 3)
SEED = 17
FOLD_SEED = 20261214
BATCH = 8
AUXILIARY_WEIGHT = {"control": 0.0, "regional": 0.3}
REGION_TARGETS = ((0.5, 0.5), (1.0, 0.0), (0.0, 1.0))


def normalized_group(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def held_out_groups(corpus, fold):
    rows = np.arange(len(corpus.train))
    if fold is None:
        return rows, np.empty(0, dtype=int)
    groups = [normalized_group(text) for text in corpus.train]
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=FOLD_SEED)
    train, hold = list(splits.split(rows, corpus.y_train, groups))[fold]
    if {groups[i] for i in train} & {groups[i] for i in hold}:
        raise ValueError("Training and holdout share a normalized text")
    return train, hold


def loss_for(logits, labels, weight):
    logits = logits.float()
    loss = F.cross_entropy(logits[:, :3], labels)
    if weight:
        targets = logits.new_tensor(REGION_TARGETS)[labels]
        loss += weight * F.binary_cross_entropy_with_logits(logits[:, 3:], targets)
    return loss


def expert(language, device):
    snapshot = ROOT / "work" / language
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot, local_files_only=True, num_labels=5
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    return model.to(device), tokenizer


def train_expert(corpus, lang_index, train_rows, device, weight):
    language = LANGS[lang_index]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model, tokenizer = expert(language, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=1e-6)
    language_rows = train_rows[corpus.y_train[train_rows] // 3 == lang_index]
    labels = torch.as_tensor(corpus.y_train % 3, device=device)
    history = []
    for epoch in range(1, EPOCHS[lang_index] + 1):
        start = perf_counter()
        model.train()
        order = rng.permutation(language_rows)
        total = torch.zeros((), device=device)
        for start_row in range(0, len(order), BATCH):
            rows = order[start_row : start_row + BATCH]
            tokens = tokens_for(tokenizer, [corpus.train[i] for i in rows], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = loss_for(model(**tokens).logits, labels[rows], weight)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(rows)
        mean = float(total / len(order))
        if not np.isfinite(mean):
            raise ValueError(f"Non-finite training loss for {language} at epoch {epoch}")
        row = dict(epoch=epoch, loss=mean, seconds=perf_counter() - start)
        history.append(row)
        print(language, row, flush=True)
    return model, tokenizer, history


def train(args):
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device per run")
    device = "cuda:0"
    corpus = load()
    train_rows, hold_rows = held_out_groups(corpus, args.fold)
    if args.save_weights and args.fold is not None:
        raise ValueError("Only the full training run can retain checkpoints")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.save_weights and shutil.disk_usage(args.out).free < 4 * 1024**3:
        raise RuntimeError("Need 4 GiB to retain three final expert checkpoints")
    texts = {"fit": corpus.fit, "select": corpus.select}
    if len(hold_rows):
        texts["hold"] = [corpus.train[i] for i in hold_rows]
    router, tokenizer = model_and_tokenizer("router", device)
    indices = router_indices(router)
    routes = {name: logits(router, tokenizer, values, device)[:, indices].argmax(1)
              for name, values in texts.items()}
    del router
    probabilities = {name: np.zeros((len(values), 9)) for name, values in texts.items()}
    records = {}
    for i, language in enumerate(LANGS):
        model, tokenizer, history = train_expert(corpus, i, train_rows, device, AUXILIARY_WEIGHT[args.variant])
        record = {"snapshot": ENCODERS[language][:2], "epochs": history}
        if args.save_weights:
            path = args.out / f"{language}.pt"
            staging = path.with_suffix(".tmp")
            torch.save({name: tensor.cpu() for name, tensor in model.state_dict().items()}, staging)
            staging.replace(path)
            record["checkpoint_sha256"] = file_hash(path)
        for part, values in texts.items():
            rows = np.flatnonzero(routes[part] == i)
            if len(rows):
                raw = logits(model, tokenizer, [values[j] for j in rows], device)
                probabilities[part][rows, 3*i : 3*i + 3] = softmax(raw[:, :3])
        records[language] = record
        del model
    output = args.out / "dev.npz"
    np.savez_compressed(output, **probabilities, hold_rows=hold_rows)
    write_json(args.out / "run.json", dict(
        variant=args.variant, fold=args.fold, data=corpus.audit["pinned_revision"],
        train_rows_sha256=key(",".join(map(str, train_rows))), train_sha256=corpus.audit["train_sha256"],
        row_sha256={part: key("\n".join(map(key, values))) for part, values in texts.items()},
        probabilities_sha256=file_hash(output), implementation_sha256=file_hash(Path(__file__)),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
        seed=SEED, fold_seed=FOLD_SEED, batch=BATCH, auxiliary_weight=AUXILIARY_WEIGHT[args.variant],
        records=records,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=AUXILIARY_WEIGHT)
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-weights", action="store_true")
    train(parser.parse_args())
