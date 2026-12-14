"""Read the pinned corpus. Scoring labels live behind the evaluator."""
import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import subprocess
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

PIN = "44a083029be0c2fa7f304323908e808215c8eee1"
GOLD_PIN = "8c5831cfd45277979533d98b445cf9f831f38cd1"
LANGS = ("EN", "ES", "PT")
LABELS = ("EN", "EN-GB", "EN-US", "ES", "ES-AR", "ES-ES", "PT", "PT-BR", "PT-PT")
COMMON = (0, 3, 6)
REGIONAL = (1, 2, 4, 5, 7, 8)
ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "work" / "upstream"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(path, rev=PIN, repo=CORPUS):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{rev}:DSL-TL-Corpus/{path}"]
    )


def parse_tsv(raw):
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), delimiter="\t"))


def key(text):
    return digest(text.encode("utf-8"))


@dataclass
class Corpus:
    train: list[str]
    y_train: np.ndarray
    fit: list[str]
    y_fit: np.ndarray
    select: list[str]
    _selection_labels: np.ndarray | None
    test: list[str]
    audit: dict


def load(*, unlock_selection=False):
    train_rows, dev_rows = (
        [row for lang in LANGS for row in parse_tsv(source(f"{lang}-DSL-TL/{lang}_{split}.tsv"))]
        for split in ("train", "dev")
    )
    test_rows = parse_tsv(source("Test-DSL-TL/DSL-TL-test.tsv"))
    if (len(train_rows), len(dev_rows), len(test_rows)) != (9031, 2579, 1290):
        raise ValueError("Unexpected corpus size")
    test = [text for (text,) in test_rows]
    test_set = set(test)
    dev_rows = [row for row in dev_rows if row[1] not in test_set]
    dev_set = {row[1] for row in dev_rows}
    train_test_overlap = sum(row[1] in test_set for row in train_rows)
    excluded = test_set | dev_set
    train_rows = [row for row in train_rows if row[1] not in excluded]
    train = [text for _, text, _ in train_rows]
    train_y = np.array([LABELS.index(label.upper()) for _, _, label in train_rows])
    dev = np.array([text for _, text, _ in dev_rows])
    dev_y = np.array([LABELS.index(label.upper()) for _, _, label in dev_rows])
    fit, select = next(StratifiedGroupKFold(2, shuffle=True, random_state=2026).split(
        dev, dev_y, [key(text) for text in dev]
    ))
    if set(dev[fit]) & set(dev[select]):
        raise ValueError("Duplicate dev rows cross the split")
    audit = dict(pinned_revision=PIN, train_raw=9031, dev_raw=2579,
                 train_removed=9031-len(train_rows), train_test_overlap=train_test_overlap, dev_removed=2579-len(dev_rows),
                 train=len(train), fit=len(fit), select=len(select), test=len(test),
                 train_distribution=np.bincount(train_y, minlength=9).tolist(),
                 train_sha256=key("\n".join(f"{key(t)}:{y}" for t,y in zip(train,train_y,strict=True))),
                 fit_distribution=np.bincount(dev_y[fit], minlength=9).tolist(),
                 fit_sha256=key("\n".join(map(key, dev[fit]))),
                 select_sha256=key("\n".join(map(key, dev[select]))),
                 test_sha256=key("\n".join(map(key, test))))
    return Corpus(train, train_y, dev[fit].tolist(), dev_y[fit], dev[select].tolist(),
                  dev_y[select] if unlock_selection else None, test, audit)
