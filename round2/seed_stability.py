"""Retrain the fixed expert recipe with two new seeds and compare on dev."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from data import LANGS, ROOT, file_hash, key, load
from experiment import read_json, verify_hashes, write_json
from round2.ablation import EXPERTS_ONLY, EXPERTS_WITH_LEXICAL, compare, decode_label_vector, encode_label_vector
from round2.dev import apply_recipe, fit_recipe, subset, text_features
from round2.evaluation import LOCKED, RELEASE


SEEDS = (41, 83)
EPOCHS = {"EN": 8, "ES": 4, "PT": 3}
OUTPUT = ROOT / "work" / "round2" / "seed-stability"
DEV_LEXICAL = ROOT / "work" / "round2" / "dev-lexical-certainty.npz"


def train_expert(corpus, lang, seed, device):
    import torch
    from torch.nn import functional as F

    from experts import model_and_tokenizer
    from neural import tokens_for

    torch.manual_seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, tokenizer = model_and_tokenizer(lang, device, classification=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=1e-6)
    train_rows = np.flatnonzero(corpus.y_train // 3 == LANGS.index(lang))
    for epoch in range(1, EPOCHS[lang] + 1):
        start = perf_counter()
        model.train()
        permutation = rng.permutation(train_rows)
        for offset in range(0, len(permutation), 8):
            batch = permutation[offset:offset + 8]
            inputs = tokens_for(tokenizer, [corpus.train[index] for index in batch], device)
            labels = torch.tensor(corpus.y_train[batch] % 3, device=device)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(**inputs).logits, labels).backward()
            optimizer.step()
        print(f"seed {seed}, {lang}, epoch {epoch}/{EPOCHS[lang]}, {perf_counter() - start:.1f} s", flush=True)
    return model, tokenizer


def expert_probabilities(corpus, texts, routed, seed, device, cache_key):
    import torch

    from experts import logits, softmax

    probabilities = np.zeros((len(texts), 9))
    for lang_index, lang in enumerate(LANGS):
        rows = np.flatnonzero(routed == lang_index)
        cache = OUTPUT / f"{cache_key}-{seed}-{lang}.npy"
        if cache.exists():
            local = np.load(cache, allow_pickle=False)
        else:
            model, tokenizer = train_expert(corpus, lang, seed, device)
            local = softmax(logits(model, tokenizer, [texts[index] for index in rows], device))
            tmp = cache.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, local, allow_pickle=False)
            tmp.replace(cache)
            del model
            if device == "mps":
                torch.mps.empty_cache()
        if local.shape != (len(rows), 3) or not np.allclose(local.sum(axis=1), 1):
            raise ValueError(f"Invalid cached probabilities for {lang}")
        probabilities[rows, 3 * lang_index:3 * lang_index + 3] = local
    return probabilities


def dev_comparison(corpus, texts, y, raw, recipes):
    features = text_features(texts)
    groups = [key(text) for text in texts]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=34)

    def predict(train, held):
        fitted = [fit_recipe(recipe, subset(raw, train), features[train], y[train]) for recipe in recipes]
        return [apply_recipe(recipe, subset(raw, held), features[held]).argmax(axis=1) for recipe in fitted]

    out_of_fold = np.empty((2, len(y)), dtype=int)
    for train, held in splitter.split(texts, y, groups):
        out_of_fold[:, held] = predict(train, held)
    cutoff = len(corpus.fit)
    select = predict(np.arange(cutoff), np.arange(cutoff, len(y)))
    return {
        "pooled": compare(y, out_of_fold, seed=2026),
        "holdout": compare(y[cutoff:], select, seed=2026),
        "oof_predictions": [encode_label_vector(pred) for pred in out_of_fold],
        "select_predictions": [encode_label_vector(pred) for pred in select],
    }


def reproduce(corpus, y):
    order = [corpus.audit[f"{part}_sha256"] for part in ("fit", "select")]
    for seed in SEEDS:
        metrics = read_json(RELEASE / f"seed-{seed}-mps.json")
        if (metrics["seed"] != seed or metrics["device"] != "mps" or metrics["epochs"] != EPOCHS
                or metrics["dev_order_sha256"] != order or metrics["archive_test_scored"]
                or metrics["train_sha256"] != corpus.audit["train_sha256"]):
            raise ValueError(f"Unexpected experiment metadata for seed {seed}")
        for key_name, label_set, vectors in (
            ("pooled", y, metrics["oof_predictions"]),
            ("holdout", corpus._selection_labels, metrics["select_predictions"]),
        ):
            predictions = np.asarray([decode_label_vector(vector) for vector in vectors])
            if predictions.shape != (2, len(label_set)) or not np.isin(predictions, np.arange(9)).all():
                raise ValueError(f"Invalid seed {seed} {key_name} predictions")
            if compare(label_set, predictions, seed=2026) != metrics[key_name]:
                raise ValueError(f"Seed {seed} {key_name} metrics differ")
        print(seed, metrics["pooled"], metrics["holdout"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--reproduce", action="store_true", help="Recalculate metrics from saved dev predictions")
    args = parser.parse_args()
    corpus = load(unlock_selection=True)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    if args.reproduce:
        reproduce(corpus, y)
        return

    import torch

    from experts import logits, model_and_tokenizer, router_indices

    torch.set_num_threads(4)
    texts = corpus.fit + corpus.select
    locked = read_json(LOCKED)
    inputs = {path: sha for path, sha in locked["hashes"].items()
              if path.startswith(("work/router/", "work/EN/", "work/ES/", "work/PT/"))}
    lexical_path = str(DEV_LEXICAL.relative_to(ROOT))
    inputs[lexical_path] = locked["hashes"][lexical_path]
    verify_hashes(inputs)
    with np.load(DEV_LEXICAL, allow_pickle=False) as archive:
        lexical = np.vstack([archive[f"p_{part}"] for part in ("fit", "select")])
    dev = read_json(RELEASE / "development.json")
    recipes = [dev["recipes"][name] for name in (EXPERTS_ONLY, EXPERTS_WITH_LEXICAL)]
    router, tokenizer = model_and_tokenizer("router", args.device)
    routed = logits(router, tokenizer, texts, args.device)[:, router_indices(router)].argmax(axis=1)
    del router
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache_inputs = {
        "sha256": inputs,
        "script_sha256": file_hash(Path(__file__)),
        "device": args.device,
        "train_sha256": corpus.audit["train_sha256"],
        "dev_order_sha256": [corpus.audit[f"{part}_sha256"] for part in ("fit", "select")],
        "route_sha256": key(encode_label_vector(routed)),
        "seeds": SEEDS,
        "epochs": EPOCHS,
    }
    cache_key = key(json.dumps(cache_inputs, sort_keys=True))
    write_json(OUTPUT / f"{cache_key}.json", cache_inputs)
    for seed in SEEDS:
        expert = expert_probabilities(corpus, texts, routed, seed, args.device, cache_key)
        raw = {"expert-resume": expert, "lexical-certainty": lexical}
        result = dev_comparison(corpus, texts, y, raw, recipes)
        result.update(seed=seed, device=args.device, epochs=EPOCHS, archive_test_scored=False,
                      train_sha256=corpus.audit["train_sha256"],
                      dev_order_sha256=[corpus.audit[f"{part}_sha256"] for part in ("fit", "select")])
        write_json(OUTPUT / f"seed-{seed}-{args.device}.json", result)
        print(seed, result["pooled"], result["holdout"], flush=True)


if __name__ == "__main__":
    main()
