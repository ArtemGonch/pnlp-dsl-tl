"""Audit surface overlap on the sealed DSL-TL release.

Run from final_project with PYTHONPATH=. and the pinned project environment.
"""
import json
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from data import LABELS, LANGS, file_hash, key, load, parse_tsv, source
from evaluate import reference, stratified_ci, summarize
from experiment import RESULTS, read_json


# Fix the thresholds before inspecting archived matches or subset outcomes.
JACCARD_THRESHOLDS = (0.65, 0.75, 0.90)
CONTAINMENT_THRESHOLD = 0.90
MIN_TEXT_LENGTH = 20


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


def match(query, references):
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(5, 5), binary=True, dtype=np.int32)
    matrix = vectorizer.fit_transform([*query, *references])
    query_matrix = matrix[:len(query)]
    reference_matrix = matrix[len(query):]
    query_sizes = query_matrix.getnnz(axis=1)
    reference_sizes = reference_matrix.getnnz(axis=1)
    query_lengths = np.array([len(text) for text in query])
    reference_lengths = np.array([len(text) for text in references])
    best_jaccard = np.empty(len(query))
    best_jaccard_index = np.empty(len(query), dtype=int)
    best_containment = np.empty(len(query))
    best_containment_index = np.empty(len(query), dtype=int)
    for start in range(0, len(query), 128):
        stop = min(start + 128, len(query))
        intersections = (query_matrix[start:stop] @ reference_matrix.T).toarray()
        union = query_sizes[start:stop, None] + reference_sizes - intersections
        jaccard = intersections / np.maximum(union, 1)
        shortest = np.minimum(query_lengths[start:stop, None], reference_lengths)
        longest = np.maximum(query_lengths[start:stop, None], reference_lengths)
        comparable = (shortest >= MIN_TEXT_LENGTH) & (longest <= 2 * shortest)
        shared = np.minimum(query_sizes[start:stop, None], reference_sizes)
        containment = np.where(comparable, intersections / np.maximum(shared, 1), 0.0)
        rows = np.arange(stop - start)
        jac_index = jaccard.argmax(axis=1)
        cont_index = containment.argmax(axis=1)
        best_jaccard[start:stop] = jaccard[rows, jac_index]
        best_jaccard_index[start:stop] = jac_index
        best_containment[start:stop] = containment[rows, cont_index]
        best_containment_index[start:stop] = cont_index
    return best_jaccard, best_jaccard_index, best_containment, best_containment_index


def audit_pairs(queries, references):
    jaccard, jac_neighbors, containment, cont_neighbors = match(
        list(map(normalize, queries)), list(map(normalize, references))
    )
    flagged = (jaccard >= JACCARD_THRESHOLDS[0]) | (containment >= CONTAINMENT_THRESHOLD)
    pairs = []
    for index in np.flatnonzero(flagged):
        pairs.append({
            "row_index_0_based": int(index),
            "row_sha256": key(queries[index]),
            "jaccard": float(jaccard[index]),
            "jaccard_neighbor_sha256": key(references[jac_neighbors[index]]),
            "containment": float(containment[index]),
            "containment_neighbor_sha256": key(references[cont_neighbors[index]]),
        })
    return {
        "query_rows": len(queries),
        "reference_rows": len(references),
        "counts_at_jaccard_thresholds": {str(limit): int(np.count_nonzero(jaccard >= limit)) for limit in JACCARD_THRESHOLDS},
        "maximum_jaccard": float(jaccard.max()),
        "count_at_containment_threshold": int(np.count_nonzero(containment >= CONTAINMENT_THRESHOLD)),
        "maximum_containment": float(containment.max()),
        "flagged_pairs": pairs,
    }, flagged


def compare_on_mask(gold, own, control, keep):
    own_metric = summarize(gold[keep], own[keep])["macro_f1"]
    control_metric = summarize(gold[keep], control[keep])["macro_f1"]
    return {
        "rows": int(keep.sum()),
        "class_counts": dict(zip(LABELS, np.bincount(gold[keep], minlength=len(LABELS)).tolist(), strict=True)),
        "finalist_macro_f1": own_metric,
        "control_macro_f1": control_metric,
        "difference": own_metric - control_metric,
        "paired_ci95": stratified_ci(gold[keep], control[keep], own[keep], 10000, 2026),
    }


def audit():
    corpus = load()
    raw_training = {
        text for language in LANGS
        for _, text, _ in parse_tsv(source(f"{language}-DSL-TL/{language}_train.tsv"))
    }
    known_matches = sorted(raw_training.intersection(corpus.test))
    if len(known_matches) != corpus.audit["train_test_overlap"] or not known_matches:
        raise ValueError("Positive-control rows do not match exact overlap audit")
    positive_control, detected = audit_pairs(known_matches, sorted(raw_training))
    if not detected.all() or positive_control["counts_at_jaccard_thresholds"]["0.9"] != len(known_matches):
        raise ValueError("Positive control failed to detect a known exact match")
    relations = {
        "test_to_train": (corpus.test, corpus.train),
        "test_to_dev": (corpus.test, corpus.fit + corpus.select),
        "dev_to_train": (corpus.fit + corpus.select, corpus.train),
        "d_select_to_d_fit": (corpus.select, corpus.fit),
    }
    inputs = {}
    masks = {}
    for name, (queries, references) in relations.items():
        inputs[name], masks[name] = audit_pairs(queries, references)

    archive = RESULTS / "round2" / "predictions.json"
    frozen = read_json(archive)
    prior = read_json(RESULTS / "predictions.json")
    prior_selection = read_json(RESULTS / "selection.json")
    signoff = read_json(archive.with_name("pretest_review.json"))
    if not prior["row_keys"] == frozen["row_keys"] == list(map(key, corpus.test)):
        raise ValueError("Prediction rows differ from archive order")
    if (signoff["predictions_sha256"] != file_hash(archive)
        or prior_selection["predictions_sha256"] != file_hash(RESULTS / "predictions.json")):
        raise ValueError("Changed sealed predictions")
    own = np.asarray(frozen["predictions"])
    control = np.asarray(prior["predictions"][prior_selection["selected"]["control"]])
    gold, _ = reference(corpus.test)
    all_rows = np.ones(len(gold), dtype=bool)
    exclude_train = ~masks["test_to_train"]
    exclude_either = exclude_train & ~masks["test_to_dev"]
    return {
        "method": "NFKC and casefold with non-word runs replaced by spaces; set-based character 5-grams. Containment checks texts at least 20 normalized characters in length with length ratio up to 2.",
        "predeclared_flags": {"jaccard": JACCARD_THRESHOLDS[0], "containment": CONTAINMENT_THRESHOLD},
        "frozen_predictions_sha256": file_hash(archive),
        "positive_control_on_prefilter_overlap": {
            "raw_training_unique_texts": len(raw_training),
            "known_exact_matches": len(known_matches),
            "detected": int(detected.sum()),
        },
        "cross_split": inputs,
        "secondary_sensitivity": {
            name: compare_on_mask(gold, own, control, mask)
            for name, mask in [
                ("all_rows", all_rows),
                ("exclude_flagged_train", exclude_train),
                ("exclude_flagged_train_or_dev", exclude_either),
            ]
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
