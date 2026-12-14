"""Compare fixed predictions on the same DSL-TL texts. No fitting or model selection."""
import json
from collections import defaultdict

import numpy as np

from data import LABELS, LANGS, ROOT, file_hash, key, load, parse_tsv, source
from evaluate import reference, stratified_ci, summarize
from experiment import read_json

RESULTS = ROOT / "results"
ANNOTATIONS = "cc247eeb8883354902b91ee848d4f128ed17897d"
BLIND = "154be101e39d2b1b2fbf6e4c959584b720dc91ac"
DRAWS, SEED = 10_000, 20261214


def compare(gold, baseline, candidate):
    changed = baseline != candidate
    fixed = changed & (candidate == gold)
    lost = changed & (baseline == gold)
    return {
        "disagreements": int(changed.sum()),
        "corrected": int(fixed.sum()),
        "new_errors": int(lost.sum()),
        "both_wrong_changed": int((changed & ~fixed & ~lost).sum()),
        "delta_macro_f1": summarize(gold, candidate)["macro_f1"] - summarize(gold, baseline)["macro_f1"],
        "paired_ci95": stratified_ci(gold, baseline, candidate, DRAWS, SEED),
    }


def audit():
    texts = load().test
    gold, trace = reference(texts)
    if [[text] for text in texts] != parse_tsv(source("Test-DSL-TL/DSL-TL-test.tsv", BLIND)):
        raise ValueError("Text or order differs from the original blind file")
    annotations = defaultdict(set)
    for lang in LANGS:
        path = f"Features-DSL-TL/{lang}-Features/{lang}_withFeatures.tsv"
        header, *rows = parse_tsv(source(path, ANNOTATIONS))
        text_col, label_col = header.index("Instance"), header.index("New.Gold.Label")
        for row in rows:
            annotations[row[text_col]].add(row[label_col])
    if not all(annotations[t] == {LABELS[y]} for t, y in zip(texts, gold, strict=True)):
        raise ValueError("Label mismatch or ambiguity in the March 2023 annotations")

    paths = ["predictions.json", "round2/predictions.json", "round3/archive-predictions.json"]
    reviews = ["pretest_review.json", "round2/pretest_review.json", "round3/archive-review.json"]
    keys = list(map(key, texts))
    first, second, final = [read_json(RESULTS / p) for p in paths]
    for path, review, record in zip(paths, reviews, (first, second, final), strict=True):
        if record["row_keys"] != keys or file_hash(RESULTS / path) != read_json(RESULTS / review)["predictions_sha256"]:
            raise ValueError(f"Prediction file or row order changed: {path}")

    control = read_json(RESULTS / "selection.json")["selected"]["control"]
    expert = np.asarray(first["predictions"][control])
    mixture = np.asarray(second["predictions"])
    candidate = np.asarray(final["labels"])
    wrong_language = candidate // 3 != gold // 3
    within_language = (candidate != gold) & ~wrong_language
    common_confusion = (candidate % 3 == 0) != (gold % 3 == 0)
    return {
        "blind_revision": BLIND,
        "annotations_revision": ANNOTATIONS,
        "exact_matches": len(texts),
        "gold_sha256": trace["source_sha256"],
        "paired_bootstrap": {"draws": DRAWS, "seed": SEED, "strata": "true label"},
        "local_expert_control": control,
        "final_vs_local_experts": compare(gold, expert, candidate),
        "final_vs_previous_mixture": compare(gold, mixture, candidate),
        "final_errors": {
            "language": int(wrong_language.sum()),
            "common_vs_regional": int((within_language & common_confusion).sum()),
            "wrong_country": int((within_language & ~common_confusion).sum()),
        },
    }


if __name__ == "__main__":
    result = audit()
    if result != read_json(RESULTS / "round3/final-comparison.json"):
        raise ValueError("The reported comparison did not reproduce")
    print(json.dumps(result, indent=2))
