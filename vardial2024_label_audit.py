"""Reproduce the external DSL-TL label check without training or model selection.

After make data, clone https://github.com/yvesscherrer/DSL-ML-2024.
Run python vardial2024_label_audit.py /path/to/DSL-ML-2024.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from data import GOLD_PIN, PIN, parse_tsv, source


BASELINE_PIN = "aba889378f5e27a6cf3032d19349fd34bed54c80"
PUBLISHED = {"EN": (0.751, 0.100), "ES": (0.770, 0.391), "PT": (0.683, 0.068)}


def differs_by_one_pair_of_quotes(original, revised):
    return original.startswith('"') and original.replace('"', "", 2) == revised


def check_labeled_split(read_rows, language, split, variants):
    previous = parse_tsv(source(f"{language}-DSL-TL/{language}_{split}.tsv"))
    current = read_rows(f"{language}/{language}_{split}.tsv")
    exact = 0
    for (_, old_text, old_label), (new_label, new_text) in zip(previous, current, strict=True):
        assert new_label in [*variants, ",".join(variants)]
        assert old_label.upper() == (language if "," in new_label else new_label)
        if old_text == new_text:
            exact += 1
        else:
            assert language == "EN" and differs_by_one_pair_of_quotes(old_text, new_text)
    return {"matching_labels": len(previous), "exact_text_matches": exact}


def audit(repo):
    original_rows = parse_tsv(source("Test-DSL-TL/DSL-TL-test.tsv"))
    original_texts = {text for (text,) in original_rows}
    assert len(original_rows) == len(original_texts) == 1290
    gold = {
        text: label.upper()
        for text, label in parse_tsv(source("Test-DSL-TL/DSL-TL-Gold.tsv", GOLD_PIN))[1:]
    }
    inputs = {}

    def read_rows(path):
        raw = subprocess.check_output(["git", "-C", str(repo), "show", f"{BASELINE_PIN}:{path}"])
        inputs[path] = hashlib.sha256(raw).hexdigest()
        return parse_tsv(raw)

    used = set()
    pooled_gold, pooled_prediction = [], []
    languages = {}
    for language, expected in PUBLISHED.items():
        rows = read_rows(f"{language}/{language}_test.tsv")
        outputs = read_rows(f"baseline/{language}.atomic.test.out")
        assert len(rows) == len(outputs)
        true, predicted = [], []
        normalized_matches = []
        variants = sorted({label for (output,) in outputs for label in output.split(",")})
        assert len(variants) == 2
        matches_in_order = []

        def expand(label):
            return variants if label == language else [label]

        for (text,), (output,) in zip(rows, outputs, strict=True):
            original = text
            if text not in original_texts:
                matches = [
                    value for value in original_texts
                    if differs_by_one_pair_of_quotes(value, text)
                ]
                assert len(matches) == 1
                original = matches[0]
                normalized_matches.append(hashlib.sha256(original.encode()).hexdigest())
            assert original not in used
            used.add(original)
            matches_in_order.append(original)
            assert gold[original] in [language, *variants]
            assert output in [*variants, ",".join(variants)]
            true.append(gold[original])
            predicted.append(language if "," in output else output)

        assert matches_in_order == [text for (text,) in original_rows if gold[text][:2] == language]
        binarizer = MultiLabelBinarizer()
        binary_gold = binarizer.fit_transform(map(expand, true))
        binary_prediction = binarizer.transform(map(expand, predicted))
        macro = f1_score(binary_gold, binary_prediction, average="macro")
        exact_match = sum(a == b == language for a, b in zip(true, predicted)) / true.count(language)
        assert (round(macro, 3), round(exact_match, 3)) == expected
        pooled_gold.extend(true)
        pooled_prediction.extend(predicted)
        languages[language] = {
            "rows": len(rows),
            "exact_text_matches": len(rows) - len(normalized_matches),
            "within_language_test_order_matches": True,
            "quote_only_match_original_text_sha256": normalized_matches,
            "labeled_splits": {
                split: check_labeled_split(read_rows, language, split, variants)
                for split in ("train", "dev")
            },
            "expanded_label_macro_f1": macro,
            "exact_match_on_ambiguous_rows": exact_match,
            "published_table_4": dict(zip(("macro_f1", "ambiguous_exact_match"), expected)),
        }

    assert used == original_texts
    return {
        "source_paper": "https://aclanthology.org/2024.vardial-1.1/",
        "source_repository": "https://github.com/yvesscherrer/DSL-ML-2024",
        "source_repository_commit": BASELINE_PIN,
        "dsl_tl_corpus_commit": PIN,
        "dsl_tl_gold_commit": GOLD_PIN,
        "inputs_sha256": inputs,
        "languages": languages,
        "baseline_recomputed_nine_class_macro_f1": f1_score(
            pooled_gold, pooled_prediction, average="macro"
        ),
        "scope": (
            "Replicates aggregate 2024 organizer results on overlapping 2023 texts. The "
            "2024 organizers provide the true language via separate subtasks. It does not "
            "establish exact row-level gold identity or verify the 2023 winning submission."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    print(json.dumps(audit(parser.parse_args().repo), indent=2))
