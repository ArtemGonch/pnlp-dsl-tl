"""Apply the approved DSL-TL finalist to UTF-8 text, one record per line."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from data import LABELS, LANGS, ROOT, file_hash
from experiment import read_json
from round2.dev import OUT, apply_recipe
from round2.evaluation import LOCKED, RELEASE, WORK, compute_predictions


SELECTION_SHA256 = "3727801ad5a07b20ffa471480d13143e45d1b18622693e4e29842217f1850e99"


def verify_files(root, paths, hashes):
    for path in paths:
        name = path.relative_to(root).as_posix()
        if name not in hashes or not path.is_file() or file_hash(path) != hashes[name]:
            raise ValueError(f"Missing or changed frozen file: {name}")


def approved_recipe():
    approved = read_json(RELEASE / "pretest_review.json")
    if (approved.get("verdict") != "APPROVED" or approved.get("selection_sha256") != SELECTION_SHA256
            or file_hash(LOCKED) != SELECTION_SHA256):
        raise ValueError("Selection does not match the reviewed manifest")
    locked = read_json(LOCKED)
    recipe = locked["recipe"]
    if recipe["mode"] != "offsets" or recipe["anchor"] != "expert-resume" or recipe["sources"] != ["lexical-certainty"]:
        raise ValueError("Unexpected frozen inference recipe")
    hashes = locked["hashes"]
    names = ("data.py", "experiment.py", "models.py", "experts.py", "neural.py",
             "round2/dev.py", "round2/evaluation.py", "round2/lexical.py")
    verify_files(ROOT, [ROOT / name for name in names], hashes)
    metadata = [OUT / "resumed" / f"{language}.json" for language in LANGS]
    verify_files(ROOT, metadata, hashes)
    checkpoints = []
    for path in metadata:
        info = read_json(path)
        if hashes.get(info["path"]) != info["sha256"]:
            raise ValueError(f"Checkpoint manifest mismatch: {path.name}")
        checkpoints.append(ROOT / info["path"])
    verify_files(ROOT, [*checkpoints, OUT / "lexical-certainty.joblib"], hashes)
    for model in ("router", *LANGS):
        directory = WORK / model
        candidates = [ROOT / path for path in hashes if Path(path).parent == directory.relative_to(ROOT)]
        actual = {path for path in directory.iterdir() if path.name != ".DS_Store"} if directory.is_dir() else set()
        if actual != set(candidates):
            raise ValueError(f"Missing or extra model files: {directory.relative_to(ROOT)}")
        verify_files(ROOT, candidates, hashes)
    return recipe


def predict_probabilities(texts, device):
    if not texts:
        return np.empty((0, len(LABELS)))
    for line, text in enumerate(texts, 1):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {line} must contain nonempty text")
    recipe = approved_recipe()

    from experts import logits, model_and_tokenizer, router_indices

    router, tokenizer = model_and_tokenizer("router", device)
    language_logits = logits(router, tokenizer, texts, device)[:, router_indices(router)]
    if not np.isfinite(language_logits).all():
        raise ValueError("Invalid router scores")
    route = language_logits.argmax(1)
    del router, tokenizer

    # The frozen expert function accepts language decisions in its old
    # nine-column format. Only the language block is read by that function.
    routed = np.eye(len(LABELS))[3 * route]
    raw = {"B2-6": routed}
    for model in (recipe["anchor"], *recipe["sources"]):
        raw[model] = compute_predictions(model, texts, raw, device)
    scores = apply_recipe(recipe, raw, features=None)
    if (scores.shape != (len(texts), len(LABELS)) or not np.isfinite(scores).all() or np.any(scores < 0)
            or not np.allclose(scores.sum(1), 1, atol=2e-6, rtol=0)):
        raise ValueError("Invalid prediction probabilities")
    return scores


def text_lines(raw):
    text = raw.decode("utf-8-sig")
    if not text:
        return []
    return text.removesuffix("\n").replace("\r\n", "\n").removesuffix("\r").split("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="UTF-8 text file. Default: stdin.")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--scores", action="store_true", help="Include the nine scores in each record.")
    args = parser.parse_args()
    try:
        raw = args.input.read_bytes() if args.input else sys.stdin.buffer.read()
        scores_by_line = predict_probabilities(text_lines(raw), args.device)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    for line, scores in enumerate(scores_by_line, 1):
        output = {"line": line, "label": LABELS[int(scores.argmax())]}
        if args.scores:
            output["scores"] = dict(zip(LABELS, map(float, scores), strict=True))
        print(json.dumps(output))


if __name__ == "__main__":
    main()
