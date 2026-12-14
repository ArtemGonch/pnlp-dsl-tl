"""Apply a reviewed follow-up model to one UTF-8 text per line."""

import argparse
import json
from pathlib import Path
import sys

from data import LABELS, ROOT, file_hash
from experiment import read_json
from round2.predict import text_lines
from round3.archive import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing the reviewed model manifest and working files")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT):
        parser.error("The run directory must be inside the project")
    selection = run / "archive-selection.json"
    predictions = run / "archive-predictions.json"
    review = read_json(run / "archive-review.json")
    if (review["verdict"] != "APPROVED" or review["selection_sha256"] != file_hash(selection)
            or review["predictions_sha256"] != file_hash(predictions)):
        raise ValueError("The model manifest does not match the reviewed release")
    texts = text_lines(sys.stdin.buffer.read())
    if any(not text.strip() for text in texts):
        raise ValueError("Every input line must contain text")
    if texts:
        probabilities = infer(run, read_json(selection), texts, args.device)
        for row in probabilities:
            label = int(row.argmax())
            print(json.dumps({"label": LABELS[label], "probability": float(row[label])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
