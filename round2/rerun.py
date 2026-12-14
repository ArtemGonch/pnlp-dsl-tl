"""Use a separately reviewed round-two run for calibration or prediction."""

import argparse
from importlib import import_module
import sys

from data import LABELS, LANGS, file_hash, key, load
from experiment import read_json
from round2 import predict


def validate_offsets(offsets):
    """Require a matrix reachable by the frozen search in round2.dev.fit_offsets."""
    if (not isinstance(offsets, list) or len(offsets) != len(LANGS)
            or any(not isinstance(row, list) or len(row) != 3
                   or any(type(x) not in (int, float) for x in row) for row in offsets)):
        raise ValueError("Expected a numeric 3 by 3 matrix of offsets")
    # All languages share one starting bias. Only the first two columns move.
    steps = (-0.5, -0.25, 0, 0.25, 0.5)
    centers = (-0.5, 0, 0.5, 1, 1.5, 2, 2.5)
    common = {row[0] for row in offsets}
    if (any(first not in steps or last != 0 for _, first, last in offsets)
            or not any(common <= {center + step for step in steps} for center in centers)):
        raise ValueError("The offsets are outside the round-two search grid")


def reviewed_selection(directory):
    review = read_json(directory / "pretest_review.json")
    selection = directory / "selection.json"
    digest = file_hash(selection)
    if (review.get("verdict") != "APPROVED" or not review.get("reviewer") or not review.get("evidence")
            or review.get("selection_sha256") != digest):
        raise ValueError("No independent approval for this selection")
    files = {}
    for name in ("dev_replay", "predictions"):
        path = directory / f"{name}.json"
        files[name] = read_json(path)
        if review.get(f"{name}_sha256") != file_hash(path) or files[name].get("selection_sha256") != digest:
            raise ValueError(f"{name} changed or belongs to another selection")
    locked = read_json(selection)
    dev = files["dev_replay"]
    if dev.get("rows") != 2579 or dev.get("matched_labels") != dev["rows"]:
        raise ValueError("Expected 2579 matching development labels")
    blind = files["predictions"]
    labels = blind.get("predictions")
    if (not isinstance(labels, list) or len(labels) != 1290
            or any(type(y) is not int or not 0 <= y < len(LABELS) for y in labels)):
        raise ValueError("Expected 1290 valid predictions")
    corpus = load()
    if (locked.get("test_order_sha256") != corpus.audit["test_sha256"]
            or blind.get("row_keys") != [key(text) for text in corpus.test]):
        raise ValueError("Predictions do not follow the original test order")
    recipe = locked.get("recipe")
    if (not isinstance(recipe, dict) or recipe.get("mode") != "offsets" or recipe.get("anchor") != "expert-resume"
            or recipe.get("sources") != ["lexical-certainty"]
            or recipe.get("weight") != 0.30 or recipe.get("regularization") != 0.005):
        raise ValueError("The new selection is incompatible with the round-three mixture")
    validate_offsets(recipe.get("offsets"))
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "check", "round2.predict", "round3.more_lexical_data", "round3.confirm_roberta",
        "round3.offset_shrink", "round3.language_mix", "round3.language_mix_shrink",
        "round3.compare_release", "round3.confirm_xlmr", "round3.confirm_compatible",
        "round3.full_blend", "round3.dual_calibration", "round3.temperature_blend",
        "round3.archive", "round3.predict",
    ))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    # Keep the original inference source byte-identical to the archived manifest.
    # Bind this invocation only to the independently reviewed new selection.
    original, argv = predict.SELECTION_SHA256, sys.argv
    try:
        predict.SELECTION_SHA256 = reviewed_selection(predict.RELEASE)
        if args.command == "check":
            predict.approved_recipe()
            # Calibration also needs both dev caches, unlike plain inference.
            files = ("dev-expert-resume.npz", "dev-expert-resume.json",
                     "dev-lexical-certainty.npz", "lexical-certainty.json")
            predict.verify_files(predict.ROOT, [predict.OUT / name for name in files],
                                 read_json(predict.LOCKED)["hashes"])
            print("Verified round-two model, development files and review")
        else:
            sys.argv = [args.command, *args.args]
            import_module(args.command).main()
    finally:
        predict.SELECTION_SHA256, sys.argv = original, argv


if __name__ == "__main__":
    main()
