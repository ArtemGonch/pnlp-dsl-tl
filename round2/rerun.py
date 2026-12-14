"""Use a separately reviewed round-two run for calibration or prediction."""

import argparse
from importlib import import_module
import sys

from data import file_hash
from experiment import read_json
from round2 import predict


def reviewed_selection(directory):
    review = read_json(directory / "pretest_review.json")
    selection = directory / "selection.json"
    digest = file_hash(selection)
    if (review.get("verdict") != "APPROVED" or not review.get("reviewer") or not review.get("evidence")
            or review.get("selection_sha256") != digest):
        raise ValueError("No independent approval for this selection")
    for name in ("dev_replay", "predictions"):
        path = directory / f"{name}.json"
        if review.get(f"{name}_sha256") != file_hash(path) or read_json(path).get("selection_sha256") != digest:
            raise ValueError(f"{name} changed or belongs to another selection")
    recipe = read_json(selection)["recipe"]
    if (recipe.get("mode") != "offsets" or recipe.get("anchor") != "expert-resume"
            or recipe.get("sources") != ["lexical-certainty"]
            or recipe.get("weight") != 0.30 or recipe.get("regularization") != 0.005):
        raise ValueError("The new selection is incompatible with the round-three mixture")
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
            print("Verified round-two model and review")
        else:
            sys.argv = [args.command, *args.args]
            import_module(args.command).main()
    finally:
        predict.SELECTION_SHA256, sys.argv = original, argv


if __name__ == "__main__":
    main()
