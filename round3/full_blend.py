"""Compare a fixed two-expert-family blend with the current release on dev."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from evaluate import summarize
from experiment import write_json
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate, release_sources
from round3.confirm_compatible import matched_routes
from round3.region_evidence import held_out_groups, normalized_group

GAIN_REQUIRED = 0.003


def audit(root):
    corpus = load(unlock_selection=True)
    train, hold = held_out_groups(corpus, None)
    texts = {"fit": corpus.fit, "select": corpus.select}
    incumbent = release_sources(corpus)
    neural = {}
    for variant in ("control", "regional"):
        cache = load_predictions(root / f"blend-full-{variant}", variant, None, train, hold, corpus, texts)
        neural[variant] = np.vstack([cache["fit"], cache["select"]])
        matched_routes({"all": incumbent["expert-resume"]}, {"all": neural[variant]})
    neural["reference"] = incumbent["expert-resume"]
    neural["blend"] = 0.5 * (neural["control"] + neural["regional"])
    raw = {name: mix(values, incumbent["lexical-certainty"]) for name, values in neural.items()}
    dev_texts = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev_texts, corpus.train)
    fit = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit), dtype=int) for name in raw}
    s = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for a, b in s.split(fit, y[fit], [normalized_group(dev_texts[i]) for i in fit]):
        fitted, _ = calibrate(raw, y, fit[a], fit[b])
        for name, values in fitted.items():
            predictions[name][b] = values
    select_preds, _ = calibrate(raw, y, fit, select)
    fit_gain = describe(y[fit], {"control": predictions["reference"], "regional": predictions["blend"]})
    select_gain = describe(y[select], {"control": select_preds["reference"], "regional": select_preds["blend"]})
    merged = np.r_[fit, select]
    combined = {name: summarize(y[merged], np.r_[predictions[name], select_preds[name]]) for name in raw}
    _, final_offsets = calibrate(raw, y, merged, merged)
    passed = (fit_gain["improvement"] >= GAIN_REQUIRED and select_gain["improvement"] >= GAIN_REQUIRED
              and combined["blend"]["macro_f1"] >= max(combined[k]["macro_f1"] for k in ("control", "regional")))
    return dict(fit_oof=fit_gain, fit_to_select=select_gain, combined=combined, final_offsets=final_offsets["blend"],
                scored_rows_sha256=key("\n".join(key(dev_texts[i]) for i in merged)), minimum_gain=GAIN_REQUIRED,
                manifests={name: file_hash(root / f"blend-full-{name}/run.json") for name in ("control", "regional")},
                implementation_sha256=file_hash(Path(__file__)), passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    write_json(args.root / "auxiliary-blend-release-comparison.json", result)
    print({"fit_gain": result["fit_oof"]["improvement"], "select_gain": result["fit_to_select"]["improvement"],
           "passed": result["passed"]}, flush=True)


if __name__ == "__main__":
    main()
