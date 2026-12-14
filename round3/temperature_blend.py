"""Calibrate the sharpness of the two frozen components before mixing."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import file_hash, key, load
from experiment import write_json
from round2.dev import conditional, fit_offsets, general_shift
from round3.compare import REGULARIZATION, describe, mix
from round3.compare_release import release_sources
from round3.region_evidence import normalized_group

TEMPERATURE_RANGE = (0.65, 1.60)
SHRINKAGE = 0.02
MINIMUM_GAIN = 0.003


def temper(p, temperature):
    if temperature == 1:
        return p
    language_mass = p.reshape(-1, 3, 3).sum(2)
    conditioned = [conditional(p, i) ** (1 / temperature) for i in range(3)]
    return np.hstack([language_mass[:, i, None] * (q / q.sum(1, keepdims=True)) for i, q in enumerate(conditioned)])


def blend(experts, lexical, temperatures):
    return mix(temper(experts, temperatures[0]), temper(lexical, temperatures[1]))


def fit_temperatures(experts, lexical, y):
    routed = experts.argmax(1) // 3
    keep = routed == y // 3
    if not keep.any():
        raise ValueError("Training data contain no correctly routed examples")
    exp_values, lex_values, gold = experts[keep], lexical[keep], y[keep]
    rows = np.arange(len(gold))

    def objective(log_temperatures):
        probabilities = blend(exp_values, lex_values, np.exp(log_temperatures))
        nll = -np.log(np.maximum(probabilities[rows, gold], 1e-12)).mean()
        return nll + SHRINKAGE * np.square(log_temperatures).sum()

    bounds = [tuple(np.log(TEMPERATURE_RANGE))] * 2
    solution = minimize(objective, np.zeros(2), bounds=bounds, method="L-BFGS-B")
    if not solution.success or not np.isfinite(solution.fun) or solution.fun > objective(np.zeros(2)) + 1e-9:
        raise ValueError(f"Temperature optimization failed: {solution.message}")
    return np.exp(solution.x)


def fit_and_apply(experts, lexical, y, train, held):
    temperatures = fit_temperatures(experts[train], lexical[train], y[train])
    baseline = mix(experts, lexical)
    adjusted = blend(experts, lexical, temperatures)
    offsets = {name: fit_offsets(values[train], y[train], REGULARIZATION)
               for name, values in (("control", baseline), ("regional", adjusted))}
    predictions = {name: general_shift(values[held], offsets[name]).argmax(1)
                   for name, values in (("control", baseline), ("regional", adjusted))}
    return predictions, temperatures.tolist(), offsets["regional"].tolist()


def audit():
    corpus = load(unlock_selection=True)
    source = release_sources(corpus)
    experts, lexical = source["expert-resume"], source["lexical-certainty"]
    dev_texts = corpus.fit + corpus.select
    _, ignored = audit_pairs(dev_texts, corpus.train)
    fit = np.flatnonzero(~ignored[:len(corpus.fit)])
    select = np.flatnonzero(~ignored[len(corpus.fit):]) + len(corpus.fit)
    y = np.r_[corpus.y_fit, corpus._selection_labels]
    predictions = {name: np.empty(len(fit), dtype=int) for name in ("control", "regional")}
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    folds = []
    for train_idx, hold_idx in splitter.split(fit, y[fit], [normalized_group(dev_texts[i]) for i in fit]):
        values, temperatures, _ = fit_and_apply(experts, lexical, y, fit[train_idx], fit[hold_idx])
        folds.append(dict(temperatures=temperatures, gain=describe(y[fit[hold_idx]], values)["improvement"]))
        for name, labels in values.items():
            predictions[name][hold_idx] = labels
    fit_dev = describe(y[fit], predictions)
    selected, fitted, _ = fit_and_apply(experts, lexical, y, fit, select)
    select_dev = describe(y[select], selected)
    all_rows = np.r_[fit, select]
    _, final_temperatures, final_offsets = fit_and_apply(experts, lexical, y, all_rows, all_rows)
    return dict(fit_oof=fit_dev, fit_to_select=select_dev, folds=folds, fit_temperatures=fitted,
                final_temperatures=final_temperatures, final_offsets=final_offsets,
                scored_rows_sha256=key("\n".join(key(dev_texts[i]) for i in all_rows)),
                implementation_sha256=file_hash(Path(__file__)),
                promising=fit_dev["improvement"] >= MINIMUM_GAIN and select_dev["improvement"] >= MINIMUM_GAIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit()
    write_json(args.output, result)
    print({"fit_gain": result["fit_oof"]["improvement"], "select_gain": result["fit_to_select"]["improvement"],
           "promising": result["promising"]}, flush=True)


if __name__ == "__main__":
    main()
