"""Use annotated regional evidence to train the lexical common-class gate."""

import argparse
import ast
from collections import Counter, defaultdict
import copy
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold

from audits.dsltl_near_duplicate_audit import audit_pairs
from data import LANGS, file_hash, key, parse_tsv, source
from experiment import write_json
from round2.lexical import country_logits, fit, gate_matrix, predict, scale_country
from round3.compare import describe, load_predictions, mix
from round3.compare_release import calibrate
from round3.prior_adjusted import fold_setup

RANK_WEIGHT = 0.25
TOKEN = re.compile(r"\w+")


def marker_deletions(candidates, language):
    """Return one exact marker and a matched placebo deletion per training text."""
    train = parse_tsv(source(f"{language}-DSL-TL/{language}_train.tsv"))
    counts = Counter(text for _, text, _ in train)
    allowed = {(i, text): label for i, text, label in train
               if text in candidates and counts[text] == 1 and label != language}
    features_path = f"Features-DSL-TL/{language}-Features/{language}_withFeatures.tsv"
    annotations = defaultdict(set)
    for i, text, raw, label in parse_tsv(source(features_path))[1:]:
        if (i, text) in allowed:
            annotations[i, text].add((raw, label))
    pairs = {}
    for (i, text), choices in annotations.items():
        if len(choices) != 1:
            continue
        raw, label = next(iter(choices))
        if label != allowed[i, text]:
            continue
        try:
            markers = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(markers, list):
            continue
        tokens = list(TOKEN.finditer(text))
        positions = [(m.start(), m.end()) for m in tokens]
        windows = {(a, positions[j+length-1][1]): length for j, (a, _) in enumerate(positions)
                   for length in range(1, min(5, len(positions) - j) + 1)}
        recorded_spans = []
        eligible = []
        for marker in sorted((p.strip() for p in markers if isinstance(p, str)), key=len, reverse=True):
            if not marker or marker.casefold() in {"n/a", "na", "good", "none"}:
                continue
            pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, marker.split())) + r"(?!\w)"
            exact = [match.span() for match in re.finditer(pattern, text, flags=re.IGNORECASE)]
            recorded_spans.extend(exact)
            if len(exact) == 1 and exact[0] in windows and len(marker) <= 0.30 * len(text):
                eligible.append(exact[0])
        for start, end in eligible:
            placebo = [(a, b) for (a, b), length in windows.items() if length == windows[start, end]
                       and all(b <= left or a >= right for left, right in recorded_spans)]
            if not placebo:
                continue
            a, b = min(placebo, key=lambda span: (abs(span[1] - span[0] - (end - start)), key(f"{i}:{span}")))
            pairs[text] = (text[:start] + " " + text[end:], text[:a] + " " + text[b:])
            break
    return pairs


def inner_margins(x, y, texts):
    out = np.empty(len(y))
    groups = [key(text) for text in texts]
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=232).split(texts, y, groups)
    for base, held in splits:
        regional = base[y[base] != 0]
        country = scale_country(x[regional], y[regional])
        out[held] = country_logits(country, x[held])
    return out


def rank_gate(classifier, features, common, difference):
    base = np.r_[classifier.coef_.ravel(), classifier.intercept_[0]]
    penalty = 1 / (len(common) * classifier.C)

    def objective(parameters):
        w, b = parameters[:-1], parameters[-1]
        z = features @ w + b
        delta = difference @ w
        error = (expit(z) - common) / len(common)
        rank_error = (-RANK_WEIGHT / len(delta)) * expit(-delta)
        loss = (np.mean(np.logaddexp(0, z) - common * z) + penalty * (w @ w) / 2
                + RANK_WEIGHT * np.mean(np.logaddexp(0, -delta)))
        gradient = np.r_[features.T @ error + penalty * w + difference.T @ rank_error, error.sum()]
        return loss, gradient

    start, _ = objective(base)
    result = minimize(objective, base, method="L-BFGS-B", jac=True, options={"maxiter": 180, "ftol": 1e-10})
    if not np.isfinite(result.fun) or result.fun > start or result.status not in (0, 1):
        raise ValueError(f"Marker ranking optimization failed: {result.message}")
    fitted = copy.copy(classifier)
    fitted.coef_ = result.x[:-1][None, :]
    fitted.intercept_ = result.x[-1:]
    return fitted, dict(before=float(start), after=float(result.fun), iterations=int(result.nit), converged=bool(result.success))


def fit_pair(lexical, train_texts, train_y):
    vectorizer = lexical["vectorizer"]
    variants = {name: {**lexical, "heads": []} for name in ("markers", "random")}
    metadata = {}
    for i, language in enumerate(LANGS):
        local_rows = train_y // 3 == i
        texts = np.asarray(train_texts)[local_rows].tolist()
        labels = train_y[local_rows] % 3
        x = vectorizer.transform(texts).tocsr()
        margins = inner_margins(x, labels, texts)
        features = gate_matrix(x, margins, texts)
        allowed = {text for text, label in zip(texts, labels, strict=True) if label != 0}
        pairs = marker_deletions(allowed, language)
        indices = [j for j, text in enumerate(texts) if text in pairs and labels[j] != 0]
        if not indices:
            raise ValueError(f"No regional marker deletions for {language}")
        baseline, country = lexical["heads"][i]
        metadata[language] = {"deleted_training_rows": len(indices)}
        for deletion, name in enumerate(variants):
            altered = vectorizer.transform([pairs[texts[j]][deletion] for j in indices])
            difference = sparse.hstack([altered - x[indices], sparse.csr_matrix((len(indices), features.shape[1] - x.shape[1]))], format="csr")
            adjusted, diagnostic = rank_gate(baseline, features, labels == 0, difference)
            variants[name]["heads"].append((adjusted, country))
            metadata[language][name] = diagnostic
        print(language, metadata[language], flush=True)
    return variants, metadata


def evaluate(root, fold):
    corpus, train, hold, texts = fold_setup(fold)
    anchor = load_predictions(root / f"fold{fold}-control", "control", fold, train, hold, corpus, texts)
    train_texts = [corpus.train[i] for i in train]
    train_y = corpus.y_train[train]
    lexical = fit(train_texts, train_y)
    alternatives, records = fit_pair(lexical, train_texts, train_y)
    dev = corpus.fit + corpus.select
    _, ignored_hold = audit_pairs(texts["hold"], train_texts + dev)
    _, ignored_dev = audit_pairs(dev, corpus.train)
    y = np.r_[corpus.y_fit, corpus._selection_labels, corpus.y_train[hold]]
    raw = {name: np.vstack([mix(anchor[part], predict(model, texts[part])) for part in ("fit", "select", "hold")])
           for name, model in {"control": lexical, **alternatives}.items()}
    valid = np.flatnonzero(~ignored_hold)
    predictions, offsets = calibrate(raw, y, np.flatnonzero(~ignored_dev), len(dev) + valid)
    y_hold = corpus.y_train[hold[valid]]
    measured = describe(y_hold, {"control": predictions["control"], "regional": predictions["markers"]})
    result = dict(fold=fold, marker_vs_control=measured, offsets=offsets, records=records,
                  marker_vs_random=describe(y_hold, {"control": predictions["random"], "regional": predictions["markers"]}),
                  implementation_sha256=file_hash(Path(__file__)))
    write_json(root / f"marker-rank-clean-fold{fold}.json", result)
    print({"fold": fold, "marker_gain": measured["improvement"],
           "marker_vs_random": result["marker_vs_random"]["improvement"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    args = parser.parse_args()
    evaluate(args.root, args.fold)


if __name__ == "__main__":
    main()
