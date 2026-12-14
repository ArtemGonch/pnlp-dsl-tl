"""Fit configurations, freeze their inputs, then select and predict without test labels."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import f1_score

from data import LABELS, ROOT, file_hash, key, load
from models import Linear, SHIFTS, WEIGHTS, common_shift, evidence_slices

WORK = ROOT / "work"
RESULTS = ROOT / "results"
CHECKPOINT = WORK / "linear.joblib"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def score(y, p):
    return f1_score(y, p.argmax(axis=1), labels=range(9), average="macro", zero_division=0)


def configured(raw, recipe):
    p = common_shift(raw[recipe["base"]], recipe["shift"])
    if "with" in recipe:
        other = recipe["with"]
        p = recipe["weight"] * p + (1-recipe["weight"]) * common_shift(raw[other["base"]], other["shift"])
    return p


def recipes_for(d, model, neural=None):
    raw = model.predict(d.fit)
    raw["H2-no-char"] = model.predict(d.fit, "H2-no-char")
    raw["H2-no-word"] = model.predict(d.fit, "H2-no-word")
    families = {"NB":"control", "B0":"control", "H1":"own", "H2":"own",
                "H2-no-char":"diagnostic", "H2-no-word":"diagnostic"}
    if neural is not None:
        raw.update(neural["fit"])
        for name in neural["fit"]:
            families[name] = "own" if name == "H1m" else "control"
    recipes = {name:dict(base=name, shift=0, family=family) for name, family in families.items()}
    for name, family in families.items():
        if family == "diagnostic":
            continue
        shift = max(SHIFTS, key=lambda x:(score(d.y_fit,common_shift(raw[name],x)), -abs(x), -x))
        recipes[name+"+shift"] = dict(base=name, shift=shift, family=family if shift else "diagnostic")
    fit_scores = {name: score(d.y_fit, configured(raw, rec)) for name, rec in recipes.items()}
    linear_own = ("H1", "H2", "H1+shift", "H2+shift")
    custom_name = max(linear_own, key=fit_scores.__getitem__)
    all_own = [name for name, rec in recipes.items() if rec["family"] == "own"]
    best_name = max(all_own, key=fit_scores.__getitem__)
    mixtures = [("H4-lite", custom_name, "B0+shift")]
    expert_names = [name+"+shift" for name in ("B2-6","B2-20") if name in raw]
    if expert_names:
        mixtures.append(("H4-experts", best_name, max(expert_names,key=fit_scores.__getitem__)))
    if "B1" in raw:
        own_mbert = max(("H1m","H1m+shift"),key=fit_scores.__getitem__)
        mixtures.append(("H4-mbert", own_mbert, "B1+shift"))
    for name, own_name, ctrl_name in mixtures:
        control = recipes[ctrl_name]
        candidate = {**recipes[own_name], "parent_name": own_name,
                     "control_name": ctrl_name, "with":control}
        grid = {w: score(d.y_fit,configured(raw,{**candidate,"weight":w})) for w in WEIGHTS}
        winner = max(grid, key=lambda w:(grid[w], w in (0,1), w))
        candidate["weight"] = winner
        candidate["family"] = "own" if 0 < winner < 1 else "diagnostic"
        recipes[name] = candidate
        fit_scores[name] = grid[winner]
        # Include the grid as fit-only evidence, without adding all weights to selection.
        candidate["fit_grid"] = grid
    return recipes, fit_scores


def checksums(named):
    return {str(p.relative_to(ROOT)): file_hash(p) for p in named}


def verify_hashes(mapping):
    for name, expected in mapping.items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"{name} changed after freeze")


def time_recipes(recipes, model, texts, neural_names):
    # Measure each independent serving path, including tokenizer and vectorizer.
    mbert = experts = None
    if neural_names:
        import torch
        torch.set_num_threads(4)
    if {"B1","H1m"} & neural_names:
        from neural import Runtime
        mbert = Runtime(WORK/"mbert-bundle","cpu")
    if {"B2-6","B2-20"} & neural_names:
        from experts import Runtime
        experts = Runtime(WORK/"experts-bundle","cpu")
    times = {}
    for name, rec in recipes.items():
        used = {rec["base"]}
        if "with" in rec:
            used.add(rec["with"]["base"])

        def invoke(text):
            raw = {base: model.predict([text],base) for base in used if base not in neural_names}
            mbert_bases = used & {"B1","H1m"}
            if mbert_bases:
                raw.update(mbert.predict([text],mbert_bases))
            for base in used & {"B2-6","B2-20"}:
                raw[base] = experts.predict([text], int(base.rsplit("-",1)[1]))
            return configured(raw,rec)

        invoke(texts[0])
        samples = []
        for text in texts:
            start = perf_counter()
            invoke(text)
            samples.append(perf_counter()-start)
        times[name] = 1000*float(np.median(samples))
    return times


def load_neural(d, only_paths=None):
    splits = ("fit","select","test")
    outputs = {part:{} for part in splits}
    artifacts = []
    variants = [
        ("neural.npz", ("B1","H1m"), ["mbert","mbert-bundle"]),
        *[(f"experts-{epoch}.npz",(f"B2-{epoch}",),
           ["router","EN","ES","PT"]) for epoch in (6,20)],
    ]
    for filename,names,folders in variants:
        path = WORK/filename
        metadata_path = path.with_suffix(".json")
        if (only_paths is not None and str(path.relative_to(ROOT)) not in only_paths) or not path.exists():
            continue
        metadata = read_json(metadata_path)
        verify_hashes(metadata["inputs"])
        if metadata["array_sha256"] != file_hash(path):
            raise ValueError(f"{filename} array hash changed")
        if metadata["rows"] != {part: d.audit[part+"_sha256"] for part in splits}:
            raise ValueError(f"{filename} was generated for other rows or order")
        with np.load(path,allow_pickle=False) as arrays:
            for part in splits:
                for name in names:
                    array = arrays[f"{part}_{name}"]
                    if (array.shape != (len(getattr(d,part)),9)
                            or not np.isfinite(array).all() or np.any(array<0)
                            or not np.allclose(array.sum(axis=1),1,atol=2e-6,rtol=0)):
                        raise ValueError(f"Bad probabilities for {part}/{name}")
                    outputs[part][name] = array
        artifacts.extend([path,metadata_path,*(ROOT/name for name in metadata["inputs"])])
    return (outputs if outputs["fit"] else None), artifacts


def save_neural(filename, d, values, inputs):
    path = WORK/filename
    np.savez(path,**values)
    write_json(path.with_suffix(".json"),dict(
        array_sha256=file_hash(path),
        rows={part:d.audit[part+"_sha256"] for part in ("fit","select","test")},
        inputs=checksums(inputs),
    ))


def freeze(d):
    if (RESULTS / "freeze.json").exists():
        raise FileExistsError("Use a fresh worktree for a new preregistration")
    model = joblib.load(CHECKPOINT)
    neural, artifacts = load_neural(d)
    recipes, scores = recipes_for(d, model, neural)
    sources = ("data.py", "models.py", "experiment.py", "evaluate.py", "neural.py",
               "experts.py", "snapshots.py", "verify_neural.py", "requirements.txt",
               "requirements-neural.txt")
    files = [CHECKPOINT, *(ROOT/name for name in sources)]
    files.extend(artifacts)
    training = {path.stem: read_json(path) for path in artifacts
                if path.name.startswith("training") and path.suffix==".json"}
    if training:
        run_path = RESULTS/"training.json"
        write_json(run_path,training)
        files.append(run_path)
    latency_rows = [int(i) for label in (0,1,2) for i in
                    np.flatnonzero(d.y_fit//3==label)[np.linspace(0,
                        np.sum(d.y_fit//3==label)-1,4,dtype=int)]]
    write_json(RESULTS / "freeze.json", dict(
        created_at=datetime.now(timezone.utc).isoformat(), environment=platform.platform(),
        python=sys.version.split()[0], packages={name:version(name) for name in
            (("numpy","scipy","scikit-learn","joblib","torch","transformers") if neural else
             ("numpy","scipy","scikit-learn","joblib"))},
        corpus=d.audit, recipes=recipes, fit_scores=scores,
        latency_rows=latency_rows,
        latency_ms=time_recipes(recipes,model,[d.fit[i] for i in latency_rows],
                                set(neural["fit"]) if neural else set()),
        hashes=checksums(files), tie_tolerance=0.003,
        seed=17, bootstrap_seed=2026, paired_draws=10000,
    ))


def raw_predictions(model, texts, neural_part=None):
    raw = model.predict(texts)
    raw["H2-no-char"] = model.predict(texts, "H2-no-char")
    raw["H2-no-word"] = model.predict(texts, "H2-no-word")
    if neural_part is not None:
        raw.update(neural_part)
    return raw


def select_predict():
    path = RESULTS / "freeze.json"
    frozen = read_json(path)
    if read_json(RESULTS / "preselection_review.json")["freeze_sha256"] != file_hash(path):
        raise ValueError("Independent review does not cover this freeze")
    verify_hashes(frozen["hashes"])
    if frozen["corpus"] != load().audit:
        raise ValueError("Corpus changed after freeze")
    with (RESULTS / "selection.lock").open("x") as lock:
        lock.write(file_hash(path)+"\n")
    d = load(unlock_selection=True)
    model = joblib.load(CHECKPOINT)
    neural, _ = load_neural(d, frozen["hashes"])
    recipes = frozen["recipes"]
    raw = raw_predictions(model, d.select, neural["select"] if neural else None)
    all_scores = {name: score(d._selection_labels, configured(raw, rec)) for name, rec in recipes.items()}
    selected = {}
    for family in ("control","own"):
        pool = [name for name, rec in recipes.items() if rec["family"] == family]
        best = max(all_scores[name] for name in pool)
        tied = [name for name in pool if best - all_scores[name] <= frozen["tie_tolerance"]]
        selected[family] = min(tied, key=lambda n:(frozen["latency_ms"][n],"with" in recipes[n],n))
    raw = raw_predictions(model, d.test, neural["test"] if neural else None)
    row_keys = list(map(key, d.test))
    path_pred = RESULTS / "predictions.json"
    median_words = int(np.median([len(text.split()) for text in d.fit]))
    slices = evidence_slices(model.evidence.transform(d.test))
    word_counts = np.array([len(text.split()) for text in d.test])
    slices["short texts"] = word_counts <= median_words
    slices["longer texts"] = word_counts > median_words
    write_json(path_pred, dict(row_keys=row_keys,
                              predictions={name:configured(raw, rec).argmax(axis=1).tolist()
                                           for name, rec in recipes.items()},
                              slices={name:mask.tolist() for name, mask in slices.items()},
                              short_cutoff_words=median_words))
    write_json(RESULTS / "selection.json", dict(
        selected=selected, scores=all_scores, freeze_sha256=file_hash(path),
        predictions_sha256=file_hash(path_pred),
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("fit","freeze","select"))
    args = ap.parse_args()
    if args.stage == "fit":
        d = load()
        if (RESULTS / "freeze.json").exists():
            raise FileExistsError("Already frozen")
        WORK.mkdir(exist_ok=True)
        started = perf_counter()
        model = Linear.train(d.train, d.y_train)
        joblib.dump(model, CHECKPOINT, compress=3)
        _, scores = recipes_for(d, model)
        write_json(WORK/"fit_preview.json", dict(audit=d.audit, scores=scores, seconds=perf_counter()-started))
        print(json.dumps(scores, indent=2))
    elif args.stage == "freeze":
        freeze(load())
    else:
        select_predict()
