"""One fixed follow-up candidate, sealed before archival scoring."""
import argparse

import joblib
import numpy as np

from data import LANGS, ROOT, file_hash, key, load
from experiment import read_json, verify_hashes, write_json
from round2.dev import OUT, apply_recipe, evaluate_dev, fit_recipe, read_dev, text_features

WORK = ROOT/"work"
RELEASE = ROOT/"results"/"round2"
LOCKED = RELEASE/"selection.json"
BLIND = RELEASE/"predictions.json"
SCORE = RELEASE/"metrics.json"
HISTORICAL = 0.5854


def complexity(recipe):
    models = len({recipe.get("anchor"), *recipe["sources"]})
    mode = recipe["mode"]
    if mode == "offsets":
        parameters = 7
    elif mode == "language_mix":
        parameters = 10
    elif mode == "common_gate":
        parameters = 7 + len(recipe["languages"])*(2*len(recipe["sources"])+6)
    else:
        parameters = 9*(2*len(recipe["sources"])+5)
    return models, parameters


def pick(report):
    result = report["results"]
    controls = report["controls"]
    viable = [
        name for name,row in result.items()
        if row["delta_to_v1"] > 0.005
        and row["fit_to_select_f1"] >= controls["v1_control"]["select_f1"]-0.02
    ]
    if not viable:
        raise ValueError("No development candidate meets the predeclared evaluation gate")
    best = max(result[name]["oof_f1"] for name in viable)
    return min((name for name in viable if best-result[name]["oof_f1"] <= 0.001),
               key=lambda n:(*complexity(report["recipes"][n]),n))


def manifest_paths(names):
    paths = [ROOT / f for f in ("data.py","experiment.py","models.py","evaluate.py",
               "round2/dev.py","round2/evaluation.py","round2/resume_experts.py","round2/mdeberta.py",
               "round2/PROTOCOL.md","round2/lexical.py","experts.py","neural.py")]
    paths += [WORK/"linear.joblib",ROOT/"results"/"freeze.json"]
    if any(n in ("H1m","B1") for n in names):
        paths += [WORK/"neural.npz",WORK/"neural.json"]
    if any(n=="B2-6" or n.startswith("expert-resume") for n in names):
        paths += [WORK/"experts-6.npz",WORK/"experts-6.json"]
    if "expert-resume" in names:
        paths += [OUT/"dev-expert-resume.npz",OUT/"dev-expert-resume.json"]
        paths += [p for d in ("router",*LANGS) for p in (WORK/d).iterdir() if p.is_file()]
        for lang in LANGS:
            meta = OUT/"resumed"/f"{lang}.json"
            trained = read_json(meta)
            path = ROOT/trained["path"]
            if file_hash(path) != trained["sha256"]:
                raise ValueError(f"Checkpoint drift for {lang}")
            paths.extend((meta,path))
    if "lexical-certainty" in names:
        paths += [OUT/f for f in ("lexical-certainty.joblib","lexical-certainty.json","dev-lexical-certainty.npz")]
    for name in names:
        if name.startswith("deberta-"):
            paths.extend(OUT/f for f in (f"{name}.pt",f"{name}.json",f"dev-{name}.npz"))
    return {str(p.relative_to(ROOT)):file_hash(p) for p in dict.fromkeys(paths)}


def select():
    if LOCKED.exists():
        raise FileExistsError(LOCKED)
    corpus = load(unlock_selection=True)
    raw = read_dev(corpus)
    report = evaluate_dev(corpus,raw)
    name = pick(report)
    tr_y = np.r_[corpus.y_fit,corpus._selection_labels]
    recipe = fit_recipe(report["recipes"][name],raw,text_features(corpus.fit+corpus.select),tr_y)
    sources = set(recipe["sources"])|{recipe["anchor"]}
    locked = dict(name=name,recipe=recipe,dev=report["results"][name],baseline_dev=report["controls"],
                  test_order_sha256=corpus.audit["test_sha256"], hashes=manifest_paths(sorted(sources)),
                  previous_known_test=dict(control=0.5700973050790902,own=0.5697945754910761))
    write_json(RELEASE/"development.json",report)
    write_json(LOCKED,locked)
    print(name,locked["dev"],file_hash(LOCKED),flush=True)


def compute_predictions(name, texts, raw, device):
    if name == "lexical-certainty":
        from round2.lexical import predict
        return predict(joblib.load(OUT/f"{name}.joblib"),texts)
    if name == "expert-resume":
        import torch
        from experts import logits, model_and_tokenizer, softmax

        # The first-run router is reused. Start from its archived unlabeled routing outputs.
        route = raw["B2-6"].reshape(-1,3,3).sum(2).argmax(1)
        p = np.zeros((len(texts),9))
        for lang_idx,lang in enumerate(LANGS):
            rows = np.flatnonzero(route==lang_idx)
            if not len(rows):
                continue
            model, tokens = model_and_tokenizer(lang,device,classification=True)
            meta = read_json(OUT/"resumed"/f"{lang}.json")
            model.load_state_dict(torch.load(ROOT/meta["path"],map_location="cpu",weights_only=True))
            p[rows,lang_idx*3:lang_idx*3+3] = softmax(logits(model,tokens,[texts[i] for i in rows],device))
            del model
            if device == "mps":
                torch.mps.empty_cache()
        return p
    if name.startswith("deberta-"):
        from round2.mdeberta import load_layers, make_model, predict, snapshot
        data = read_json(OUT/f"{name}.json")
        for filename,digest in data["snapshot_manifest"].items():
            if file_hash(snapshot()/filename) != digest:
                raise ValueError(f"mDeBERTa snapshot drift: {filename}")
        model, tokenizer = make_model(device)
        load_layers(model,OUT/f"{name}.pt")
        return predict(model,tokenizer,texts,device)
    raise ValueError(f"Unknown model: {name}")


def audit_dev(device):
    locked = read_json(LOCKED)
    verify_hashes(locked["hashes"])
    corpus = load(unlock_selection=True)
    old = read_dev(corpus)
    recipe = locked["recipe"]
    names = {recipe["anchor"],*recipe["sources"]}
    texts = corpus.fit+corpus.select
    # Compare using the original block batching, including boundaries between dev halves.
    fresh = {}
    if names & {"NB","B0","H1","H2"}:
        model = joblib.load(WORK/"linear.joblib")
        fresh.update({n:model.predict(texts,n) for n in names & {"NB","B0","H1","H2"}})
    if names & {"B1","H1m"}:
        from neural import Runtime
        model = Runtime(WORK/"mbert-bundle",device)
        for part in ("fit","select"):
            p = model.predict(getattr(corpus,part),names=sorted(names & {"B1","H1m"}))
            for n,value in p.items():
                fresh[n] = np.vstack([fresh[n],value]) if n in fresh else value
        del model
    if names & {"B2-6","expert-resume"}:
        from experts import Runtime
        model = Runtime(WORK/"experts-bundle",device)
        fresh["B2-6"] = np.vstack([model.predict(getattr(corpus,part),6) for part in ("fit","select")])
        del model
    for name in sorted(names-fresh.keys()):
        parts = []
        start = 0
        for part in ("fit","select"):
            part_texts = getattr(corpus,part)
            stop = start+len(part_texts)
            inputs = {n:p[start:stop] for n,p in fresh.items()}
            parts.append(compute_predictions(name,part_texts,inputs,device))
            start = stop
        fresh[name] = np.vstack(parts)
    deltas = {n:float(np.max(np.abs(old[n]-p))) for n,p in fresh.items()}
    for n in names:
        np.testing.assert_allclose(fresh[n],old[n],atol=5e-5,rtol=5e-5,err_msg=n)
    features = text_features(texts)
    cached = apply_recipe(recipe,old,features).argmax(1)
    replayed = apply_recipe(recipe,fresh,features).argmax(1)
    np.testing.assert_array_equal(replayed,cached)
    write_json(RELEASE/"dev_replay.json",dict(selection_sha256=file_hash(LOCKED),rows=len(texts),
                                             matched_labels=len(texts),max_abs_delta=deltas,device=device))
    print("Development replay",len(texts),deltas,flush=True)


def blind(device):
    locked = read_json(LOCKED)
    verify_hashes(locked["hashes"])
    review = read_json(RELEASE/"dev_replay.json")
    if (review["selection_sha256"] != file_hash(LOCKED)
            or review["device"] != device
            or review["rows"] != 2579 or review["matched_labels"] != review["rows"]):
        raise ValueError("Development replay does not cover this frozen candidate and device")
    if BLIND.exists():
        raise FileExistsError(BLIND)
    corpus = load()
    if corpus.audit["test_sha256"] != locked["test_order_sha256"]:
        raise ValueError("Test order differs from frozen manifest")
    recipe = locked["recipe"]
    names = {recipe["anchor"],*recipe["sources"]}
    raw = {}
    if names & {"NB","B0","H1","H2"}:
        model = joblib.load(WORK/"linear.joblib")
        raw.update({n:model.predict(corpus.test,n) for n in names & {"NB","B0","H1","H2"}})
    if names & {"B1","H1m"}:
        with np.load(WORK/"neural.npz",allow_pickle=False) as archive:
            raw.update({n:archive[f"test_{n}"] for n in names & {"B1","H1m"}})
    if names & {"B2-6","expert-resume"}:
        with np.load(WORK/"experts-6.npz",allow_pickle=False) as archive:
            raw["B2-6"] = archive["test_B2-6"]
    for name in sorted(names-raw.keys()):
        raw[name] = compute_predictions(name,corpus.test,raw,device)
    p = apply_recipe(recipe,raw,text_features(corpus.test))
    if (p.shape != (1290,9) or not np.isfinite(p).all()
            or np.any(p<0) or not np.allclose(p.sum(1),1,atol=2e-6,rtol=0)):
        raise ValueError("Invalid blind probability rows")
    write_json(BLIND,dict(selection_sha256=file_hash(LOCKED),
               row_keys=[key(t) for t in corpus.test], predictions=p.argmax(1).tolist()))
    print("Predictions",file_hash(BLIND))


def score(reproduce=False):
    from evaluate import reference, stratified_ci, summarize

    locked, pred = read_json(LOCKED),read_json(BLIND)
    signoff = read_json(RELEASE/"pretest_review.json")
    if (signoff.get("verdict") != "APPROVED" or
            pred["selection_sha256"] != file_hash(LOCKED) or
            signoff["selection_sha256"] != file_hash(LOCKED) or
            signoff["predictions_sha256"] != file_hash(BLIND)):
        raise ValueError("Missing or stale independent approval")
    if reproduce:
        previous = read_json(SCORE)
    else:
        verify_hashes(locked["hashes"])
    d = load()
    keys = [key(t) for t in d.test]
    if keys != pred["row_keys"] or d.audit["test_sha256"] != locked["test_order_sha256"]:
        raise ValueError("Blind rows differ from official order")
    prior = read_json(ROOT/"results"/"predictions.json")
    prior_select = read_json(ROOT/"results"/"selection.json")
    if (prior["row_keys"] != keys or
            prior_select["predictions_sha256"] != file_hash(ROOT/"results"/"predictions.json")):
        raise ValueError("First round prediction order or provenance differs")
    before = np.asarray(prior["predictions"][prior_select["selected"]["control"]])
    predicted = np.asarray(pred["predictions"])
    if (predicted.shape != (1290,) or not np.issubdtype(predicted.dtype,np.integer)
            or not np.isin(predicted,np.arange(9)).all()):
        raise ValueError("Invalid blind labels")
    if not reproduce:
        if SCORE.exists():
            raise FileExistsError(SCORE)
        gate = RELEASE/"score.lock"
        seal = f"{file_hash(LOCKED)} {file_hash(BLIND)}"
        try:
            with gate.open("x") as stream:
                stream.write(seal+"\n")
        except FileExistsError:
            if gate.read_text().strip() != seal:
                raise ValueError("Score lock belongs to a different candidate")
    y, audit = reference(d.test)
    row = summarize(y,predicted)
    first = summarize(y,before)["macro_f1"]
    result = dict(name=locked["name"],reference=audit,model=row,
                  first_control=first,historical_reference=HISTORICAL,
                  delta_to_first_control=row["macro_f1"]-first,
                  delta_to_historical=row["macro_f1"]-HISTORICAL,
                  exceeds_reference_4dp=round(row["macro_f1"],4)>HISTORICAL,
                  ci95_delta_to_v1=stratified_ci(y,before,predicted,10000,2026),
                  retrospective=True)
    if reproduce:
        if result != previous:
            raise ValueError("Follow-up metrics do not reproduce")
    else:
        write_json(SCORE,result)
    print(row["macro_f1"],result["ci95_delta_to_v1"],result["exceeds_reference_4dp"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("select","audit-dev","blind","score","reproduce"))
    cli.add_argument("--device",choices=("cpu","mps"),default="mps")
    opt = cli.parse_args()
    if opt.stage=="select":
        select()
    elif opt.stage=="audit-dev":
        audit_dev(opt.device)
    elif opt.stage=="blind":
        blind(opt.device)
    else:
        score(reproduce=opt.stage=="reproduce")
