"""Evaluate calibration and mixtures using labeled development data only."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import ROOT, file_hash, key, load
from experiment import read_json, score, verify_hashes, write_json

OUT = ROOT / "work" / "round2"
EPS = 1e-8


def read_dev(corpus):
    if corpus._selection_labels is None:
        raise ValueError("Both development halves are required")
    path = ROOT / "work/linear.joblib"
    frozen = read_json(ROOT/"results"/"freeze.json")
    if file_hash(path) != frozen["hashes"]["work/linear.joblib"]:
        raise ValueError("First-round linear checkpoint differs from the freeze")
    model = joblib.load(path)
    parts = {part: model.predict(getattr(corpus, part)) for part in ("fit", "select")}
    for filename, names in (("neural",("B1","H1m")),("experts-6",("B2-6",))):
        path = ROOT/"work"/f"{filename}.npz"
        sidecar = path.with_suffix(".json")
        for artifact in (path,sidecar):
            if file_hash(artifact) != frozen["hashes"][str(artifact.relative_to(ROOT))]:
                raise ValueError(f"{artifact.name} differs from first-round freeze")
        manifest = read_json(sidecar)
        verify_hashes(manifest["inputs"])
        if file_hash(path) != manifest["array_sha256"]:
            raise ValueError(f"{filename} array digest does not match")
        with np.load(path,allow_pickle=False) as archive:
            for part in parts:
                if manifest["rows"][part] != corpus.audit[f"{part}_sha256"]:
                    raise ValueError(f"{part} digest does not match")
                for name in names:
                    parts[part][name] = archive[f"{part}_{name}"]
    for name in ("expert-resume","deberta-71","lexical-certainty"):
        path = OUT/f"dev-{name}.npz"
        if not path.is_file():
            continue
        if name == "expert-resume":
            manifest = read_json(path.with_suffix(".json"))
            if (manifest["train_sha256"] != corpus.audit["train_sha256"]
                    or manifest["router_probabilities_sha256"] != file_hash(ROOT/"work"/"experts-6.npz")):
                raise ValueError("Resumed candidate routing or training manifest differs")
            for lang in ("EN","ES","PT"):
                spec = OUT/"resumed"/f"{lang}.json"
                meta = read_json(spec)
                if (file_hash(spec) != manifest["languages"][lang]
                        or file_hash(ROOT/meta["path"]) != meta["sha256"]
                        or file_hash(spec.with_suffix(".npz")) != meta["dev_predictions_sha256"]):
                    raise ValueError(f"{lang} dev predictions differ from the resumed checkpoint manifest")
        else:
            manifest = read_json(OUT/f"{name}.json")
            extension = "joblib" if name == "lexical-certainty" else "pt"
            if (file_hash(OUT/f"{name}.{extension}") != manifest["checkpoint_sha256"]
                    or manifest["train_sha256"] != corpus.audit["train_sha256"]):
                raise ValueError(f"{name} checkpoint or training manifest digest differs")
        if file_hash(path) != manifest["probabilities_sha256"]:
            raise ValueError(f"{name} dev probability hash differs")
        with np.load(path, allow_pickle=False) as archive:
            for part in parts:
                expected = corpus.audit[f"{part}_sha256"]
                p = archive[f"p_{part}"]
                if (archive[f"sha_{part}"].item() != expected or p.shape != (len(getattr(corpus,part)),9)
                        or not np.isfinite(p).all() or np.any(p < 0)
                        or not np.allclose(p.sum(axis=1),1,atol=2e-6,rtol=0)):
                    raise ValueError(f"Invalid dev predictions in {path}")
                parts[part][name] = p
    if set(parts["fit"]) != set(parts["select"]):
        raise ValueError("Inconsistent dev caches")
    merged = {name:np.vstack([parts["fit"][name],parts["select"][name]]) for name in parts["fit"]}
    return merged


def conditional(p, lang):
    values = p[:,3*lang:3*lang+3]
    mass = values.sum(axis=1,keepdims=True)
    return np.divide(values,mass,out=np.full_like(values,1/3,dtype=float),where=mass>EPS)


def general_shift(p, biases):
    """Update within-language logits without altering routing probabilities."""
    blocks = p.reshape(-1,3,3)
    weighted = blocks * np.exp(np.asarray(biases).reshape(1,3,3))
    norm = weighted.sum(axis=2,keepdims=True)
    factor = np.divide(blocks.sum(axis=2,keepdims=True),norm,out=np.zeros_like(norm),where=norm>EPS)
    return (weighted*factor).reshape(-1,9)


def objective(y, p):
    return score(y,p)


def fit_offsets(p,y,regularization):
    """Small within-language offsets, selected without accessing the outer fold."""
    matrix = np.zeros((3,3))
    common = (-0.5,0,0.5,1.0,1.5,2.0,2.5)
    options = (-0.5,-0.25,0,0.25,0.5)
    matrix[:,0] = max(common,key=lambda b:(objective(y,general_shift(
        p,np.column_stack([np.full(3,b),np.zeros((3,2))]))),-abs(b)))
    center = matrix.copy()
    for _ in range(2):
        for lang in range(3):
            for cls in (0,1):
                trials = []
                for off in options:
                    value = matrix.copy()
                    value[lang,cls] = center[lang,cls]+off
                    val = objective(y,general_shift(p,value))
                    penalty = regularization*np.square(value-center).sum()
                    trials.append((val-penalty,-abs(off),value))
                matrix = max(trials,key=lambda item:item[:2])[2]
    return matrix


def anchored_mix(raw, anchor, names, weight):
    # Use a fixed router and mix probability only within each language.
    route = raw[anchor].reshape(-1,3,3).sum(axis=2)
    if not names:
        return raw[anchor]
    weight = np.broadcast_to(np.asarray(weight,dtype=float),(3,))
    return np.hstack([
        route[:,lang,None]*((1-weight[lang])*conditional(raw[anchor],lang)
                            +weight[lang]*np.mean([conditional(raw[n],lang) for n in names],axis=0))
        for lang in range(3)
    ])



def language_weights(raw,anchor,names,y):
    support = raw[anchor].reshape(-1,3,3).sum(2)
    result = []
    for lang in range(3):
        keep = (y//3 == lang) & (support[:,lang] > EPS)
        original = conditional(raw[anchor],lang)[keep]
        other = np.mean([conditional(raw[n],lang)[keep] for n in names],axis=0)
        scores = []
        for weight in (0,.15,.3,.5):
            mix = (1-weight)*original + weight*other
            value = max(f1_score(y[keep]%3,(mix*np.array([np.exp(b),1,1])).argmax(1),
                                 labels=range(3),average="macro",zero_division=0)
                        for b in (-.5,0,.5,1,1.5,2,2.5))
            scores.append((value-0.05*(weight-.15)**2,-weight,weight))
        result.append(max(scores)[2])
    return result

def text_features(texts):
    return np.array([[np.log1p(len(t.split())),np.log1p(len(t)),
                      np.log1p(sum(c.isupper() for c in t)),np.log1p(sum(c.isdigit() for c in t))]
                     for t in texts])


def stacking_features(raw, lang, names, extra):
    components = [np.log(np.clip(conditional(raw[n],lang),EPS,1)) for n in names]
    return np.column_stack([m[:,:2]-m[:,2:3] for m in components]+[extra])


def subset(raw, rows):
    return {name:p[rows] for name,p in raw.items()}


def gate_features(raw, lang, names, extra):
    p = [conditional(raw[n],lang) for n in names]
    odds = [np.log(np.clip(x[:,0],EPS,1)) - np.log(np.clip(1-x[:,0],EPS,1)) for x in p]
    country_gap = [np.abs(np.log(np.clip(x[:,1],EPS,1))-np.log(np.clip(x[:,2],EPS,1))) for x in p]
    variance = np.std([x[:,0] for x in p],axis=0)
    return np.column_stack(odds+country_gap+[variance,extra])


def numeric_state(pipe):
    scale, classifier = pipe.steps[0][1],pipe.steps[1][1]
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
                coefficients=classifier.coef_.tolist(),intercept=classifier.intercept_.tolist())


def fit_recipe(recipe,raw,features,y):
    anchor, names = recipe["anchor"],recipe["sources"]
    if recipe["mode"] in ("offsets","language_mix"):
        weight = (language_weights(raw,anchor,names,y) if recipe["mode"]=="language_mix"
                  else recipe["weight"])
        mixed = anchored_mix(raw,anchor,names,weight)
        return dict(recipe,weight=weight,offsets=fit_offsets(mixed,y,recipe["regularization"]).tolist())
    if recipe["mode"] == "common_gate":
        base = raw[anchor]
        offsets = fit_offsets(base,y,recipe["regularization"])
        gates = {}
        for lang in recipe["languages"]:
            local = y//3 == lang
            target = y[local]%3 == 0
            freq = np.bincount(target.astype(int),minlength=2)
            weight = np.sqrt(freq[0]/freq[1])
            x = gate_features(raw,lang,names,features)
            pipe = make_pipeline(StandardScaler(), LogisticRegression(
                C=recipe["c"],class_weight={False:1,True:weight},max_iter=1000))
            pipe.fit(x[local],target)
            gates[str(lang)] = numeric_state(pipe)
        return dict(recipe,offsets=offsets.tolist(),gates=gates)
    classifiers = []
    for lang in range(3):
        x = stacking_features(raw,lang,names,features)
        local = y//3 == lang
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=recipe["c"],max_iter=1000))
        pipe.fit(x[local],y[local]%3)
        classifier = pipe.steps[1][1]
        if sorted(classifier.classes_) != [0,1,2]:
            raise ValueError(f"Missing labels in language {lang}")
        classifiers.append(numeric_state(pipe))
    return dict(recipe,classifiers=classifiers)


def apply_recipe(recipe,raw,features):
    anchor,names = recipe["anchor"],recipe["sources"]
    if recipe["mode"] in ("offsets","language_mix"):
        return general_shift(anchored_mix(raw,anchor,names,recipe["weight"]),recipe["offsets"])
    if recipe["mode"] == "common_gate":
        from scipy.special import expit
        p = general_shift(raw[anchor],recipe["offsets"]).reshape(-1,3,3)
        mass = p.sum(2)
        for lid, model in recipe["gates"].items():
            lang = int(lid)
            x = gate_features(raw,lang,names,features)
            z = (x-np.asarray(model["mean"]))/np.asarray(model["scale"])
            common = expit((z@np.asarray(model["coefficients"]).T+model["intercept"])[:,0])
            country = p[:,lang,1:]
            total = country.sum(1,keepdims=True)
            ratio = np.divide(country,total,out=np.full_like(country,.5),where=total>EPS)
            p[:,lang,0] = common*mass[:,lang]
            p[:,lang,1:] = (1-common[:,None])*ratio*mass[:,lang,None]
        return p.reshape(-1,9)
    route = raw[anchor].reshape(-1,3,3).sum(2)
    result = []
    for lang, model in enumerate(recipe["classifiers"]):
        x = stacking_features(raw,lang,names,features)
        z = (x-np.asarray(model["mean"]))/np.asarray(model["scale"])
        logits = z@np.asarray(model["coefficients"]).T+model["intercept"]
        result.append(route[:,lang,None]*softmax(logits,axis=1))
    return np.hstack(result)


def evaluate_dev(corpus,raw,fold_seed=34):
    y = np.r_[corpus.y_fit,corpus._selection_labels]
    texts = corpus.fit + corpus.select
    groups = [key(t) for t in texts]
    cutoff = len(corpus.fit)
    fit, select = np.arange(cutoff), np.arange(cutoff,len(y))
    folds = list(StratifiedGroupKFold(5,shuffle=True,random_state=fold_seed).split(texts,y,groups))
    feature = text_features(texts)
    anchors = [n for n in raw if n.startswith(("B2-","expert"))]
    legacy = [n for n in ("B1","H1m") if n in raw]
    modern = [n for n in raw if n.startswith("deberta-")]
    lexical = ["lexical-certainty"] if "lexical-certainty" in raw else []
    report = {}
    recipes = {}
    for anchor in anchors:
        source_sets = {"legacy": legacy}
        if modern:
            source_sets["modern"] = modern
            source_sets["neural"] = legacy+modern
        peers = [n for n in anchors if n != anchor]
        if lexical:
            source_sets["lexical"] = lexical
            source_sets["lexical-legacy"] = lexical+legacy
            if modern:
                source_sets["lexical-modern"] = lexical+modern
        if peers:
            source_sets["experts"] = peers
            source_sets["combined"] = peers+modern
        for sources_label, sources in {"anchor":[],**source_sets}.items():
            if not sources:
                grid = (0,)
            elif sources_label == "modern":
                grid = (0.15,0.3,0.5,0.75,1)
            else:
                grid = (0.15,0.3,0.5)
            for mix_weight in grid:
                name = f"{anchor}/probabilities/{sources_label}/{mix_weight}"
                recipes[name] = dict(anchor=anchor,sources=sources,weight=mix_weight,
                                     mode="offsets",regularization=0.005)
            if sources_label in ("lexical","lexical-legacy","lexical-modern","combined","neural"):
                name = f"{anchor}/probabilities-by-language/{sources_label}"
                recipes[name] = dict(anchor=anchor,sources=sources,
                                     mode="language_mix",regularization=0.005)
        for label, group in (("neural",[anchor,*legacy,*modern]),
                             ("all",sorted(raw))):
            sources = list(dict.fromkeys([anchor,*group]))
            for c in (0.03,0.3):
                name = f"{anchor}/stack/{label}/{c}"
                recipes[name] = dict(anchor=anchor,sources=sources,c=c,mode="stack")
        for languages in ([2],[0,1,2]):
            name = f"{anchor}/common-gate/{'-'.join(map(str,languages))}"
            recipes[name] = dict(anchor=anchor,sources=list(dict.fromkeys([anchor,*legacy,*modern])),
                                 mode="common_gate",languages=languages,c=0.1,regularization=0.005)
    from models import common_shift
    base = common_shift(raw["B2-6"],1)
    for name, recipe in recipes.items():
        oof = np.zeros((len(y),9))

        def predict(tr,ho):
            fitted = fit_recipe(recipe,subset(raw,tr),feature[tr],y[tr])
            return apply_recipe(fitted,subset(raw,ho),feature[ho])

        for tr,ho in folds:
            oof[ho] = predict(tr,ho)
        hold = predict(fit,select)
        compared = raw[recipe["anchor"]]
        report[name] = dict(oof_f1=objective(y,oof),fit_to_select_f1=objective(y[select],hold),
                            per_fold_f1=[objective(y[ho],oof[ho]) for _,ho in folds],
                            per_class_oof_f1=f1_score(y,oof.argmax(1),labels=range(9),average=None,
                                                      zero_division=0).tolist(),
                            delta_to_same_anchor_raw=objective(y,oof)-objective(y,compared),
                            delta_to_v1=objective(y,oof)-objective(y,base))
    controls = {name:dict(pooled_f1=objective(y,p),select_f1=objective(y[select],p[select]),
                          per_class_f1=f1_score(y,p.argmax(1),labels=range(9),average=None,
                                                zero_division=0).tolist())
                for name,p in dict(raw,**{"v1_control":base}).items()}
    return {"recipes":recipes,"results":report,"controls":controls,"development_rows":len(y),
            "fold_seed":fold_seed,"test_evaluated":False}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT/"calibration_dev.json")
    parser.add_argument("--fold-seed",type=int,default=34)
    args = parser.parse_args()
    corpus = load(unlock_selection=True)
    result = evaluate_dev(corpus,read_dev(corpus),args.fold_seed)
    write_json(args.out,result)
    for name, row in sorted(result["results"].items(),key=lambda x:-x[1]["oof_f1"])[:12]:
        print(f"{row['oof_f1']:.5f}  {row['fit_to_select_f1']:.5f}  {name}")


if __name__ == "__main__":
    main()
