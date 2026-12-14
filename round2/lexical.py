"""Cross-fitted lexical certainty for the common-versus-regional decision."""
from pathlib import Path
import re

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion

from data import ROOT, file_hash, key, load
from experiment import write_json
from round2.dev import OUT

TAG = "lexical-certainty"
TOKEN = re.compile(r"(?u)\b\w+\b")


def lr(c=1):
    return LogisticRegression(C=c,max_iter=400,tol=1e-5,random_state=51)


def scale_country(x,y):
    # Smoothed conditional word/character log ratios, independent of class-size imbalance.
    totals = [np.asarray(x[y==cls].sum(0)).ravel()+0.1 for cls in (1,2)]
    a,b = [v/v.sum() for v in totals]
    weight = np.log(b/a)
    return weight, lr().fit(x.multiply(weight),y-1)


def country_logits(country,x):
    weight,model = country
    return model.decision_function(x.multiply(weight))


def gate_matrix(x,margin,texts):
    extra = np.column_stack([margin,np.abs(margin),np.log1p([len(t.split()) for t in texts])*.25])
    return sparse.hstack([x,extra],format="csr")


def fit(train,y):
    vectorizer = FeatureUnion([
        ("char",TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3)),
        ("word",TfidfVectorizer(token_pattern=TOKEN.pattern,ngram_range=(1,2),min_df=2)),
    ])
    x = vectorizer.fit_transform(train).tocsr()
    router = lr().fit(x,y//3)
    heads = []
    for lang in range(3):
        part = y//3 == lang
        texts = np.asarray(train)[part]
        local_x, local_y = x[part],y[part]%3
        groups = [key(t) for t in texts]
        folds = StratifiedGroupKFold(5,shuffle=True,random_state=232).split(texts,local_y,groups)
        oof = np.zeros(len(texts))
        for tr,held in folds:
            tr = tr[local_y[tr]!=0]
            model = scale_country(local_x[tr],local_y[tr])
            oof[held] = country_logits(model,local_x[held])
        gate = lr().fit(gate_matrix(local_x,oof,texts),local_y==0)
        regional = local_y!=0
        country = scale_country(local_x[regional],local_y[regional])
        heads.append((gate,country))
    return dict(vectorizer=vectorizer,router=router,heads=heads)


def predict(model,texts):
    from scipy.special import expit
    x = model["vectorizer"].transform(texts).tocsr()
    route = model["router"].predict_proba(x)
    result = []
    for i,(gate,country) in enumerate(model["heads"]):
        margin = country_logits(country,x)
        common = gate.predict_proba(gate_matrix(x,margin,texts))[:,1]
        q_country = expit(margin)
        result.append(route[:,i,None]*np.column_stack([
            common,(1-common)*(1-q_country),(1-common)*q_country
        ]))
    return np.hstack(result)


def main():
    d = load()
    OUT.mkdir(parents=True,exist_ok=True)
    artifact = OUT/f"{TAG}.joblib"
    model = fit(d.train,d.y_train)
    joblib.dump(model,artifact,compress=3)
    values = {f"p_{part}":predict(model,getattr(d,part)) for part in ("fit","select")}
    values.update({f"sha_{part}":d.audit[f"{part}_sha256"] for part in ("fit","select")})
    predictions = OUT/f"dev-{TAG}.npz"
    np.savez(predictions,**values)
    write_json(OUT/f"{TAG}.json",dict(checkpoint_sha256=file_hash(artifact),
              probabilities_sha256=file_hash(predictions),source_sha256=file_hash(Path(__file__)),
              train_sha256=d.audit["train_sha256"]))
    print("Lexical certainty development predictions saved.",flush=True)


if __name__ == "__main__":
    main()
