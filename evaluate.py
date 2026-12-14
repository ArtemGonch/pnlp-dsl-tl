"""Evaluate sealed predictions against the author-archived gold, once."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from data import COMMON, GOLD_PIN, LABELS, LANGS, REGIONAL, ROOT, digest, file_hash, key, load, parse_tsv, source
from experiment import CHECKPOINT, RESULTS, WORK, configured, raw_predictions, read_json, verify_hashes, write_json

GOLD = "Test-DSL-TL/DSL-TL-Gold.tsv"


def reference(texts):
    raw = source(GOLD, GOLD_PIN)
    header, *rows = parse_tsv(raw)
    if header != ["sentence", "label"] or len(rows) != len(texts):
        raise ValueError("Missing or unexpected archive gold")
    if [text for text, _ in rows] != texts:
        raise ValueError("Archive is not aligned exactly by official test order")
    y = np.array([LABELS.index(label.upper()) for _, label in rows])
    features = defaultdict(set)
    for lang in LANGS:
        path = f"Features-DSL-TL/{lang}-Features/{lang}_withFeatures.tsv"
        for row in parse_tsv(source(path)):
            if len(row) == 4 and row[-1].upper() in LABELS:
                features[row[1]].add(row[-1].upper())
    annotation_matches = sum(features[text] == {LABELS[label]} for text, label in zip(texts,y,strict=True))
    audit = dict(revision=GOLD_PIN, source_sha256=digest(raw), rows=len(rows), exact_test_order=True,
                 independent_annotation_exact_matches=annotation_matches,
                 supports=np.bincount(y,minlength=9).tolist(),
                 source="Archive file DSL-TL-Gold.tsv added by an organizer; no published scoring checksum")
    return y, audit


def f1_cm(matrix):
    support = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    denom = support + predicted
    return np.divide(2 * np.diagonal(matrix,axis1=-2,axis2=-1), denom,
                     out=np.zeros_like(denom,dtype=float), where=denom != 0)


def stratified_ci(y, control, own, draws, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(0, draws, 200):
        batch = min(200, draws-len(scores)*200)
        sampled = np.concatenate([
            rng.choice(group,(batch,len(group)),replace=True)
            for label in range(9) if len(group := np.flatnonzero(y==label))
        ],axis=1)
        offsets = 81*np.arange(batch)[:,None]
        f1s = []
        for pred in (control,own):
            cells = offsets + 9*y[sampled] + pred[sampled]
            matrices = np.bincount(cells.ravel(),minlength=batch*81).reshape(-1,9,9)
            f1s.append(f1_cm(matrices).mean(axis=1))
        scores.append(f1s[1]-f1s[0])
    return np.quantile(np.concatenate(scores), [0.025,0.975]).tolist()


def summarize(y, pred):
    if len(pred) != len(y) or not np.isin(pred, np.arange(9)).all():
        raise ValueError("Invalid prediction labels or prediction length")
    matrix = confusion_matrix(y,pred,labels=range(9))
    by_label = f1_cm(matrix)
    macro = f1_score(y,pred,labels=range(9),average="macro",zero_division=0)
    if not np.isclose(macro,by_label.mean(),atol=1e-14,rtol=0):
        raise ValueError("Scorers disagree")
    return dict(macro_f1=macro, accuracy=float((pred==y).mean()),
                language_errors=int(np.sum(y//3!=pred//3)),
                common_macro_f1=float(by_label[list(COMMON)].mean()),
                regional_macro_f1=float(by_label[list(REGIONAL)].mean()),
                classes=classification_report(y,pred,labels=range(9),target_names=LABELS,
                                              zero_division=0, output_dict=True),
                confusion=matrix.tolist())


def evaluate(d, frozen, selection, predictions):
    if predictions["row_keys"] != list(map(key,d.test)):
        raise ValueError("Test order differs from frozen prediction order")
    y, audit = reference(d.test)
    labels = {name:np.asarray(p) for name,p in predictions["predictions"].items()}
    summaries = {name:summarize(y,pred) for name,pred in labels.items()}
    select = selection["selected"]
    control, own = labels[select["control"]], labels[select["own"]]
    disagree = control != own
    pairs = dict(H1=("B0","H1"), H2=("H1","H2"), H2_char=("H2-no-char","H2"),
                 H2_word=("H2-no-word","H2"))
    if "B1" in labels:
        pairs["H1m"] = ("B1","H1m")
    for name, rec in frozen["recipes"].items():
        if name.endswith("+shift"):
            pairs[name] = (rec["base"],name)
        if "with" in rec:
            pairs[name+"_vs_own"] = (rec["parent_name"],name)
            pairs[name+"_vs_control"] = (rec["control_name"],name)
    contrasts = {}
    slices = {name:np.asarray(mask,dtype=bool) for name,mask in predictions["slices"].items()}
    for name, (left,right) in pairs.items():
        a,b = labels[left],labels[right]
        cases = a!=b
        contrasts[name] = dict(models=[left,right],
                               delta=summaries[right]["macro_f1"]-summaries[left]["macro_f1"],
                               disagreed=int(cases.sum()), gained=int(np.sum(cases&(b==y))),
                               lost=int(np.sum(cases&(a==y))))
        if name == "H2":
            contrasts[name]["short_cutoff_words"] = predictions["short_cutoff_words"]
            contrasts[name]["slices"] = {
                n: dict(n=int(m.sum()), left_correct=int(np.sum(m & (a==y))),
                        right_correct=int(np.sum(m & (b==y))))
                for n,m in slices.items()
            }
    examples = []
    for outcome, mask in [("исправление",(own==y)&(control!=y)),("новая ошибка",(own!=y)&(control==y))]:
        for i in np.flatnonzero(mask)[:3]:
            examples.append(dict(outcome=outcome, row=int(i+1), sha256=predictions["row_keys"][i],
                                 label=LABELS[y[i]], own=LABELS[own[i]], control=LABELS[control[i]]))
    return dict(
        reference=audit, selection=select, by_model=summaries, contrasts=contrasts, examples=examples,
        primary=dict(delta=summaries[select["own"]]["macro_f1"]-summaries[select["control"]]["macro_f1"],
                     ci95=stratified_ci(y,control,own,frozen["paired_draws"],frozen["bootstrap_seed"]),
                     disagreements=int(disagree.sum()), gained=int(np.sum(disagree&(own==y))),
                     lost=int(np.sum(disagree&(control==y)))),
    )


def main(stage):
    lock = RESULTS / "freeze.json"
    frozen = read_json(lock)
    selection_path = RESULTS/"selection.json"
    selection = read_json(selection_path)
    pred_path = RESULTS/"predictions.json"
    if (selection["freeze_sha256"] != file_hash(lock)
            or selection["predictions_sha256"] != file_hash(pred_path)):
        raise ValueError("Selection inputs changed")
    predictions = read_json(pred_path)
    d = load()
    if frozen["corpus"] != d.audit:
        raise ValueError("Corpus changed after freeze")
    final_path = RESULTS / "metrics.json"
    review = read_json(RESULTS / "pretest_review.json")
    if review["selection_sha256"] != file_hash(selection_path):
        raise ValueError("Independent signoff did not cover sealed selection")
    if stage == "score":
        verify_hashes(frozen["hashes"])
        with (RESULTS / "score.lock").open("x") as lock:
            lock.write(file_hash(selection_path)+"\n")
    else:
        previous = read_json(final_path)
        verify_hashes({k:v for k,v in frozen["hashes"].items()
                       if not k.startswith("work/") or
                       stage=="reproduce-model" and k==str(CHECKPOINT.relative_to(ROOT))})
    results = evaluate(d,frozen,selection,predictions)
    if stage == "score":
        write_json(final_path,dict(results, timestamp=datetime.now(timezone.utc).isoformat()))
        print(json_summary(results))
    else:
        previous.pop("timestamp")
        if previous != results:
            raise ValueError("Reproduction metrics differ")
        print("All saved predictions reproduce the full metrics JSON.")
        if stage == "reproduce-model":
            model = joblib.load(CHECKPOINT)
            raw = raw_predictions(model,d.test)
            checked = []
            for name, rec in frozen["recipes"].items():
                sources = {rec["base"]} | ({rec["with"]["base"]} if "with" in rec else set())
                if sources <= raw.keys():
                    rerun = configured(raw,rec).argmax(axis=1).tolist()
                    if rerun != predictions["predictions"][name]:
                        raise ValueError(f"{name} checkpoint did not reproduce labels")
                    checked.append(name)
            print(f"CPU checkpoint reproduced all {len(checked)} CPU recipes: {', '.join(checked)}")


def json_summary(results):
    import json
    selected = results["selection"]
    return json.dumps(dict(selected=selected, reference=results["reference"],
                           scores={name: row["macro_f1"] for name,row in results["by_model"].items()},
                           primary=results["primary"]), indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","reproduce","reproduce-model"))
    main(cli.parse_args().stage)
