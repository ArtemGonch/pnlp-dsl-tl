"""Continue the first round's checkpoints using development data only."""
import argparse
import gc
import shutil
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F

from data import LANGS, ROOT, file_hash, load
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, softmax
from neural import tokens_for
from round2.dev import OUT

WORK = ROOT / "work"
FIRST = WORK / "experts-bundle"
SECOND = OUT / "resumed"


def fit_score(y, raw):
    best = -1.0
    for b in (-0.5, 0, 0.5, 1, 1.5, 2):
        pred = (raw + np.array([b,0,0])).argmax(axis=1)
        best = max(best, f1_score(y,pred,average="macro",labels=range(3),zero_division=0))
    return best


def resume_one(corpus, lang, device, ceiling, micro):
    idx = LANGS.index(lang)
    model, tokenizer = model_and_tokenizer(lang,device,classification=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-6,weight_decay=1e-6)
    train = np.flatnonzero(corpus.y_train//3==idx)
    fit = np.flatnonzero(corpus.y_fit//3==idx)
    train_texts = [corpus.train[i] for i in train]
    train_labels = corpus.y_train[train]%3
    fit_texts = [corpus.fit[i] for i in fit]
    fit_labels = corpus.y_fit[fit]%3
    orig = FIRST/f"{lang}-best6.pt"
    model.load_state_dict(torch.load(orig,map_location="cpu",weights_only=True))
    best = fit_score(fit_labels,logits(model,tokenizer,fit_texts,device))
    rng = np.random.default_rng(17)
    checkpoint = WORK/f"{lang}-epoch6.pt"
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    if device == "mps":
        torch.mps.set_rng_state(state["mps_rng"])
    del state
    best_path = orig
    best_epoch = 6
    logs = []
    for epoch in range(7,ceiling+1):
        start = perf_counter()
        order = rng.permutation(len(train))
        model.train()
        for pos in range(0,len(order),8):
            rows = order[pos:pos+8]
            optimizer.zero_grad(set_to_none=True)
            for start_row in range(0,len(rows),micro):
                indices = rows[start_row:start_row+micro]
                x = tokens_for(tokenizer,[train_texts[i] for i in indices],device)
                y = torch.tensor(train_labels[indices],device=device)
                loss = F.cross_entropy(model(**x).logits,y,reduction="sum")/len(rows)
                loss.backward()
            optimizer.step()
        val = fit_score(fit_labels,logits(model,tokenizer,fit_texts,device))
        elapsed = perf_counter()-start
        row = dict(epoch=epoch,calibrated_fit_f1=val,seconds=elapsed)
        logs.append(row)
        print(lang,row,flush=True)
        if val > best:
            if shutil.disk_usage(ROOT).free < 2 * 1024**3:
                raise RuntimeError("Insufficient free disk for the next checkpoint")
            best,best_epoch = val,epoch
            best_path = SECOND/f"{lang}.pt"
            temp = best_path.with_suffix(".tmp")
            torch.save(model.state_dict(),temp)
            temp.replace(best_path)
    write_json(SECOND/f"{lang}.json",dict(epoch=best_epoch,score=best,
               path=str(best_path.relative_to(ROOT)),sha256=file_hash(best_path),
               resumed_from=file_hash(checkpoint),runs=logs))
    model.load_state_dict(torch.load(best_path,map_location="cpu",weights_only=True))
    export_language(corpus,lang,model,tokenizer,device)
    del model, optimizer
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()



def export_language(corpus, lang, model, tokenizer, device):
    idx = LANGS.index(lang)
    with np.load(WORK/"experts-6.npz",allow_pickle=False) as archive:
        arrays = {}
        for part in ("fit","select"):
            routes = archive[f"{part}_B2-6"].reshape(-1,3,3).sum(2).argmax(1)
            texts = getattr(corpus,part)
            rows = np.flatnonzero(routes==idx)
            outputs = logits(model,tokenizer,[texts[i] for i in rows],device)
            p = np.zeros((len(texts),9))
            p[rows,idx*3:idx*3+3] = softmax(outputs)
            arrays[f"p_{part}"] = p
    np.savez(SECOND/f"{lang}.npz",**arrays)


def reconcile(corpus,lang,device):
    idx = LANGS.index(lang)
    metadata_path = SECOND/f"{lang}.json"
    meta = read_json(metadata_path)
    chosen = ROOT/meta["path"]
    if chosen == FIRST/f"{lang}-best6.pt":
        original = read_json(FIRST/"training-6.json")["runs"][lang]
        meta["epoch"] = max(original,key=lambda row:row["fit_macro_f1"])["epoch"]
    model, tokenizer = model_and_tokenizer(lang,device,classification=True)
    checkpoint = WORK/f"{lang}-epoch6.pt"
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    del state
    where = np.flatnonzero(corpus.y_fit//3==idx)
    result = logits(model,tokenizer,[corpus.fit[i] for i in where],device)
    val = fit_score(corpus.y_fit[where]%3,result)
    meta["actual_epoch6_fit_f1"] = val
    if val > meta["score"]:
        chosen = SECOND/f"{lang}.pt"
        temp = chosen.with_suffix(".tmp")
        torch.save(model.state_dict(),temp)
        temp.replace(chosen)
        meta.update(path=str(chosen.relative_to(ROOT)),sha256=file_hash(chosen),epoch=6,score=val)
    else:
        model.load_state_dict(torch.load(chosen,map_location="cpu",weights_only=True))
    export_language(corpus,lang,model,tokenizer,device)
    meta["dev_predictions_sha256"] = file_hash(SECOND/f"{lang}.npz")
    write_json(metadata_path,meta)
    print(lang,"reconciled",meta["epoch"],meta["score"],flush=True)
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    parser.add_argument("--ceiling",type=int,choices=(8,10,12),default=10)
    parser.add_argument("--language",choices=LANGS,action="append")
    parser.add_argument("--micro",type=int,choices=(2,4,8),default=8)
    parser.add_argument("--reconcile",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    SECOND.mkdir(parents=True,exist_ok=True)
    corpus = load()
    for lang in args.language or LANGS:
        if args.reconcile:
            reconcile(corpus,lang,args.device)
        else:
            resume_one(corpus,lang,args.device,args.ceiling,args.micro)
    if all((SECOND/f"{lang}.npz").is_file() for lang in LANGS):
        output = {}
        for part in ("fit","select"):
            parts = []
            for lang in LANGS:
                with np.load(SECOND/f"{lang}.npz",allow_pickle=False) as archive:
                    parts.append(archive[f"p_{part}"])
            output[f"p_{part}"] = np.sum(parts,axis=0)
            output[f"sha_{part}"] = corpus.audit[f"{part}_sha256"]
        target = OUT/"dev-expert-resume.npz"
        np.savez(target,**output)
        if args.reconcile:
            write_json(target.with_suffix(".json"),dict(
                probabilities_sha256=file_hash(target),train_sha256=corpus.audit["train_sha256"],
                languages={lang:file_hash(SECOND/f"{lang}.json") for lang in LANGS},
                router_probabilities_sha256=file_hash(WORK/"experts-6.npz"),
            ))


if __name__ == "__main__":
    main()
