"""Reproduce the published router-plus-three-experts architecture on our split."""
import argparse
from collections import defaultdict
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import LANGS, ROOT, load
from experiment import save_neural, write_json
from neural import tokens_for
from snapshots import ENCODERS

WORK = ROOT/"work"
BUNDLE = WORK/"experts-bundle"
FAMILIES = (6,20)


def model_and_tokenizer(name, device, classification=False):
    model = AutoModelForSequenceClassification.from_pretrained(
        WORK/name, local_files_only=True, **({"num_labels":3} if classification else {})
    )
    tokenizer = AutoTokenizer.from_pretrained(WORK/name,local_files_only=True)
    return model.to(device), tokenizer


@torch.inference_mode()
def logits(model, tokenizer, texts, device):
    model.eval()
    return np.concatenate([model(**tokens_for(tokenizer,texts[i:i+16],device)).logits.cpu().numpy()
                           for i in range(0,len(texts),16)])


def router_indices(model):
    labels = {str(label).upper(): int(i) for i,label in model.config.id2label.items()}
    return [labels[lang] for lang in LANGS]


def softmax(values):
    exp = np.exp(values-values.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)


class Runtime:
    def __init__(self, bundle, device):
        self.device = device
        self.router, self.tokenizer = model_and_tokenizer("router",device)
        self.indices = router_indices(self.router)
        self.models = {}
        for lang in LANGS:
            model, tokens = model_and_tokenizer(lang,device,classification=True)
            self.models[lang] = (model,tokens)
        self.bundle = bundle
        self.active = None

    def predict(self, texts, epochs):
        if epochs != self.active:
            for lang,(model,_) in self.models.items():
                state = torch.load(self.bundle/f"{lang}-best{epochs}.pt",map_location="cpu",weights_only=True)
                model.load_state_dict(state)
            self.active = epochs
        langs = logits(self.router,self.tokenizer,texts,self.device)[:,self.indices].argmax(axis=1)
        p = np.zeros((len(texts),9))
        for i, lang in enumerate(LANGS):
            rows = np.flatnonzero(langs==i)
            if len(rows):
                model, tokens = self.models[lang]
                p[rows,3*i:3*i+3] = softmax(logits(model,tokens,[texts[j] for j in rows],self.device))
        return p


def train(args):
    torch.set_num_threads(4)
    if (ROOT/"results/freeze.json").exists():
        raise FileExistsError("Already frozen")
    BUNDLE.mkdir(exist_ok=True)
    corpus = load()
    logs = defaultdict(list)
    for end_epoch in (6,20):
        if end_epoch > args.epochs:
            break
        for i, lang in enumerate(LANGS):
            torch.manual_seed(17)
            model, tokenizer = model_and_tokenizer(lang,args.device,classification=True)
            opt = torch.optim.AdamW(model.parameters(),lr=1e-6,weight_decay=1e-6)
            train_idx = np.flatnonzero(corpus.y_train//3==i)
            fit_idx = np.flatnonzero(corpus.y_fit//3==i)
            checkpoint = WORK/f"{lang}-epoch6.pt"
            best_for_stage = BUNDLE/f"{lang}-best{end_epoch}.pt"
            previous = BUNDLE/f"{lang}-best6.pt"
            rng = np.random.default_rng(17)
            start_epoch, best = 1, -1
            if end_epoch == 20:
                state = torch.load(checkpoint,map_location="cpu",weights_only=True)
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                torch.set_rng_state(state["torch_rng"])
                if args.device == "mps":
                    torch.mps.set_rng_state(state["mps_rng"])
                rng.bit_generator.state = state["numpy_rng"]
                start_epoch, best = 7, state["best"]
                del state
                import shutil
                shutil.copyfile(previous,best_for_stage)
            for epoch in range(start_epoch,end_epoch+1):
                started = perf_counter()
                model.train()
                order = rng.permutation(train_idx)
                for pos in range(0,len(order),8):
                    rows = order[pos:pos+8]
                    opt.zero_grad(set_to_none=True)
                    for j in range(0,len(rows),args.micro):
                        batch = rows[j:j+args.micro]
                        x = tokens_for(tokenizer,[corpus.train[k] for k in batch],args.device)
                        target = torch.tensor(corpus.y_train[batch]%3,device=args.device)
                        (F.cross_entropy(model(**x).logits,target,reduction="sum")/len(rows)).backward()
                    opt.step()
                pred = logits(model,tokenizer,[corpus.fit[k] for k in fit_idx],args.device).argmax(axis=1)
                val = f1_score(corpus.y_fit[fit_idx]%3,pred,labels=range(3),average="macro",zero_division=0)
                info = dict(epoch=epoch,fit_macro_f1=val,seconds=perf_counter()-started)
                logs[lang].append(info)
                print(lang, info, flush=True)
                if val > best:
                    best = val
                    torch.save(model.state_dict(),best_for_stage)
            if end_epoch == 6 and args.epochs == 20:
                state = dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                             numpy_rng=rng.bit_generator.state,best=best)
                if args.device == "mps":
                    state["mps_rng"] = torch.mps.get_rng_state().cpu()
                torch.save(state,checkpoint)
                del state
            del model, opt
            if args.device == "mps":
                torch.mps.empty_cache()
        runtime = Runtime(BUNDLE,args.device)
        arrays = {part:runtime.predict(getattr(corpus,part),end_epoch) for part in ("fit","select","test")}
        write_json(BUNDLE/f"training-{end_epoch}.json",dict(epochs=end_epoch,device=args.device,
                   seed=17,learning_rate=1e-6,weight_decay=1e-6,batch=8,micro=args.micro,
                   max_length=128,runs=dict(logs),
                   snapshots={name: ENCODERS[name][:2] for name in ("router", *LANGS)}))
        inputs = [p for name in ("router", *LANGS) for p in (WORK/name).iterdir() if p.is_file()]
        inputs += [BUNDLE/f"training-{end_epoch}.json", *(BUNDLE/f"{lang}-best{end_epoch}.pt" for lang in LANGS)]
        save_neural(f"experts-{end_epoch}.npz",corpus,
                    {f"{part}_B2-{end_epoch}":array for part,array in arrays.items()},inputs)
        del runtime
        if args.device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("mps","cpu"),default="mps")
    cli.add_argument("--epochs",type=int,choices=FAMILIES,default=20)
    cli.add_argument("--micro",type=int,choices=(2,4,8),default=8)
    train(cli.parse_args())
