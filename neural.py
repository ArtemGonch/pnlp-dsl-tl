"""Matched B1 versus H1m with the same mBERT snapshot and training budget."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from data import ROOT, load
from experiment import save_neural, score, write_json

WORK = ROOT / "work"
SNAPSHOT = WORK / "mbert"
BUNDLE = WORK / "mbert-bundle"
REVISION = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
BASE_NAMES = ("B1", "H1m")


class Classifier(nn.Module):
    def __init__(self, backbone, hierarchical):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(0.1)
        self.hierarchical = hierarchical
        self.head = nn.Linear(backbone.config.hidden_size, 12 if hierarchical else 9)

    def forward(self, tokens):
        state = self.backbone(**tokens).last_hidden_state[:, 0]
        z = self.head(self.drop(state))
        if not self.hierarchical:
            return z.log_softmax(dim=1)
        router = z[:, :3].log_softmax(dim=1)
        gate = z[:, 3:6]
        region = z[:, 6:].reshape(-1, 3, 2).log_softmax(dim=2)
        return torch.cat([
            (router + F.logsigmoid(gate)).unsqueeze(2),
            (router + F.logsigmoid(-gate)).unsqueeze(2) + region,
        ], dim=2).reshape(-1, 9)


def tokens_for(tokenizer, texts, device):
    return {name: x.to(device) for name, x in tokenizer(
        list(texts), truncation=True, max_length=128, padding=True, return_tensors="pt"
    ).items()}


@torch.inference_mode()
def predict(model, tokenizer, texts, device, batch=16):
    model.eval()
    return np.concatenate([
        model(tokens_for(tokenizer, texts[i:i+batch], device)).exp().cpu().numpy()
        for i in range(0,len(texts),batch)
    ])


class Runtime:
    def __init__(self, bundle, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
        self.models = {}
        for name in BASE_NAMES:
            backbone = AutoModel.from_pretrained(SNAPSHOT, local_files_only=True)
            model = Classifier(backbone, name == "H1m")
            state = torch.load(bundle / f"{name}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self.models[name] = model.to(device)

    def predict(self, texts, names=BASE_NAMES):
        return {name: predict(self.models[name], self.tokenizer, texts, self.device) for name in names}


def replay(device):
    if (ROOT / "results/freeze.json").exists():
        raise FileExistsError("Already frozen. Use verify_neural.py for read-only replay.")
    torch.set_num_threads(4)
    d = load()
    runtime = Runtime(BUNDLE,device)
    values = {}
    for part in ("fit","select","test"):
        for name, array in runtime.predict(getattr(d,part)).items():
            values[f"{part}_{name}"] = array
    save_neural("neural.npz",d,values,[*sorted(SNAPSHOT.iterdir()),*sorted(BUNDLE.iterdir())])


def fit(args):
    torch.set_num_threads(4)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    if args.pilot:
        (WORK / "mbert_pilot.json").unlink(missing_ok=True)
    else:
        if (ROOT / "results/freeze.json").exists():
            raise FileExistsError("Already frozen")
        BUNDLE.mkdir(exist_ok=True)
    d = load()
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    logs, values = {}, {}
    for name in (("B1",) if args.pilot else BASE_NAMES):
        random.seed(17)
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        model = Classifier(AutoModel.from_pretrained(SNAPSHOT, local_files_only=True), name == "H1m")
        model.to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        best = -1
        logs[name] = []
        for epoch in range(1,args.epochs+1):
            order = rng.permutation(len(d.train))
            if args.pilot:
                order = order[:args.pilot*16]
            before = perf_counter()
            model.train()
            for step, i in enumerate(range(0,len(order),16),1):
                group = order[i:i+16]
                opt.zero_grad(set_to_none=True)
                for j in range(0,len(group),args.micro):
                    idx = group[j:j+args.micro]
                    tokens = tokens_for(tokenizer, [d.train[k] for k in idx], args.device)
                    labels = torch.tensor(d.y_train[idx], device=args.device)
                    loss = F.nll_loss(model(tokens), labels, reduction="sum") / len(group)
                    loss.backward()
                opt.step()
                if step % 25 == 0:
                    print(f"{name} epoch {epoch}, step {step}/{(len(order)+15)//16}", flush=True)
            if args.device == "mps":
                torch.mps.synchronize()
            train_seconds = perf_counter()-before
            before = perf_counter()
            fit_prob = predict(model, tokenizer, d.fit,args.device)
            valid_seconds = perf_counter()-before
            macro_f1 = score(d.y_fit, fit_prob)
            entry = dict(epoch=epoch, fit_macro_f1=macro_f1, train_seconds=train_seconds,
                         eval_seconds=valid_seconds, steps=step)
            print(name, entry, flush=True)
            logs[name].append(entry)
            if not args.pilot and macro_f1 > best:
                best = macro_f1
                torch.save(model.state_dict(), BUNDLE / f"{name}.pt")
                values[f"fit_{name}"] = fit_prob
        if not args.pilot:
            model.load_state_dict(torch.load(BUNDLE / f"{name}.pt", map_location="cpu", weights_only=True))
            for part in ("select","test"):
                values[f"{part}_{name}"] = predict(model, tokenizer, getattr(d,part),args.device)
        del model, opt
        if args.device == "mps":
            torch.mps.empty_cache()
    metadata = dict(revision=REVISION, device=args.device, seed=17, epochs=args.epochs,
                    micro_batch=args.micro, effective_batch=16, max_length=128, runs=logs)
    if args.pilot:
        write_json(WORK/"mbert_pilot.json",metadata)
    else:
        write_json(BUNDLE/"training.json",metadata)
        save_neural("neural.npz",d,values,[*sorted(SNAPSHOT.iterdir()),*sorted(BUNDLE.iterdir())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps","cpu"), default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--micro", type=int, choices=(2,4,8), default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--pilot", type=int, default=0, metavar="OPTIMIZER_STEPS")
    args = parser.parse_args()
    if args.replay:
        replay(args.device)
    else:
        fit(args)
