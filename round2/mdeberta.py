"""A multilingual encoder with a distinct balanced dialect objective."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from data import file_hash, load
from experiment import write_json
from neural import tokens_for
from round2.dev import OUT

REVISION = "a0484667b22365f84929a935b5e50a51f71f159d"
MODEL = "microsoft/mdeberta-v3-base"


class DialectHead(nn.Module):
    def __init__(self, encoder, layers=4):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.encoder.encoder.layer[-layers:].requires_grad_(True)
        self.classifier = nn.Sequential(nn.Dropout(0.1),nn.Linear(2*encoder.config.hidden_size,9))

    def forward(self, tokens):
        states = self.encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        mean = (states*mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.classifier(torch.cat((states[:,0],mean),dim=1))


def snapshot():
    cache = Path(os.environ.get("HF_HOME",str(Path.home()/".cache/huggingface")))
    path = cache/"hub"/"models--microsoft--mdeberta-v3-base"/"snapshots"/REVISION
    if not (path/"pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Local {MODEL}@{REVISION} snapshot is missing")
    return path


def make_model(device):
    path = snapshot()
    encoder = AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.float32)
    return DialectHead(encoder).to(device), AutoTokenizer.from_pretrained(path,local_files_only=True)


@torch.inference_mode()
def predict(model, tokenizer, texts, device):
    model.eval()
    return np.vstack([
        model(tokens_for(tokenizer,texts[start:start+16],device)).softmax(1).cpu().numpy()
        for start in range(0,len(texts),16)
    ])


def save_layers(model, path):
    state = {name:param.detach().cpu() for name,param in model.named_parameters() if param.requires_grad}
    temp = path.with_suffix(".tmp")
    torch.save(state,temp)
    temp.replace(path)


def load_layers(model, path):
    trained = torch.load(path,weights_only=True,map_location="cpu")
    required = {name for name,param in model.named_parameters() if param.requires_grad}
    if trained.keys() != required:
        raise ValueError("Selected checkpoint contains an unexpected set of tuned layers")
    model.load_state_dict(trained,strict=False)


def fit(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    corpus = load()
    OUT.mkdir(parents=True,exist_ok=True)
    model, tokenizer = make_model(args.device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-5,weight_decay=.01)
    freq = np.bincount(corpus.y_train,minlength=9)
    weights = (freq/freq.mean())**(-0.25)
    weights = torch.as_tensor(weights,dtype=torch.float32,device=args.device)
    best = -1.0
    logs = []
    tag = f"deberta-{args.seed}"
    checkpoint = OUT/f"{tag}.pt"
    for epoch in range(1,args.epochs+1):
        start = perf_counter()
        order = rng.permutation(len(corpus.train))
        if args.pilot:
            order = order[:args.pilot*16]
        model.train()
        for step, pos in enumerate(range(0,len(order),16),1):
            batch = order[pos:pos+16]
            opt.zero_grad(set_to_none=True)
            for micro in range(0,len(batch),args.micro):
                rows = batch[micro:micro+args.micro]
                x = tokens_for(tokenizer,[corpus.train[i] for i in rows],args.device)
                y = torch.tensor(corpus.y_train[rows],device=args.device)
                loss = F.cross_entropy(model(x),y,weight=weights,reduction="sum")/len(batch)
                loss.backward()
            opt.step()
            if step % 100 == 0:
                print(tag,epoch,step,flush=True)
        if args.device == "mps":
            torch.mps.synchronize()
        train_seconds = perf_counter()-start
        fit_p = predict(model,tokenizer,corpus.fit,args.device)
        val = f1_score(corpus.y_fit,fit_p.argmax(1),average="macro",labels=range(9),zero_division=0)
        row = dict(epoch=epoch,macro_f1=val,train_seconds=train_seconds,steps=step)
        print(tag,row,flush=True)
        logs.append(row)
        if val > best:
            best_epoch,best = epoch,val
            if not args.pilot:
                save_layers(model,checkpoint)
        if args.pilot:
            return
    load_layers(model,checkpoint)
    predictions = {
        f"p_{part}":predict(model,tokenizer,getattr(corpus,part),args.device)
        for part in ("fit","select")
    }
    predictions.update({f"sha_{part}":corpus.audit[f"{part}_sha256"] for part in ("fit","select")})
    output = OUT/f"dev-{tag}.npz"
    np.savez(output,**predictions)
    write_json(OUT/f"{tag}.json",dict(model=MODEL,revision=REVISION,seed=args.seed,
               train_sha256=corpus.audit["train_sha256"],snapshot_manifest={p.name:file_hash(p) for p in snapshot().iterdir() if p.is_file()},
               layers_updated=4,lr=2e-5,weight_decay=.01,max_length=128,epochs=logs,
               selected_epoch=best_epoch,checkpoint_sha256=file_hash(checkpoint),
               probabilities_sha256=file_hash(output)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--seed",type=int,default=71)
    parser.add_argument("--micro",type=int,choices=(2,4,8),default=8)
    parser.add_argument("--pilot",type=int,default=0,metavar="OPTIMIZER_STEPS")
    fit(parser.parse_args())


if __name__ == "__main__":
    main()
