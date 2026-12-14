"""Re-run the selected neural inference paths from their frozen checkpoints."""
import argparse

import numpy as np
import torch

from data import file_hash, key, load
from experiment import CHECKPOINT, RESULTS, WORK, configured, read_json, verify_hashes


def main(device):
    import joblib

    torch.set_num_threads(4)
    frozen = read_json(RESULTS/"freeze.json")
    selected = read_json(RESULTS/"selection.json")
    prediction_path = RESULTS/"predictions.json"
    if selected["predictions_sha256"] != file_hash(prediction_path):
        raise ValueError("Prediction hash mismatch")
    verify_hashes(frozen["hashes"])
    texts = load().test
    sealed = read_json(prediction_path)
    if sealed["row_keys"] != list(map(key,texts)):
        raise ValueError("Test order mismatch")
    recipes = {name: frozen["recipes"][name] for name in selected["selected"].values()}
    components = {rec["base"] for rec in recipes.values()}
    components.update(rec["with"]["base"] for rec in recipes.values() if "with" in rec)
    raw = {}
    neural = components & {"B1","H1m"}
    if neural:
        from neural import Runtime
        model = Runtime(WORK/"mbert-bundle",device)
        raw.update(model.predict(texts,neural))
        del model
    experts = components & {"B2-6","B2-20"}
    if experts:
        from experts import Runtime
        model = Runtime(WORK/"experts-bundle",device)
        raw.update({name:model.predict(texts,int(name.rsplit("-",1)[1])) for name in sorted(experts)})
        del model
    if components-raw.keys():
        model = joblib.load(CHECKPOINT)
        raw.update({name: model.predict(texts,name) for name in components-raw.keys()})
    for name, recipe in recipes.items():
        labels = configured(raw,recipe).argmax(axis=1)
        mismatches = int(np.sum(labels!=sealed["predictions"][name]))
        print(f"{name}: {len(labels)-mismatches}/{len(labels)} labels reproduced on {device}")
        if mismatches:
            raise ValueError("Inference does not reproduce sealed predictions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",default="mps",choices=("mps","cpu"))
    main(cli.parse_args().device)
