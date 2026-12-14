"""Validate the two encoder studies and run one sealed encoder at inference."""

from pathlib import Path
import shutil

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from data import ROOT, file_hash
from experiment import read_json
from experts import logits, softmax
from round3 import confirm_roberta, confirm_xlmr
from round3.compare import describe
from round3.encoder_swap import CONFIG
from round3.region_evidence import held_out_groups

STUDIES = {
    "roberta-en": ("roberta", "roberta-en-full", confirm_roberta),
    "xlmr-large": ("xlmr", "xlmr-large-full", confirm_xlmr),
}


def expected_confirmations(corpus):
    return [np.setdiff1d(held_out_groups(corpus, fold)[1], [4351, 6744, 7601]) for fold in confirm_roberta.FOLDS]


def verified_study(root, corpus, variant):
    name, directory, source = STUDIES[variant]
    result_path = root / f"{name}-confirmation.json"
    predictions_path = result_path.with_suffix(".npz")
    result = read_json(result_path)
    code_hash = file_hash(Path(source.__file__))
    if (result["implementation_sha256"] != code_hash or result["predictions_sha256"] != file_hash(predictions_path)
            or tuple(row["fold"] for row in result["folds"]) != confirm_roberta.FOLDS):
        raise ValueError(f"Confirmation files changed for {variant}")
    rows_by_fold = expected_confirmations(corpus)
    expected = np.concatenate(rows_by_fold)
    with np.load(predictions_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], expected) or len(expected) != 7217:
            raise ValueError(f"Confirmation indices changed for {variant}")
        labels = corpus.y_train[expected]
        scores = {name: archive[name] for name in ("control", "regional")}
    gain = describe(labels, scores)["improvement"]
    if not np.isclose(gain, result["improvement"], atol=1e-14, rtol=0):
        raise ValueError(f"Confirmation gain changed for {variant}")
    start = 0
    wins = 0
    for rows, record in zip(rows_by_fold, result["folds"], strict=True):
        stop = start + len(rows)
        stats = describe(labels[start:stop], {name: p[start:stop] for name, p in scores.items()})
        if not np.isclose(stats["improvement"], record["improvement"], atol=1e-14, rtol=0):
            raise ValueError(f"Fold result changed for {variant}")
        wins += stats["improvement"] > 0
        start = stop
    passed = gain >= confirm_roberta.MINIMUM_GAIN and wins >= 3
    if passed != result["passed"] or wins != result["wins"]:
        raise ValueError(f"Confirmation verdict changed for {variant}")
    evidence = [result_path, predictions_path]
    if not passed:
        return None, evidence
    report_path = root / f"{name}-release-comparison.json"
    report = read_json(report_path)
    meta_path = root / directory / "run.json"
    meta = read_json(meta_path)
    checkpoint = root / directory / f"{variant}.pt"
    if (report["implementation_sha256"] != code_hash or report["full_manifest_sha256"] != file_hash(meta_path)
            or meta["checkpoint_sha256"] != file_hash(checkpoint)):
        raise ValueError(f"Full model or dev evidence changed for {variant}")
    gains = [report[part]["improvement"] for part in ("fit_oof", "fit_to_select")]
    passed = min(gains) >= confirm_roberta.MINIMUM_GAIN
    if passed != report["passed"]:
        raise ValueError(f"Development verdict changed for {variant}")
    evidence.extend([report_path, meta_path])
    if not passed:
        return None, evidence
    return dict(mean_gain=float(np.mean(gains)), offsets=report["offsets"], checkpoint=checkpoint,
                snapshot=meta["snapshot"], variant=variant), evidence


def select_encoders(root, corpus, snapshots):
    studies = {variant: verified_study(root, corpus, variant) for variant in STUDIES}
    paths = [path for _, evidence in studies.values() for path in evidence]
    roberta, large = (studies[variant][0] for variant in STUDIES)
    best = roberta
    if large is not None and (roberta is None or large["mean_gain"] >= roberta["mean_gain"] + 0.002):
        best = large
    if best is None:
        return None
    name = best["variant"]
    data, dependencies = copy_tokenizer_files(root / f"{name}-inference-tokenizer", name, best["snapshot"], snapshots)
    paths.extend(dependencies)
    paths.append(best["checkpoint"])
    return best, str(data.relative_to(ROOT)), paths


def copy_tokenizer_files(data, variant, manifest, snapshots):
    if snapshots is None:
        raise ValueError("An encoder candidate requires its verified snapshot directory")
    expected = manifest.keys() - {"model.safetensors"}
    if not {"config.json", "tokenizer.json"} <= expected:
        raise ValueError(f"Snapshot does not contain its inference configuration for {variant}")
    data.mkdir(exist_ok=True)
    if {path.name for path in data.iterdir()} - expected:
        raise ValueError(f"Unexpected files in the inference tokenizer directory for {variant}")
    paths = []
    for filename, digest in manifest.items():
        if filename == "model.safetensors":
            continue
        if Path(filename).name != filename:
            raise ValueError("Invalid snapshot filename")
        path = snapshots / CONFIG[variant]["snapshot"] / filename
        if file_hash(path) != digest:
            raise ValueError(f"Snapshot dependency changed: {filename}")
        target = data / filename
        if target.exists() and file_hash(target) != digest:
            raise ValueError(f"Inference dependency already exists with different content: {filename}")
        if not target.exists():
            shutil.copyfile(path, target)
        paths.append(target)
    return data, paths


def run_encoder(root, variant, tokenizer_dir, texts, route, incumbent, device, checkpoint=None):
    if variant not in STUDIES:
        raise ValueError("Unknown encoder finalist")
    _, folder, _ = STUDIES[variant]
    path = ROOT / tokenizer_dir
    config = AutoConfig.from_pretrained(path, local_files_only=True, num_labels=CONFIG[variant]["labels"])
    model = AutoModelForSequenceClassification.from_config(config)
    checkpoint = root / folder / f"{variant}.pt" if checkpoint is None else checkpoint
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if variant == "roberta-en":
        indices = np.flatnonzero(route == 0)
        values = np.zeros_like(incumbent)
        if len(indices):
            values[indices, :3] = softmax(logits(model, tokenizer, [texts[j] for j in indices], device))
        return confirm_roberta.replace_en(incumbent, values)
    return confirm_xlmr.average(incumbent, confirm_xlmr.routed_predictions(model, tokenizer, texts, route, device))
