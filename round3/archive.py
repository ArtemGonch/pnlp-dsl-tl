"""Freeze one validation-approved recipe and score only after independent review."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

from data import LABELS, LANGS, ROOT, file_hash, key, load
from evaluate import reference, stratified_ci, summarize
from experiment import read_json, write_json
from experts import logits, model_and_tokenizer, router_indices, softmax
from round2.dev import OUT, fit_offsets, general_shift
from round2.evaluation import BLIND, LOCKED, RELEASE, compute_predictions
from round2.lexical import predict as predict_lexical
from round2.predict import approved_recipe
from round3.compare import MINIMUM_GAIN, REGULARIZATION, describe, mix
from round3.compare_release import MINIMUM_GAIN as DEV_GAIN, audit as audit_release, mix_new, release_sources
from round3.confirm_compatible import checked_confirmation, compare_release as compare_compatible_release
from round3.encoder_release import STUDIES, copy_tokenizer_files, expected_confirmations, run_encoder, select_encoders
from round3.full_blend import audit as compare_blend_release
from round3.language_mix import dev_audit as compare_language_mix_dev
from round3.language_mix_shrink import audit as compare_shrunk_language_mix
from round3.more_lexical_data import GAIN_REQUIRED, fit_with_extension, training_extension
from round3.region_evidence import expert

SOURCES = (
    "data.py", "evaluate.py", "audits/dsltl_near_duplicate_audit.py", "round2/predict.py",
    "round3/archive.py", "round3/region_evidence.py", "round3/compare.py",
    "round3/compare_release.py", "round3/more_lexical_data.py", "round3/PROTOCOL.md",
    "round3/compatible_labels.py", "round3/confirm_compatible.py",
    "round3/prior_adjusted.py",
    "round3/blend_auxiliary.py", "round3/full_blend.py",
    "round3/encoder_swap.py", "round3/confirm_roberta.py", "round3/confirm_xlmr.py", "round3/encoder_release.py",
    "round3/language_mix.py",
    "round3/language_mix_shrink.py", "round3/offset_shrink.py",
)
MIX_CHECKPOINTS = {"roberta-en": "roberta-en-full", "xlmr-large": "language-mix-xlmr-full"}
LANGUAGE_MIXES = {"language-mix", "language-mix-shrink"}


def verify_records(paths):
    for name, digest in paths.items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"Recipe dependency changed: {name}")


def require_sealed_weights(root, config):
    if config["candidate"] == "auxiliary-blend":
        checkpoints = [root / f"blend-full-{variant}" / f"{lang}.pt"
                       for variant in ("control", "regional") for lang in LANGS]
    elif config["candidate"] in LANGUAGE_MIXES:
        checkpoints = []
        for variant, folder in MIX_CHECKPOINTS.items():
            path = ROOT / config["tokenizer_dirs"][variant]
            if path != root / f"hybrid-{variant}-tokenizer" or not path.is_dir():
                raise ValueError(f"Invalid tokenizer directory for {variant}")
            checkpoints.extend([root / folder / f"{variant}.pt", *path.iterdir()])
    elif config["candidate"] in STUDIES:
        candidate = config["candidate"]
        _, folder, _ = STUDIES[candidate]
        checkpoint = root / folder / f"{candidate}.pt"
        tokenizer_dir = ROOT / config["tokenizer_dir"]
        if tokenizer_dir != root / f"{candidate}-inference-tokenizer" or not tokenizer_dir.is_dir():
            raise ValueError("Wrong sealed encoder tokenizer directory")
        checkpoints = [checkpoint, *tokenizer_dir.iterdir()]
    elif config["candidate"] in ("regional", "compatible"):
        folder = "full-regional" if config["candidate"] == "regional" else "compatible-full"
        checkpoints = [root / folder / f"{lang}.pt" for lang in LANGS]
    elif config["candidate"] == "expanded-lexical":
        checkpoints = [root / "expanded-lexical.joblib"]
    else:
        raise ValueError("Archive candidate is not recognized")
    if any(str(path.relative_to(ROOT)) not in config["hashes"] for path in checkpoints):
        raise ValueError("Current run directory does not contain the sealed checkpoint paths")


def checked_report(path, implementation):
    report = read_json(path)
    predictions = path.with_suffix(".npz")
    if (report["predictions_sha256"] != file_hash(predictions)
            or report["implementation_sha256"] != file_hash(ROOT / implementation)):
        raise ValueError(f"Comparison inputs changed: {path.name}")
    return report, predictions


def reproduce_comparison(data, prefix, rows, gold):
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) != len(np.unique(rows))
            or not len(rows) or not np.isin(rows, np.arange(len(gold))).all()):
        raise ValueError("Invalid comparison row indices")
    predictions = {name: data[f"{prefix}{name}"] for name in ("control", "regional")}
    return describe(gold[rows], predictions)


def validate_gates(corpus, hold, lexical_report):
    pooled, hold_predictions = checked_report(hold, "round3/compare.py")
    if sorted(row["fold"] for row in pooled["folds"]) != list(range(5)):
        raise ValueError("Expected exactly five distinct paired folds")
    with np.load(hold_predictions, allow_pickle=False) as data:
        expected = np.setdiff1d(np.arange(len(corpus.train)), [4351, 6744, 7601])
        if not np.array_equal(np.sort(data["rows"]), expected):
            raise ValueError("Paired fold coverage differs from the audited holdout")
        actual = reproduce_comparison(data, "", data["rows"], corpus.y_train)
    pooled_pass = actual["improvement"] >= MINIMUM_GAIN and actual["paired_ci95"][0] > 0
    if pooled_pass != pooled["pooled_gate"]:
        raise ValueError("Recomputed held-out gate differs from the saved verdict")
    lexical, lexical_predictions = checked_report(lexical_report, "round3/more_lexical_data.py")
    with np.load(lexical_predictions, allow_pickle=False) as data:
        expected = np.setdiff1d(np.arange(len(corpus.train)), [6744, 7601])
        select_rows, _ = training_extension(corpus)
        if not np.array_equal(np.sort(data["rows"]), expected) or not np.array_equal(data["select_rows"], select_rows):
            raise ValueError("Coverage differs from the audited expanded-lexical evaluation")
        train = reproduce_comparison(data, "outer_", data["rows"], corpus.y_train)
        select = reproduce_comparison(data, "dev_", data["select_rows"], corpus._selection_labels)
    lexical_pass = (train["improvement"] >= GAIN_REQUIRED and train["paired_ci95"][0] > 0
                    and select["improvement"] >= GAIN_REQUIRED)
    if lexical_pass != lexical["passed"]:
        raise ValueError("Recomputed extra-training gate differs from the saved verdict")
    return pooled_pass, lexical_pass, [hold_predictions, lexical_predictions]


def compatible_gate(root, corpus):
    confirm_path = root / "compatible-confirmation.json"
    if not confirm_path.exists():
        return None
    data_path = root / "compatible-confirmation.npz"
    if not checked_confirmation(root, corpus):
        return None
    report_path = root / "compatible-release-comparison.json"
    report = read_json(report_path)
    meta_path = root / "compatible-full/run.json"
    if (report["full_manifest_sha256"] != file_hash(meta_path)
            or report["implementation_sha256"] != file_hash(ROOT / "round3/confirm_compatible.py")):
        raise ValueError("Compatibility full model or evaluation changed")
    if report != compare_compatible_release(root):
        raise ValueError("Compatibility development verdict disagrees")
    if not report["passed"]:
        return None
    hashes = read_json(meta_path)["checkpoint_hashes"]
    checkpoints = [root / "compatible-full" / f"{lang}.pt" for lang in LANGS]
    if any(file_hash(path) != hashes[path.stem] for path in checkpoints):
        raise ValueError("Compatibility weights changed")
    return report["final_offsets"], [confirm_path, data_path, report_path, meta_path, *checkpoints]


def blend_gate(root):
    test = root / "auxiliary-mixture-comparison.json"
    report_path = root / "auxiliary-blend-release-comparison.json"
    if not report_path.exists() or not read_json(test)["promising"]:
        return None
    report = read_json(report_path)
    if report != compare_blend_release(root):
        raise ValueError("Full blend development comparison disagrees with repeat")
    if not report["passed"]:
        return None
    paths = [test, report_path]
    for variant in ("control", "regional"):
        directory = root / f"blend-full-{variant}"
        meta = directory / "run.json"
        if report["manifests"][variant] != file_hash(meta):
            raise ValueError(f"Full blend {variant} manifest changed")
        paths.append(meta)
        records = read_json(meta)["records"]
        for language in LANGS:
            model = directory / f"{language}.pt"
            if records[language]["checkpoint_sha256"] != file_hash(model):
                raise ValueError(f"Full blend checkpoint changed: {model}")
            paths.append(model)
    return report["final_offsets"], paths


def language_mix_gate(root, corpus, snapshots):
    selection = root / "language-mix-confirmation.json"
    report, evidence = checked_report(selection, "round3/language_mix.py")
    groups = expected_confirmations(corpus)
    expected = np.concatenate(groups)
    if [row["fold"] for row in report["folds"]] != [1, 2, 3, 4]:
        raise ValueError("Wrong confirmation folds for the language mix")
    with np.load(evidence, allow_pickle=False) as archive:
        if not np.array_equal(archive["rows"], expected) or len(expected) != 7217:
            raise ValueError("Wrong language mix confirmation rows")
        result = reproduce_comparison(archive, "", expected, corpus.y_train)
        predictions = {name: archive[name] for name in ("control", "regional")}
    start = 0
    wins = 0
    for rows, saved in zip(groups, report["folds"], strict=True):
        stop = start + len(rows)
        check = describe(corpus.y_train[rows], {name: p[start:stop] for name, p in predictions.items()})
        if not np.isclose(check["improvement"], saved["improvement"], atol=1e-14, rtol=0):
            raise ValueError("A saved language-mix fold gain changed")
        wins += check["improvement"] > 0
        start = stop
    passed = result["improvement"] >= 0.003 and wins >= 3
    if (not np.isclose(result["improvement"], report["improvement"], atol=1e-14, rtol=0)
            or passed != report["passed"] or wins != report["wins"]):
        raise ValueError("Recomputed language mix verdict disagrees")
    if not passed:
        return None
    dev_path = root / "language-mix-development.json"
    dev = read_json(dev_path)
    if dev != compare_language_mix_dev(root):
        raise ValueError("Language mix development comparison disagrees with repeat")
    method = "language-mix"
    paths = [selection, evidence, dev_path]
    if not dev["passed"]:
        shrunk_path = root / "language-mix-shrink.json"
        if not shrunk_path.exists():
            return None
        shrunk = read_json(shrunk_path)
        if shrunk != compare_shrunk_language_mix(root):
            raise ValueError("Language mix shrinkage comparison disagrees with repeat")
        if not shrunk["passed"]:
            return None
        method = "language-mix-shrink"
        dev = shrunk
        paths.extend([shrunk_path, root / "offset-shrink-prior.npz", root / "offset-shrink-comparison.json"])
    original_pt = read_json(LOCKED)["recipe"]["offsets"][2]
    if dev["final_offsets"][2] != original_pt:
        raise ValueError("The final Portuguese offsets differ from the incumbent")
    tokenizer_dirs = {}
    for variant, folder in MIX_CHECKPOINTS.items():
        meta = root / folder / "run.json"
        saved = read_json(meta)
        checkpoint = root / folder / f"{variant}.pt"
        rows = np.arange(len(corpus.train)) if variant == "xlmr-large" else np.flatnonzero(corpus.y_train // 3 == 0)
        source = "round3/language_mix.py" if variant == "xlmr-large" else "round3/confirm_roberta.py"
        epochs = 3 if variant == "xlmr-large" else 8
        if (saved["checkpoint_sha256"] != file_hash(checkpoint)
                or saved["implementation_sha256"] != file_hash(ROOT / source)
                or saved["rows_sha256"] != key(",".join(map(str, rows)))
                or [row["epoch"] for row in saved["history"]] != list(range(1, epochs + 1))):
            raise ValueError(f"Language mix training manifest changed for {variant}")
        data, needed = copy_tokenizer_files(root / f"hybrid-{variant}-tokenizer", variant, saved["snapshot"], snapshots)
        tokenizer_dirs[variant] = str(data.relative_to(ROOT))
        paths.extend([meta, checkpoint, root / folder / "dev.npz", *needed])
    return method, dev["final_offsets"], tokenizer_dirs, paths


def freeze(root, snapshots=None):
    lock = root / "archive-selection.json"
    if lock.exists():
        raise FileExistsError(lock)
    hold = root / "held-out-comparison.json"
    lexical_report = root / "expanded-lexical-comparison.json"
    dev = root / "release-dev-comparison.json"
    paths = [ROOT / source for source in SOURCES] + [LOCKED, RELEASE / "pretest_review.json", hold, lexical_report]
    corpus = load(unlock_selection=True)
    tokenizer_dir = None
    tokenizer_dirs = None
    pooled_pass, lexical_pass, predictions = validate_gates(corpus, hold, lexical_report)
    paths.extend(predictions)
    details = read_json(dev) if pooled_pass else None
    if details is not None:
        recheck = audit_release(root)
        if details != recheck:
            raise ValueError("Could not reproduce the saved development comparison")
        paths.append(dev)
    dev_pass = details is not None and (details["fit_oof"]["gain_to_released"] >= DEV_GAIN
                                        and details["fit_to_select"]["gain_to_released"] >= DEV_GAIN
                                        and details["combined"]["gain_to_control"] >= 0)
    if details is not None and dev_pass != details["development_gate"]:
        raise ValueError("Development comparison disagrees with its saved verdict")
    if lexical_pass:
        candidate = "expanded-lexical"
        extra, _ = training_extension(corpus)
        rows = [corpus.select[i] for i in extra]
        if key("\n".join(map(key, rows))) != read_json(lexical_report)["select_sha256"]:
            raise ValueError("Added training rows differ from the evaluated recipe")
        model = fit_with_extension(corpus.train, corpus.y_train, rows, corpus._selection_labels[extra])
        source = release_sources(corpus)["expert-resume"][:len(corpus.fit)]
        offsets = fit_offsets(mix(source, predict_lexical(model, corpus.fit)), corpus.y_fit, REGULARIZATION)
        checkpoint = root / "expanded-lexical.joblib"
        pending = checkpoint.with_suffix(".tmp")
        joblib.dump(model, pending, compress=3)
        pending.replace(checkpoint)
        paths.append(checkpoint)
    elif pooled_pass and dev_pass:
        candidate = "regional"
        meta_path = root / "full-regional/run.json"
        meta = read_json(meta_path)
        if file_hash(meta_path) != details["manifests"]["regional"]:
            raise ValueError("Full training manifest changed after development comparison")
        control_meta = root / "full-control/run.json"
        if file_hash(control_meta) != details["manifests"]["control"]:
            raise ValueError("Matched control manifest changed after development comparison")
        paths.extend([meta_path, control_meta])
        for language in LANGS:
            checkpoint = root / "full-regional" / f"{language}.pt"
            if file_hash(checkpoint) != meta["records"][language]["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {language}")
            paths.append(checkpoint)
        offsets = details["final_offsets"]["regional"]
    else:
        compatibility = compatible_gate(root, corpus)
        if compatibility is not None:
            candidate = "compatible"
            offsets, dependencies = compatibility
        else:
            blended = blend_gate(root)
            if blended is not None:
                candidate = "auxiliary-blend"
                offsets, dependencies = blended
            elif (root / "roberta-confirmation.json").exists() and (root / "xlmr-confirmation.json").exists():
                encoders = select_encoders(root, corpus, snapshots)
                if encoders is None:
                    language_mix = language_mix_gate(root, corpus, snapshots)
                    if language_mix is None:
                        raise ValueError("No candidate passed the predeclared validation gates")
                    candidate, offsets, tokenizer_dirs, dependencies = language_mix
                else:
                    selected, tokenizer_dir, dependencies = encoders
                    candidate, offsets = selected["variant"], selected["offsets"]
            else:
                raise ValueError("No candidate passed the predeclared validation gates")
        paths.extend(dependencies)
    payload = dict(candidate=candidate, offsets=np.asarray(offsets).tolist(),
                   archive_order_sha256=corpus.audit["test_sha256"], archive_labels_used=False,
                   hashes={str(path.relative_to(ROOT)): file_hash(path) for path in paths})
    if tokenizer_dir is not None:
        payload["tokenizer_dir"] = tokenizer_dir
    if tokenizer_dirs is not None:
        payload["tokenizer_dirs"] = tokenizer_dirs
    write_json(lock, payload)
    print(candidate, file_hash(lock), flush=True)


def regional_probabilities(checkpoints, texts, route, device):
    probabilities = np.zeros((len(texts), len(LABELS)))
    for i, language in enumerate(LANGS):
        rows = np.flatnonzero(route == i)
        if not len(rows):
            continue
        model, tokenizer = expert(language, device)
        weights = torch.load(checkpoints / f"{language}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(weights)
        scores = logits(model, tokenizer, [texts[j] for j in rows], device)[:, :3]
        probabilities[rows, 3*i : 3*i + 3] = softmax(scores)
        del model, weights
    return probabilities


def infer(root, config, texts, device):
    approved_recipe()
    require_sealed_weights(root, config)
    verify_records(config["hashes"])
    if not texts:
        return np.empty((0, len(LABELS)))
    router, tokenizer = model_and_tokenizer("router", device)
    route = logits(router, tokenizer, texts, device)[:, router_indices(router)].argmax(1)
    del router
    candidate = config["candidate"]
    if candidate == "compatible":
        experts = regional_probabilities(root / "compatible-full", texts, route, device)
        lexical_model = joblib.load(OUT / "lexical-certainty.joblib")
    elif candidate == "auxiliary-blend":
        streams = [regional_probabilities(root / f"blend-full-{variant}", texts, route, device)
                   for variant in ("control", "regional")]
        experts = 0.5 * (streams[0] + streams[1])
        lexical_model = joblib.load(OUT / "lexical-certainty.joblib")
    else:
        experts = compute_predictions("expert-resume", texts, {"B2-6": np.eye(len(LABELS))[3*route]}, device)
        if candidate == "regional":
            experts = mix_new(experts, regional_probabilities(root / "full-regional", texts, route, device))
            lexical_model = joblib.load(OUT / "lexical-certainty.joblib")
        elif candidate in STUDIES:
            experts = run_encoder(root, candidate, config["tokenizer_dir"], texts, route, experts, device)
            lexical_model = joblib.load(OUT / "lexical-certainty.joblib")
        elif candidate in LANGUAGE_MIXES:
            directories = config["tokenizer_dirs"]
            experts = run_encoder(root, "roberta-en", directories["roberta-en"], texts, route, experts, device)
            spanish = np.flatnonzero(route == 1)
            if len(spanish):
                checkpoint = root / MIX_CHECKPOINTS["xlmr-large"] / "xlmr-large.pt"
                experts[spanish] = run_encoder(root, "xlmr-large", directories["xlmr-large"], [texts[i] for i in spanish],
                                               route[spanish], experts[spanish], device, checkpoint=checkpoint)
            lexical_model = joblib.load(OUT / "lexical-certainty.joblib")
        else:
            lexical_model = joblib.load(root / "expanded-lexical.joblib")
    scores = general_shift(mix(experts, predict_lexical(lexical_model, texts)), config["offsets"])
    if not np.isfinite(scores).all() or (scores < 0).any() or not np.allclose(scores.sum(1), 1, atol=2e-6, rtol=0):
        raise ValueError("Invalid candidate probabilities")
    return scores


def blind(root, device):
    target = root / "archive-predictions.json"
    if target.exists():
        raise FileExistsError(target)
    lock = root / "archive-selection.json"
    config = read_json(lock)
    corpus = load()
    if corpus.audit["test_sha256"] != config["archive_order_sha256"]:
        raise ValueError("Archived text order changed")
    probabilities = infer(root, config, corpus.test, device)
    keys = [key(t) for t in corpus.test]
    current = probabilities.argmax(1)
    earlier = read_json(BLIND)
    original_review = read_json(RELEASE / "pretest_review.json")
    if original_review["predictions_sha256"] != file_hash(BLIND) or earlier["row_keys"] != keys:
        raise ValueError("The published baseline predictions do not match these archived texts")
    old = np.asarray(earlier["predictions"])
    if old.shape != current.shape or not np.isin(old, range(9)).all():
        raise ValueError("Unexpected previous release prediction labels")
    changed = current != old
    counts = {lang: int(np.count_nonzero(changed & (old // 3 == i))) for i, lang in enumerate(LANGS)}
    if config["candidate"] in LANGUAGE_MIXES and counts["PT"]:
        raise ValueError("The language mixture changed frozen Portuguese predictions")
    write_json(target, dict(selection_sha256=file_hash(lock), device=device, row_keys=keys, labels=current.tolist(),
                            changes_by_incumbent_language=counts, incumbent_predictions_sha256=file_hash(BLIND)))
    print("Blind predictions", file_hash(target), flush=True)


def score(root, *, reproduce=False):
    output = root / "archive-metrics.json"
    if not reproduce and output.exists():
        raise FileExistsError(output)
    previous = read_json(output) if reproduce else None
    lock = root / "archive-selection.json"
    prediction_path = root / "archive-predictions.json"
    review = read_json(root / "archive-review.json")
    config = read_json(lock)
    candidate = read_json(prediction_path)
    if (review["verdict"] != "APPROVED" or review["selection_sha256"] != file_hash(lock)
            or review["predictions_sha256"] != file_hash(prediction_path)
            or not review.get("reviewer") or not review.get("evidence")
            or candidate["selection_sha256"] != file_hash(lock)):
        raise ValueError("Independent review does not cover these predictions and recipe")
    if not reproduce:
        require_sealed_weights(root, config)
        verify_records(config["hashes"])
    elif config["hashes"]["evaluate.py"] != file_hash(ROOT / "evaluate.py"):
        raise ValueError("The published evaluator differs from the sealed evaluator")
    earlier_review = read_json(RELEASE / "pretest_review.json")
    if (earlier_review["verdict"] != "APPROVED" or earlier_review["selection_sha256"] != file_hash(LOCKED)
            or earlier_review["predictions_sha256"] != file_hash(BLIND)):
        raise ValueError("Previous release predictions changed")
    earlier = read_json(BLIND)
    corpus = load()
    expected = [key(text) for text in corpus.test]
    if (candidate["row_keys"] != expected or earlier["row_keys"] != expected
            or config["archive_labels_used"] is not False or corpus.audit["test_sha256"] != config["archive_order_sha256"]):
        raise ValueError("Archived predictions are misaligned")
    current, old = map(np.asarray, (candidate["labels"], earlier["predictions"]))
    if any(p.shape != (len(expected),) or p.dtype.kind not in "iu" or not np.isin(p, range(9)).all()
           for p in (current, old)):
        raise ValueError("Invalid labels in sealed predictions")
    if not reproduce:
        with (root / "archive-score.lock").open("x") as guard:
            guard.write(f"{file_hash(lock)}\n{file_hash(prediction_path)}\n")
    gold, provenance = reference(corpus.test)
    results = {"candidate": summarize(gold, current), "v2.4.5": summarize(gold, old)}
    delta = results["candidate"]["macro_f1"] - results["v2.4.5"]["macro_f1"]
    combined = dict(recipe=config["candidate"], provenance=provenance, results=results,
                    improvement=delta, goal_reached=results["candidate"]["macro_f1"] >= 0.60,
                    paired_ci95=stratified_ci(gold, old, current, 10_000, 20261214),
                    selection_sha256=file_hash(lock), predictions_sha256=file_hash(prediction_path),
                    review_sha256=file_hash(root / "archive-review.json"), retrospective=True)
    if reproduce:
        if combined != previous:
            raise ValueError("Archive metrics failed to reproduce")
    else:
        write_json(output, combined)
    print({"macro_f1": results["candidate"]["macro_f1"], "gain": delta}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "blind", "score", "reproduce"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(ROOT):
        parser.error("The run directory must be inside the project")
    if args.stage == "freeze":
        freeze(root, args.snapshots)
    elif args.stage == "blind":
        blind(root, args.device)
    else:
        score(root, reproduce=args.stage == "reproduce")


if __name__ == "__main__":
    main()
