#!/usr/bin/env python3
"""Compare spam classifiers on the archived CS 412 partition."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline

from intermediate import (
    LABELS,
    PARAMETER_VALUES,
    environment_info,
    make_methods,
    read_and_deduplicate,
    sha256_bytes,
    write_csv,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
MANIFEST_SHA256 = "1bb18ec75655aaf27899edc2de878e6c2323d172da37c192aec29cee3d9491c5"
SEED = 412
BOOTSTRAP_REPEATS = 4000


def load_partition(data_path, manifest_path):
    clean, audit, _ = read_and_deduplicate(data_path)
    if audit["source_sha256"] != SOURCE_SHA256 or audit["parser"]["errors"]:
        raise ValueError("Expected the original UCI SMSSpamCollection file.")
    if sha256_bytes(manifest_path.read_bytes()) != MANIFEST_SHA256:
        raise ValueError("Archived split manifest checksum does not match.")
    records = {row["row_id"]: row for row in clean}
    partitions = {"train": [], "test": []}
    seen = set()
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for entry in csv.DictReader(handle):
            row_id = int(entry["row_id"])
            row = records[row_id]
            if row_id in seen or any(row[key] != entry[key] for key in ("label", "normalized_sha256")):
                raise ValueError("Manifest has a duplicate or disagrees with the source data.")
            seen.add(row_id)
            partitions[entry["partition"]].append((
                int(entry["partition_position"]), row, entry["cv_validation_fold"],
            ))
    if seen != set(records):
        raise ValueError("Manifest does not cover every unique cleaned message.")
    train, test = [], []
    fold_ids = []
    for name, output in (("train", train), ("test", test)):
        for expected, (position, row, fold) in enumerate(sorted(partitions[name])):
            if expected != position:
                raise ValueError("Manifest positions are not contiguous.")
            output.append(row)
            if name == "train":
                fold_ids.append(int(fold))
            elif fold:
                raise ValueError("Test record appears in a training fold.")
    if set(fold_ids) != set(range(1, 6)):
        raise ValueError("Expected five training validation folds.")
    memberships = np.asarray(fold_ids)
    folds = [(np.flatnonzero(memberships != n), np.flatnonzero(memberships == n))
             for n in range(1, 6)]
    return train, test, folds, audit


def feature_pipelines():
    methods = make_methods(SEED)
    for foundation in [method for method in methods if method["features"] == "word"]:
        word = TfidfVectorizer(ngram_range=(1, 2))
        char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
        features = FeatureUnion([("word", word), ("character", char)])
        methods.append({
            "method": foundation["model"] + "_combined",
            "model": foundation["model"],
            "features": "combined",
            "pipeline": Pipeline([
                ("tfidf", features),
                ("classifier", clone(foundation["pipeline"].named_steps["classifier"])),
            ]),
            "parameter_grid": foundation["parameter_grid"],
        })
    return methods


def feature_count(pipeline):
    tfidf = pipeline.named_steps["tfidf"]
    if isinstance(tfidf, FeatureUnion):
        return sum(len(transformer.vocabulary_) for _, transformer in tfidf.transformer_list)
    return len(tfidf.vocabulary_)


def metrics(truth, pred):
    tn, fp, fn, tp = map(int, confusion_matrix(truth, pred, labels=LABELS).ravel())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "true_negatives": tn,
        "accuracy": (tp + tn) / len(truth),
        "ham_fpr": fp / (tn + fp) if tn + fp else 0.0,
    }


def bootstrap_comparisons(truth, predictions, rows):
    rng = np.random.default_rng(SEED)
    ham = np.flatnonzero(truth == "ham")
    spam = np.flatnonzero(truth == "spam")
    sample_ham = rng.choice(ham, (BOOTSTRAP_REPEATS, len(ham)), replace=True)
    sample_spam = rng.choice(spam, (BOOTSTRAP_REPEATS, len(spam)), replace=True)
    observed = {row["name"]: row["f1"] for row in rows}
    names = ["linear_svm_" + name for name in ("word", "character", "combined")]
    samples = {}
    for name in names:
        pred_spam = predictions[name] == "spam"
        true_pos = pred_spam[sample_spam].sum(axis=1)
        false_pos = pred_spam[sample_ham].sum(axis=1)
        samples[name] = 2 * true_pos / (len(spam) + true_pos + false_pos)
    pairs = []
    for reference, variant in combinations(names, 2):
        low, high = np.quantile(samples[variant] - samples[reference], (0.025, 0.975))
        pairs.append({
            "variant": variant, "reference": reference,
            "delta_f1": observed[variant] - observed[reference],
            "lower_95": float(low), "upper_95": float(high),
        })
    return pairs


WEB_PATTERN = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|org|net|uk|info)\b", re.IGNORECASE)


def message_traits(message):
    return {
        "characters": len(message),
        "has_digit": bool(re.search(r"\d", message)),
        "has_web_pattern": bool(WEB_PATTERN.search(message)),
        "has_currency_symbol": any(character in message for character in "£$€"),
    }


def error_analysis(test, truth, pred, model):
    traits = [message_traits(row["message"]) for row in test]
    errors = []
    for index in np.flatnonzero(truth != pred):
        errors.append({
            "model": model, "row_id": test[index]["row_id"],
            "true_label": str(truth[index]), "predicted_label": str(pred[index]),
            "error_type": "false_positive" if pred[index] == "spam" else "false_negative",
            **traits[index],
        })
    profiles = []
    for label in LABELS:
        for key in ("has_digit", "has_web_pattern", "has_currency_symbol"):
            for value in (False, True):
                mask = (truth == label) & np.asarray([trait[key] == value for trait in traits])
                count = int(mask.sum())
                error_count = int(np.count_nonzero((truth != pred) & mask))
                profiles.append({
                    "true_label": label, "trait": key, "value": value,
                    "messages": count, "errors": error_count,
                    "error_rate": error_count / count if count else None,
                })
    return errors, profiles


def run(args):
    train, test, folds, audit = load_partition(args.data, args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory.")
    out = args.output
    x_train = [row["message"] for row in train]
    y_train = np.array([row["label"] for row in train])
    y_test = np.array([row["label"] for row in test])
    scorer = make_scorer(f1_score, pos_label="spam", zero_division=0)
    protocol = {
        "selection_metric": "Mean spam-class F1 on five previously fixed training folds",
        "classifier_grid": PARAMETER_VALUES,
        "tfidf": {"word": {"n_grams": [1, 2]}, "character": {"n_grams": [3, 5]},
                  "combined": "Concatenate independently L2-normalized blocks with equal weights"},
        "selected_model_rule": "Highest training-fold mean spam F1; method name breaks ties",
        "split": "Archived stratified 80/20 split and exact training folds; seed 412",
        "holdout_reused": True,
        "holdout_interpretation": "Already inspected during the intermediate stage. Final results are descriptive on the same benchmark, not an independent replication.",
        "holdout_fit_rule": "Complete all searches on training data and record selections before test predictions",
        "bootstrap": {"repeats": BOOTSTRAP_REPEATS, "seed": SEED,
                      "method": "Paired percentile intervals resampling ham and spam test rows separately; fitted models stay fixed"},
        "data_sha256": SOURCE_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
    }
    write_json(out / "protocol.json", protocol)
    write_json(out / "environment.json", environment_info())
    audit["source_file"] = args.data.name
    write_json(out / "dataset_audit.json", audit)

    fitted = []
    cv_candidates = []
    for method in feature_pipelines():
        name = method["method"]
        start = perf_counter()
        search = GridSearchCV(
            method["pipeline"], method["parameter_grid"], scoring=scorer,
            cv=folds, n_jobs=1, error_score="raise",
        )
        search.fit(x_train, y_train)
        row = {
            "name": name, "family": method["model"], "features": method["features"],
            "parameter": next(iter(search.best_params_)).split("__")[-1],
            "best_parameter": next(iter(search.best_params_.values())),
            "mean_cv_f1": float(search.best_score_),
            "std_cv_f1": float(search.cv_results_["std_test_score"][search.best_index_]),
            "feature_count": feature_count(search.best_estimator_),
            "search_seconds": perf_counter() - start,
        }
        fitted.append((row, search.best_estimator_))
        for index, parameters in enumerate(search.cv_results_["params"]):
            cv_candidates.append({
                "name": name,
                "parameter": next(iter(parameters)).split("__")[-1],
                "value": next(iter(parameters.values())),
                "mean_cv_f1": float(search.cv_results_["mean_test_score"][index]),
                "std_cv_f1": float(search.cv_results_["std_test_score"][index]),
                **{f"fold_{fold + 1}": float(search.cv_results_[f"split{fold}_test_score"][index])
                   for fold in range(len(folds))},
            })
        print(f"{name}: CV spam F1 = {row['mean_cv_f1']:.4f}", flush=True)

    ranked = sorted((row for row, _ in fitted), key=lambda row: (-row["mean_cv_f1"], row["name"]))
    selected = ranked[0]["name"]
    write_json(out / "train_selection.json", {"selected_model": selected, "models": ranked})
    write_csv(out / "cv_candidates.csv", cv_candidates, list(cv_candidates[0]))

    x_test = [row["message"] for row in test]
    majority_label = Counter(y_train).most_common(1)[0][0]
    baseline = {
        "name": "majority_baseline", "family": "majority_baseline", "features": "none",
        "parameter": None, "best_parameter": None, "mean_cv_f1": None,
        "std_cv_f1": None, "feature_count": 0, "search_seconds": None,
    }
    predictions = {baseline["name"]: np.repeat(majority_label, len(test))}
    rows = [{**baseline, **metrics(y_test, predictions[baseline["name"]])}]
    for row, estimator in fitted:
        pred = estimator.predict(x_test)
        predictions[row["name"]] = pred
        rows.append({**row, **metrics(y_test, pred)})
    write_csv(out / "metrics.csv", rows, list(rows[0]))
    prediction_rows = [
        {"model": model, "row_id": entry["row_id"], "true_label": str(entry["label"]),
         "predicted_label": str(label)}
        for model, predicted in predictions.items()
        for entry, label in zip(test, predicted, strict=True)
    ]
    write_csv(out / "predictions.csv", prediction_rows, list(prediction_rows[0]))
    comparisons = bootstrap_comparisons(y_test, predictions, rows)
    write_csv(out / "paired_bootstrap.csv", comparisons, list(comparisons[0]))
    errors, profiles = error_analysis(test, y_test, predictions[selected], selected)
    error_fields = ["model", "row_id", "true_label", "predicted_label", "error_type",
                    "characters", "has_digit", "has_web_pattern", "has_currency_symbol"]
    write_csv(out / "errors.csv", errors, error_fields)
    write_csv(out / "error_profiles.csv", profiles, list(profiles[0]))
    data = {
        "raw": audit["parser"]["valid_records"],
        "raw_label_counts": audit["raw_label_counts"],
        "duplicates_removed": audit["deduplication"]["nonconflicting_duplicate_rows_removed"],
        "conflict_rows_removed": audit["deduplication"]["conflicting_rows_removed"],
        "clean": len(train) + len(test),
        "clean_label_counts": audit["clean_label_counts"],
        "train": len(train), "train_label_counts": dict(Counter(y_train)),
        "test": len(test), "test_label_counts": dict(Counter(y_test)),
    }
    write_json(out / "summary.json", {
        "data": data, "protocol": protocol, "models": rows, "selected_model": selected,
        "svm_bootstrap": comparisons, "error_profiles": profiles,
    })
    print(f"Completed {len(rows)} methods. CV selected: {selected}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/SMSSpamCollection")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/split_manifest.csv")
    parser.add_argument("--output", required=True, type=Path, help="New or empty result folder")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
