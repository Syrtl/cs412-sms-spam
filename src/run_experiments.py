#!/usr/bin/env python3
"""Run the proposal's locked SMS spam comparison from the original UCI TSV.

Example:
    python src/run_experiments.py --data data/raw/SMSSpamCollection \
        --output results --seed 412

The output directory must be empty. The protocol, data audit, and split/fold
manifests are written before any estimator is fitted. All six searches finish
before the seven selected methods are evaluated once on the holdout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import sys
import time
import warnings
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


LABELS = ["ham", "spam"]
PARAMETER_VALUES = [0.1, 1.0, 10.0]
CV_FOLDS = 5
TEST_SIZE = 0.2


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalize_identity(text: str) -> str:
    return " ".join(text.lower().split())


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ma.MaskedArray):
        return json_ready(value.tolist())
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(value), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def capture_warnings(method: str, stage: str, log: list[dict[str, Any]], output: Path):
    """Persist even warnings emitted before a failed fit; group repeated notices."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            counts = Counter((item.category.__name__, str(item.message), item.filename, item.lineno)
                             for item in captured)
            for (category, message, filename, lineno), count in counts.items():
                log.append({"method": method, "stage": stage, "category": category,
                            "message": message, "filename": filename, "lineno": lineno,
                            "count": count})
            write_json(output / "warnings.json", log)


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def read_and_deduplicate(data_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    raw_bytes = data_path.read_bytes()
    decoded = raw_bytes.decode("utf-8-sig", errors="strict")
    rows: list[dict[str, Any]] = []
    parser_counts: Counter[str] = Counter()
    parser_errors: list[dict[str, Any]] = []
    for row_id, physical_line in enumerate(io.StringIO(decoded, newline=""), start=1):
        parser_counts["physical_lines"] += 1
        line = physical_line.rstrip("\r\n")
        if not line.strip():
            parser_counts["blank_lines_skipped"] += 1
            continue
        if "\t" not in line:
            parser_counts["malformed_lines"] += 1
            parser_errors.append({"row_id": row_id, "reason": "missing_tab"})
            continue
        label, message = line.split("\t", 1)
        if label not in LABELS:
            parser_counts["invalid_label_lines"] += 1
            parser_errors.append({"row_id": row_id, "reason": "invalid_label"})
            continue
        if not normalize_identity(message):
            parser_counts["empty_message_lines"] += 1
            parser_errors.append({"row_id": row_id, "reason": "empty_message"})
            continue
        parser_counts["valid_records"] += 1
        normalized = normalize_identity(message)
        rows.append({
            "row_id": row_id,
            "label": label,
            "message": message,
            "normalized_sha256": sha256_bytes(normalized.encode("utf-8")),
            "_normalized": normalized,
        })

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["_normalized"]].append(row)
    clean: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    conflict_groups = 0
    conflicting_rows = 0
    duplicate_removed = 0
    for group in groups.values():
        if len({row["label"] for row in group}) > 1:
            conflict_groups += 1
            conflicting_rows += len(group)
            for row in group:
                removed.append({
                    "row_id": row["row_id"], "label": row["label"],
                    "normalized_sha256": row["normalized_sha256"],
                    "reason": "conflicting_labels", "retained_row_id": "",
                })
        else:
            first = dict(group[0])
            first["duplicate_group_size"] = len(group)
            clean.append(first)
            for row in group[1:]:
                duplicate_removed += 1
                removed.append({
                    "row_id": row["row_id"], "label": row["label"],
                    "normalized_sha256": row["normalized_sha256"],
                    "reason": "normalized_duplicate", "retained_row_id": first["row_id"],
                })
    clean.sort(key=lambda row: row["row_id"])
    removed.sort(key=lambda row: row["row_id"])
    assert len(clean) + len(removed) == len(rows)
    audit = {
        "source_file": str(data_path),
        "source_bytes": len(raw_bytes),
        "source_sha256": sha256_bytes(raw_bytes),
        "parser": {
            "encoding": "utf-8-sig (strict)",
            "record_rule": "One physical line; split at first TAB; preserve remaining message text.",
            "row_id_rule": "Original 1-based physical line number in the source TSV.",
            **{key: parser_counts[key] for key in (
                "physical_lines", "blank_lines_skipped", "malformed_lines",
                "invalid_label_lines", "empty_message_lines", "valid_records",
            )},
            "errors": parser_errors,
        },
        "raw_label_counts": label_counts(rows),
        "deduplication": {
            "identity_rule": "' '.join(message.lower().split())",
            "input_to_models": "Original message; only TfidfVectorizer's default lowercase transformation.",
            "normalized_groups": len(groups),
            "groups_with_multiple_rows_including_conflicts": sum(len(group) > 1 for group in groups.values()),
            "conflicting_label_groups_removed": conflict_groups,
            "conflicting_rows_removed": conflicting_rows,
            "nonconflicting_duplicate_rows_removed": duplicate_removed,
            "total_rows_removed": len(removed),
            "clean_records": len(clean),
        },
        "clean_label_counts": label_counts(clean),
    }
    return clean, audit, removed


def make_methods(seed: int) -> list[dict[str, Any]]:
    methods = []
    for model_name in ("multinomial_nb", "logistic_regression", "linear_svm"):
        for feature_name in ("word", "character"):
            vectorizer = TfidfVectorizer(
                analyzer="word" if feature_name == "word" else "char",
                ngram_range=(1, 2) if feature_name == "word" else (3, 5),
                min_df=1,
                stop_words=None,
            )
            if model_name == "multinomial_nb":
                classifier = MultinomialNB()
                parameter_name = "classifier__alpha"
            elif model_name == "logistic_regression":
                classifier = LogisticRegression(
                    solver="liblinear", max_iter=2000, random_state=seed,
                )
                parameter_name = "classifier__C"
            else:
                classifier = LinearSVC(dual=True, max_iter=10000, random_state=seed)
                parameter_name = "classifier__C"
            methods.append({
                "method": f"{model_name}_{feature_name}",
                "model": model_name,
                "features": feature_name,
                "pipeline": Pipeline([("tfidf", vectorizer), ("classifier", classifier)]),
                "parameter_grid": {parameter_name: list(PARAMETER_VALUES)},
            })
    return methods


def environment_info() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "thread_environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        )},
    }


def run(args: argparse.Namespace) -> None:
    data_path = args.data.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not data_path.is_file():
        raise ValueError(f"Data file does not exist: {data_path}")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty to prevent mixing or overwriting runs: {output}")
    started_at = datetime.now(timezone.utc).isoformat()
    clean, audit, removed = read_and_deduplicate(data_path)
    write_json(output / "dataset_audit.json", audit)
    if audit["parser"]["errors"]:
        raise ValueError("Invalid input records; see dataset_audit.json. No estimators were fitted.")
    if min(label_counts(clean).values()) < CV_FOLDS + 1:
        raise ValueError("Insufficient clean examples per label for the stratified split and 5-fold CV.")

    indices = np.arange(len(clean))
    all_labels = np.asarray([row["label"] for row in clean])
    train_indices, test_indices = train_test_split(
        indices, test_size=TEST_SIZE, random_state=args.seed, stratify=all_labels,
    )
    train = [clean[int(index)] for index in train_indices]
    test = [clean[int(index)] for index in test_indices]
    x_train = [row["message"] for row in train]
    y_train = np.asarray([row["label"] for row in train])
    x_test = [row["message"] for row in test]
    y_test = np.asarray([row["label"] for row in test])
    if min(label_counts(train).values()) < CV_FOLDS:
        raise ValueError("The training partition has fewer than 5 examples in a label.")
    cv = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=args.seed).split(x_train, y_train))
    validation_fold: dict[int, int] = {}
    cv_details = []
    cv_disjoint = True
    cv_complete = True
    for fold_number, (fold_train, fold_valid) in enumerate(cv, start=1):
        fold_train_set = set(map(int, fold_train))
        fold_valid_set = set(map(int, fold_valid))
        cv_disjoint = cv_disjoint and not bool(fold_train_set & fold_valid_set)
        cv_complete = cv_complete and fold_train_set | fold_valid_set == set(range(len(train)))
        for position in fold_valid:
            position = int(position)
            assert position not in validation_fold
            validation_fold[position] = fold_number
        cv_details.append({
            "fold": fold_number,
            "training_records": len(fold_train),
            "validation_records": len(fold_valid),
            "training_label_counts": label_counts([train[int(index)] for index in fold_train]),
            "validation_label_counts": label_counts([train[int(index)] for index in fold_valid]),
        })

    train_row_ids = {row["row_id"] for row in train}
    test_row_ids = {row["row_id"] for row in test}
    train_identities = {row["_normalized"] for row in train}
    test_identities = {row["_normalized"] for row in test}
    checks = {
        "clean_row_ids_unique": len({row["row_id"] for row in clean}) == len(clean),
        "normalized_identities_unique_after_cleaning": len({row["_normalized"] for row in clean}) == len(clean),
        "train_test_row_ids_disjoint": not bool(train_row_ids & test_row_ids),
        "train_test_normalized_identities_disjoint": not bool(train_identities & test_identities),
        "split_covers_every_clean_record": train_row_ids | test_row_ids == {row["row_id"] for row in clean},
        "cv_training_validation_positions_disjoint": cv_disjoint,
        "every_cv_fold_covers_the_training_partition": cv_complete,
        "each_training_record_validates_in_exactly_one_cv_fold": len(validation_fold) == len(train),
    }
    if not all(checks.values()):
        raise AssertionError(f"Split integrity check failed: {checks}")
    audit.update({
        "train_records": len(train), "test_records": len(test),
        "train_label_counts": label_counts(train), "test_label_counts": label_counts(test),
        "split_integrity_checks": checks, "cv_folds": cv_details,
    })
    write_json(output / "dataset_audit.json", audit)
    data_fields = ["row_id", "label", "message", "normalized_sha256", "duplicate_group_size"]
    write_csv(output / "clean_data.csv", [{key: row[key] for key in data_fields} for row in clean], data_fields)
    write_csv(output / "dedup_removed.csv", removed, [
        "row_id", "label", "normalized_sha256", "reason", "retained_row_id",
    ])
    manifest = []
    for partition, records in (("train", train), ("test", test)):
        partition_rows = []
        for position, row in enumerate(records):
            fold = validation_fold[position] if partition == "train" else ""
            manifest.append({
                "row_id": row["row_id"], "label": row["label"], "partition": partition,
                "partition_position": position, "cv_validation_fold": fold,
                "normalized_sha256": row["normalized_sha256"],
            })
            partition_rows.append({**{key: row[key] for key in data_fields}, "cv_validation_fold": fold})
        write_csv(output / f"{partition}.csv", partition_rows, data_fields + ["cv_validation_fold"])
    write_csv(output / "split_manifest.csv", manifest, [
        "row_id", "label", "partition", "partition_position", "cv_validation_fold", "normalized_sha256",
    ])

    methods = make_methods(args.seed)
    protocol = {
        "protocol_written_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_started_at_utc": started_at,
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "data_sha256": audit["source_sha256"],
        "seed": args.seed,
        "test_size": TEST_SIZE,
        "stratified_split": True,
        "cv": {"n_splits": CV_FOLDS, "shuffle": True, "random_state": args.seed},
        "split_manifest_sha256": sha256_bytes((output / "split_manifest.csv").read_bytes()),
        "deduplication": audit["deduplication"],
        "selection_metric": "Spam-class F1 (pos_label='spam', zero_division=0).",
        "search": {"n_jobs": 1, "return_train_score": False, "error_score": "raise", "refit": "f1_spam"},
        "methods": [{
            "method": method["method"], "model": method["model"], "features": method["features"],
            "parameter_grid": method["parameter_grid"],
            "vectorizer_parameters": method["pipeline"].named_steps["tfidf"].get_params(),
            "classifier_parameters": method["pipeline"].named_steps["classifier"].get_params(),
        } for method in methods],
        "baseline": {"method": "majority_baseline", "strategy": "most_frequent"},
        "holdout_rule": "Finish all six searches before evaluating each selected pipeline and baseline once; no test-based tuning.",
        "confusion_matrix_label_order": LABELS,
        "false_positive_rate": "ham predicted spam / all actual ham",
        "timing_definitions": {
            "gridsearch_seconds": "Wall-clock perf_counter duration of GridSearchCV.fit, including CV and the final full-training refit.",
            "refit_seconds": "GridSearchCV.refit_time_ for selected pipelines; measured training fit time for the untuned majority baseline.",
            "baseline_gridsearch_seconds": "null, because the baseline is not searched",
            "timing_scope": "Estimator training only; excludes input download, cleaning, output serialization and test prediction.",
        },
        "feature_count_definition": "Vocabulary size of the best estimator's vectorizer refitted on the full training partition; baseline is 0.",
        "reproducibility_limit": "Elapsed times depend on hardware and runtime load; exact inference can depend on package versions.",
    }
    # Tokenizer/normalizer/preprocessor defaults are None; dtype is a Python type.
    for method_protocol in protocol["methods"]:
        dtype = method_protocol["vectorizer_parameters"]["dtype"]
        method_protocol["vectorizer_parameters"]["dtype"] = np.dtype(dtype).name
    write_json(output / "config.json", protocol)
    write_json(output / "environment.json", environment_info())
    warning_log: list[dict[str, Any]] = []
    write_json(output / "warnings.json", warning_log)
    write_json(output / "run_state.json", {"status": "fitting", "test_evaluation_started": False})
    print(f"Prepared {len(clean)} clean records: train={len(train)}, test={len(test)}. Protocol saved.", flush=True)

    scorer = make_scorer(f1_score, pos_label="spam", zero_division=0)
    fitted = []
    all_cv_results = {}
    cv_candidates = []
    cv_fold_scores = []
    for number, method in enumerate(methods, start=1):
        print(f"Search {number}/{len(methods)}: {method['method']}", flush=True)
        search = GridSearchCV(
            method["pipeline"], method["parameter_grid"],
            scoring={"f1_spam": scorer}, refit="f1_spam", cv=cv,
            n_jobs=1, return_train_score=False, error_score="raise",
        )
        with capture_warnings(method["method"], "gridsearch_fit", warning_log, output):
            started = time.perf_counter()
            search.fit(x_train, y_train)
            elapsed = time.perf_counter() - started
        all_cv_results[method["method"]] = search.cv_results_
        for candidate_index, parameters in enumerate(search.cv_results_["params"]):
            parameter_json = json.dumps(json_ready(parameters), sort_keys=True)
            candidate = {
                "method": method["method"], "candidate_index": candidate_index,
                "parameters": parameter_json,
            }
            for key in (
                "rank_test_f1_spam", "mean_test_f1_spam", "std_test_f1_spam",
                "mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time",
            ):
                candidate[key] = json_ready(search.cv_results_[key][candidate_index])
            for fold_number in range(1, CV_FOLDS + 1):
                score = float(search.cv_results_[f"split{fold_number - 1}_test_f1_spam"][candidate_index])
                candidate[f"fold_{fold_number}_f1_spam"] = score
                cv_fold_scores.append({
                    "method": method["method"], "candidate_index": candidate_index,
                    "parameters": parameter_json, "validation_fold": fold_number, "f1_spam": score,
                })
            cv_candidates.append(candidate)
        fitted.append({
            "method": method["method"], "model": method["model"], "features": method["features"],
            "estimator": search.best_estimator_, "best_parameters": search.best_params_,
            "best_cv_f1_spam": float(search.best_score_), "best_candidate_index": int(search.best_index_),
            "gridsearch_seconds": elapsed, "refit_seconds": float(search.refit_time_),
            "feature_count": len(search.best_estimator_.named_steps["tfidf"].vocabulary_),
        })
    baseline = DummyClassifier(strategy="most_frequent", random_state=args.seed)
    with capture_warnings("majority_baseline", "fit", warning_log, output):
        baseline_start = time.perf_counter()
        baseline.fit(np.zeros((len(train), 1)), y_train)
        baseline_seconds = time.perf_counter() - baseline_start
    fitted.insert(0, {
        "method": "majority_baseline", "model": "majority_baseline", "features": "none",
        "estimator": baseline, "best_parameters": {"strategy": "most_frequent"},
        "best_cv_f1_spam": None, "best_candidate_index": None,
        "gridsearch_seconds": None, "refit_seconds": baseline_seconds, "feature_count": 0,
    })
    write_json(output / "cv_results.json", all_cv_results)
    write_csv(output / "cv_results.csv", cv_candidates, [
        "method", "candidate_index", "parameters", "rank_test_f1_spam", "mean_test_f1_spam",
        "std_test_f1_spam", "mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time",
    ] + [f"fold_{fold}_f1_spam" for fold in range(1, CV_FOLDS + 1)])
    write_csv(output / "cv_fold_results.csv", cv_fold_scores, [
        "method", "candidate_index", "parameters", "validation_fold", "f1_spam",
    ])
    selections = [{key: value for key, value in method.items() if key != "estimator"} for method in fitted]
    write_json(output / "selected_models.json", {
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_evaluation_started": False, "methods": selections,
    })
    write_json(output / "run_state.json", {"status": "evaluating", "test_evaluation_started": True})
    (output / "predictions").mkdir()
    (output / "errors").mkdir()
    metric_rows = []
    all_predictions = []
    all_errors = []
    prediction_fields = ["method", "row_id", "test_position", "true_label", "predicted_label", "error_type", "message"]
    for method in fitted:
        print(f"Evaluate holdout: {method['method']}", flush=True)
        estimator_input = np.zeros((len(test), 1)) if method["method"] == "majority_baseline" else x_test
        with capture_warnings(method["method"], "holdout_predict", warning_log, output):
            predicted = method["estimator"].predict(estimator_input)
        matrix = confusion_matrix(y_test, predicted, labels=LABELS)
        true_ham, false_spam, false_ham, true_spam = map(int, matrix.ravel())
        metrics = {key: value for key, value in method.items() if key != "estimator"}
        metrics.update({
            "precision_spam": float(precision_score(y_test, predicted, pos_label="spam", zero_division=0)),
            "recall_spam": float(recall_score(y_test, predicted, pos_label="spam", zero_division=0)),
            "f1_spam": float(f1_score(y_test, predicted, pos_label="spam", zero_division=0)),
            "ham_false_positive_rate": false_spam / (true_ham + false_spam),
            "accuracy": float(accuracy_score(y_test, predicted)),
            "ham_predicted_ham": true_ham, "ham_predicted_spam": false_spam,
            "spam_predicted_ham": false_ham, "spam_predicted_spam": true_spam,
            "confusion_matrix": matrix.tolist(), "test_records": len(test),
        })
        metric_rows.append(metrics)
        predictions = []
        for position, (row, prediction) in enumerate(zip(test, predicted)):
            error_type = ""
            if row["label"] != prediction:
                error_type = "false_positive" if prediction == "spam" else "false_negative"
            predictions.append({
                "method": method["method"], "row_id": row["row_id"], "test_position": position,
                "true_label": row["label"], "predicted_label": str(prediction),
                "error_type": error_type, "message": row["message"],
            })
        errors = [row for row in predictions if row["error_type"]]
        write_csv(output / "predictions" / f"{method['method']}.csv", predictions, prediction_fields)
        write_csv(output / "errors" / f"{method['method']}.csv", errors, prediction_fields)
        all_predictions.extend(predictions)
        all_errors.extend(errors)
    write_csv(output / "predictions.csv", all_predictions, prediction_fields)
    write_csv(output / "errors.csv", all_errors, prediction_fields)
    metric_fields = [
        "method", "model", "features", "best_parameters", "best_cv_f1_spam", "best_candidate_index",
        "precision_spam", "recall_spam", "f1_spam", "ham_false_positive_rate", "accuracy",
        "ham_predicted_ham", "ham_predicted_spam", "spam_predicted_ham", "spam_predicted_spam",
        "confusion_matrix", "test_records", "gridsearch_seconds", "refit_seconds", "feature_count",
    ]
    csv_metrics = [{**row,
                    "best_parameters": json.dumps(json_ready(row["best_parameters"]), sort_keys=True),
                    "confusion_matrix": json.dumps(row["confusion_matrix"])} for row in metric_rows]
    write_csv(output / "metrics.csv", csv_metrics, metric_fields)
    completed_at = datetime.now(timezone.utc).isoformat()
    write_json(output / "results.json", {
        "run_started_at_utc": started_at, "run_completed_at_utc": completed_at,
        "seed": args.seed, "source_sha256": audit["source_sha256"],
        "train_records": len(train), "test_records": len(test),
        "confusion_matrix_label_order": LABELS,
        "timing_definitions": protocol["timing_definitions"], "methods": metric_rows,
        "warning_count": sum(item["count"] for item in warning_log),
    })
    write_json(output / "run_state.json", {
        "status": "complete", "test_evaluation_started": True,
        "holdout_evaluations_per_method": {method["method"]: 1 for method in fitted},
        "completed_at_utc": completed_at,
    })
    print(f"Complete: {len(fitted)} methods, {len(cv_candidates)} CV candidates, {len(cv_fold_scores)} CV fold scores. Results: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="Original UCI SMSSpamCollection TSV")
    parser.add_argument("--output", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--seed", type=int, default=412)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
